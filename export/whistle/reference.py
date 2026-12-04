"""Pure-NumPy FP32 Whistle encoder and greedy decoder (quant=False) from raw checkpoint weights; mirrors whistle.py."""

import json
import struct
import wave

import numpy as np

RATE, MELS, WIN, HOP, FFT = 16000, 80, 400, 160, 512
DIM, LAYERS, LANES, HEADS, KV_HEADS, QK, V, KERNEL, STEM = 512, 8, 4, 8, 2, 48, 64, 9, 128
ROPE, EPS, SINKHORN = 100000.0, 1e-6, 20
MAX_SAMPLES = 30 * RATE

SHAPES = {
    "stem/w": (3, 3, 1, STEM), "stem/dw_1": (3, 3, 1, STEM), "stem/dw_2": (3, 3, 1, STEM),
    "stem/pw_1/kernel": (STEM, STEM), "stem/pw_2/kernel": (STEM, STEM), "stem/out/kernel": (STEM * 10, DIM),
    "encoder/final_norm/scale": (DIM,),
    "encoder/mhc_a_pre": (LAYERS,), "encoder/mhc_a_post": (LAYERS,), "encoder/mhc_a_res": (LAYERS,),
    "encoder/mhc_b_pre": (LAYERS, LANES), "encoder/mhc_b_post": (LAYERS, LANES),
    "encoder/mhc_b_res": (LAYERS, LANES, LANES),
    "encoder/mhc_phi_pre": (LAYERS, LANES * DIM, LANES), "encoder/mhc_phi_post": (LAYERS, LANES * DIM, LANES),
    "encoder/mhc_phi_res": (LAYERS, LANES * DIM, LANES * LANES),
}
_BLOCK = {
    "ZCRMSNorm_0/scale": (DIM,), "attn_gate": (), "conv_norm/scale": (DIM,), "conv_out_norm/scale": (DIM,),
    "dw": (KERNEL, 1, DIM), "post_attn_norm/scale": (DIM,), "pre_hada_norm/scale": (DIM,),
    "pre_hada_norm_0/scale": (DIM,), "pw1/kernel": (DIM, 2 * DIM), "pw2/kernel": (DIM, DIM),
    "self_attn/gate_proj/kernel": (DIM, DIM), "self_attn/k_norm/scale": (QK,),
    "self_attn/k_proj/kernel": (DIM, KV_HEADS * QK), "self_attn/out_proj/kernel": (DIM, DIM),
    "self_attn/q_norm/scale": (QK,), "self_attn/q_proj/kernel": (DIM, HEADS * QK),
    "self_attn/v_proj/kernel": (DIM, KV_HEADS * V),
}
for _m in ("hadamard_mlp", "hadamard_mlp_0"):
    _BLOCK.update({f"{_m}/{k}": (DIM,) for k in ("b2", "d1", "d2", "d3", "d4")})
    _BLOCK.update({f"{_m}/cond_u": (8, DIM), f"{_m}/cond_v": (DIM, 8)})
    _BLOCK.update({f"{_m}/w{s}{f}": ((16, 16) if f == "a" else (32, 32)) for s in "123" for f in "ab"})
SHAPES.update({f"encoder/layers/block/{k}": (LAYERS, *s) for k, s in _BLOCK.items()})

LANGUAGES = ("en", "de", "fr", "es", "it", "nl", "pl")
TEXT, PAD, EOS, BOS, UNK = 8192, 0, 1, 2, 3
VOCAB, MAX_TOKENS, TAPS = TEXT + len(LANGUAGES), 320, 3
SITES, ORDERS, HASHES, SLOTS, SUB, ENGRAM_TAPS = (3, 7), (2, 3), 2, 18432, 128, 4
TABLES = len(ORDERS) * HASHES

DECODER_SHAPES = {
    "embedding/embedding": (VOCAB, DIM), "pe_gate": (), "stack/final_norm/scale": (DIM,),
    **{"stack/" + k.removeprefix("encoder/"): v for k, v in SHAPES.items() if k.startswith("encoder/mhc_")},
}
_DEC_BLOCK = {k: v for k, v in _BLOCK.items() if k.startswith(("hadamard_mlp/", "self_attn/"))}
_DEC_BLOCK.update({k: (DIM,) for k in ("ZCRMSNorm_0/scale", "post_attn_norm/scale", "cross_norm/scale",
                                       "post_cross_norm/scale", "pre_hada_norm/scale")})
_DEC_BLOCK.update({"attn_gate": (), "cross_gate": (), "self_attn/q_taps": (TAPS, HEADS * QK),
                   "self_attn/k_taps": (TAPS, KV_HEADS * QK), "self_attn/v_taps": (TAPS, KV_HEADS * V),
                   "cross_attn/q_proj/kernel": (DIM, HEADS * QK), "cross_attn/k_proj/kernel": (DIM, HEADS * QK),
                   "cross_attn/v_proj/kernel": (DIM, HEADS * V), "cross_attn/gate_proj/kernel": (DIM, DIM),
                   "cross_attn/out_proj/kernel": (DIM, DIM), "cross_attn/q_norm/scale": (QK,),
                   "cross_attn/k_norm/scale": (QK,)})
DECODER_SHAPES.update({f"stack/layers/block/{k}": (LAYERS, *s) for k, s in _DEC_BLOCK.items()})
for _s in range(len(SITES)):
    DECODER_SHAPES.update({f"engrams_{_s}/embedding": (TABLES, SLOTS, SUB), f"engrams_{_s}/key_proj/kernel": (DIM, DIM),
                           f"engrams_{_s}/value_proj/kernel": (DIM, DIM), f"engrams_{_s}/taps": (ENGRAM_TAPS, DIM)})


def load(path):
    """The checkpoint's tensors as read-only FP32 views of the safetensors file, after checking each one's
    dtype, shape, byte range and finiteness against the architecture."""
    with open(path, "rb") as f:
        size = f.seek(0, 2)
        f.seek(0)
        prefix = f.read(8)
        n = struct.unpack("<Q", prefix)[0] if len(prefix) == 8 else size
        if n > size - 8:
            raise ValueError(f"{path}: not a safetensors file (header length {n} in a {size}-byte file)")
        try:
            header = json.loads(f.read(n))
        except ValueError as error:
            raise ValueError(f"{path}: not a safetensors file ({error})") from error
    if not isinstance(header, dict):
        raise ValueError(f"{path}: not a safetensors file (header is not an object)")
    data = np.memmap(path, np.uint8, "r", offset=8 + n) if size > 8 + n else np.empty(0, np.uint8)
    params = {}
    for name, shape in (SHAPES | DECODER_SHAPES).items():
        e = header.get(name)
        if not isinstance(e, dict) or e.get("dtype") != "F32" or tuple(e.get("shape", (None,))) != shape:
            raise ValueError(f"{path}: missing or unexpected tensor {name}")
        offsets = e.get("data_offsets")
        if not (isinstance(offsets, list) and len(offsets) == 2 and all(type(o) is int for o in offsets)):
            raise ValueError(f"{path}: tensor {name} has no byte range")
        a, b = offsets
        if not 0 <= a <= b <= len(data) or b - a != 4 * int(np.prod(shape, dtype=np.int64)):
            raise ValueError(f"{path}: tensor {name} byte range {a}:{b} does not hold shape {shape}")
        params[name] = np.frombuffer(data[a:b], "<f4").reshape(shape)
        if not np.isfinite(params[name]).all():
            raise ValueError(f"{path}: tensor {name} contains non-finite values")
    return params


def synthetic(seed):
    rng = np.random.default_rng(seed)
    std = {"stem/w": 0.8, "stem/dw_1": 0.03, "stem/dw_2": 0.006, "stem/pw_1": 6.6, "stem/pw_2": 4.7, "stem/out": 0.4,
           "phi_pre": 2.9, "phi_post": 2.5, "phi_res": 1.0, "scale": 0.25, "attn_gate": 6.0, "dw": 0.32,
           "pw1": 0.46, "pw2": 0.85, "proj": 0.6, "b2": 0.6, "cond_u": 0.8,
           "cond_v": 0.2, "w1": 0.4, "w2": 0.4, "w3": 0.4}
    mean = {"attn_gate": 8.0, "d1": 1.0, "d2": 1.0, "d3": 1.0, "d4": 0.0}
    params = {}
    for name, shape in SHAPES.items():
        key = next((k for k in std | mean if k in name), None)
        s = std.get(key, 0.4 if key in ("d1", "d2", "d3", "d4") else 1.0)
        params[name] = (mean.get(key, 0.0) + s * rng.standard_normal(shape)).astype(np.float32)
    params["encoder/mhc_a_pre"] = rng.uniform(0.001, 0.003, LAYERS).astype(np.float32)
    params["encoder/mhc_a_post"] = rng.uniform(0.002, 0.02, LAYERS).astype(np.float32)
    params["encoder/mhc_a_res"] = rng.uniform(0.01, 0.1, LAYERS).astype(np.float32)
    params["encoder/mhc_b_pre"] = (4 * rng.standard_normal((LAYERS, LANES))).astype(np.float32)
    params["encoder/mhc_b_post"] = (4 * rng.standard_normal((LAYERS, LANES))).astype(np.float32)
    params["encoder/mhc_b_res"] = (
        4 * np.eye(LANES) + 3 * rng.standard_normal((LAYERS, LANES, LANES))
    ).astype(np.float32)
    rng = np.random.default_rng([seed, 1])
    rules = {"embedding/embedding": (0, 0.004), "value_proj/kernel": (0, 0.2), "/embedding": (0, 1),
             "kernel": (0, 0.06), "scale": (0, 0.25),
             "gate": (0, 1), "taps": (0, 0.3), "d4": (0, 0.4), "b2": (0, 0.6), "cond_v": (0, 0.2), "cond_u": (0, 0.8),
             "a": (0, 0.25), "b": (0, 0.18), "d1": (1, 0.4), "d2": (1, 0.4), "d3": (1, 0.4),
             "mhc_phi_pre": (0, 2.9), "mhc_phi_post": (0, 2.5),
             "mhc_phi_res": (0, 1.0)}
    for name, shape in DECODER_SHAPES.items():
        if name.startswith("stack/mhc_") and not name.startswith("stack/mhc_phi"):
            params[name] = params["encoder/" + name.removeprefix("stack/")][::-1].copy()
            continue
        mean, std = next(v for k, v in rules.items() if name.endswith(k))
        params[name] = (mean + std * rng.standard_normal(shape)).astype(np.float32)
        if name.endswith("taps"):
            params[name][..., 0, :] += 1
    return params


def read_wav(path):
    try:
        with wave.open(str(path), "rb") as w:
            if w.getnchannels() != 1 or w.getframerate() != RATE or w.getsampwidth() != 2:
                raise ValueError(f"{path}: expected mono 16 kHz PCM16")
            return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768
    except (wave.Error, EOFError) as error:
        raise ValueError(f"{path}: not a readable WAV file ({error})") from error


def write_wav(path, samples):
    if not np.isfinite(samples).all():
        raise ValueError(f"{path}: refusing to write non-finite samples")
    pcm = np.clip(np.round(np.asarray(samples) * 32768), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1), w.setsampwidth(2), w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


def mel_matrix():
    def to_mel(f):
        return np.where(f < 1000.0, f * 3.0 / 200.0, 15.0 + np.log(np.maximum(f, 1e-9) / 1000.0) * 27.0 / np.log(6.4))

    def to_hz(m):
        return np.where(m < 15.0, m * 200.0 / 3.0, 1000.0 * np.exp((m - 15.0) * np.log(6.4) / 27.0))

    points = to_hz(np.linspace(0.0, to_mel(np.array(RATE / 2.0)), MELS + 2))
    freqs = np.linspace(0.0, RATE / 2, FFT // 2 + 1)[:, None]
    lo, mid, hi = points[:-2], points[1:-1], points[2:]
    bank = np.maximum(0.0, np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)))
    return (bank * 2.0 / (hi - lo)).astype(np.float32)


def features(wav):
    """[frames, 80] normalized log-mel and the valid frame count, as whistle.features for one clip."""
    n = len(wav)
    window = np.hanning(WIN).astype(np.float32).astype(np.float64)
    padded = np.pad(np.asarray(wav, np.float64), WIN // 2)
    frames = padded[np.arange(n // HOP + 1)[:, None] * HOP + np.arange(WIN)] * window
    power = np.abs(np.fft.rfft(frames, FFT)) ** 2
    x = np.log(power @ mel_matrix().astype(np.float64) + 2.0 ** -24)
    valid = n // HOP
    mask = (np.arange(len(x)) < valid)[:, None]
    count = max(valid, 1)
    mean = (x * mask).sum(0) / count
    std = np.sqrt((((x - mean) * mask) ** 2).sum(0) / max(count - 1, 1))
    return ((x - mean) / (std + 1e-5) * mask).astype(np.float32), valid


def sigmoid(x):
    return 0.5 + 0.5 * np.tanh(0.5 * x)


def silu(x):
    return x * sigmoid(x)


def softmax(x, axis):
    e = np.exp(x - x.max(axis, keepdims=True))
    return e / e.sum(axis, keepdims=True)


def logsumexp(x, axis):
    m = x.max(axis, keepdims=True)
    return m + np.log(np.exp(x - m).sum(axis, keepdims=True))


def rms_unit(x):
    return x / np.sqrt(np.mean(x * x, -1, keepdims=True) + EPS)


def zc(x, scale):
    return (1 + scale) * rms_unit(x)


def stem(p, x, length):
    def down(x, w, length):
        t, f = (x.shape[0] + 1) // 2, (x.shape[1] + 1) // 2
        xp = np.pad(x, ((1, 1), (1, 1), (0, 0)))
        out = sum(xp[i:i + 2 * t - 1:2, j:j + 2 * f - 1:2] * w[i, j, 0] for i in range(3) for j in range(3))
        length = (length + 1) // 2
        return out * (np.arange(t) < length)[:, None, None], length

    x, length = down(x[..., None], p["stem/w"], length)
    for i in (1, 2):
        x, length = down(silu(x), p[f"stem/dw_{i}"], length)
        x = x @ p[f"stem/pw_{i}/kernel"]
    x = np.swapaxes(silu(x), 1, 2).reshape(len(x), -1)
    return x @ p["stem/out/kernel"], length


def rope_tables(frames):
    freqs = 1.0 / ROPE ** (np.arange(0, QK, 2, dtype=np.float32) / QK)
    angles = np.outer(np.arange(frames, dtype=np.float32), freqs)
    return np.cos(angles), np.sin(angles)


def hada_perms():
    return [np.random.RandomState(s).permutation(DIM) for s in (11, 13)]


def kron_apply(z, a, b):
    return np.einsum("tij,ik,jl->tkl", z.reshape(len(z), a.shape[0], b.shape[0]), a, b).reshape(len(z), -1)


def hadamard_mlp(x, w):
    p1, p2 = hada_perms()
    cond = 1 + softmax(x @ w["cond_v"], -1) @ w["cond_u"]
    z = kron_apply(w["d1"] * x, w["w1a"], w["w1b"])[:, p1]
    z = kron_apply(silu(w["d2"] * cond * z + w["b2"]), w["w2a"], w["w2b"])[:, p2]
    z = kron_apply(w["d3"] * z, w["w3a"], w["w3b"])
    return w["d4"] * z


def shift(x, j):
    return np.pad(x, ((j, 0),) + ((0, 0),) * (x.ndim - 1))[:len(x)]


def rotate(z, rope):
    cos, sin = rope
    lo, hi = z[..., :QK // 2], z[..., QK // 2:]
    return np.concatenate([lo * cos - hi * sin, hi * cos + lo * sin], -1)


def attention(x, w, mask, rope):
    t = len(x)
    q, k, v = (x @ w[f"self_attn/{n}_proj/kernel"] for n in "qkv")
    if "self_attn/q_taps" in w:
        q, k, v = (sum(w[f"self_attn/{n}_taps"][j] * shift(z, j) for j in range(TAPS))
                   for n, z in zip("qkv", (q, k, v), strict=True))
    q = q.reshape(t, HEADS, QK).transpose(1, 0, 2)
    k = k.reshape(t, KV_HEADS, QK).transpose(1, 0, 2)
    v = v.reshape(t, KV_HEADS, V).transpose(1, 0, 2)
    q, k = zc(q, w["self_attn/q_norm/scale"]), zc(k, w["self_attn/k_norm/scale"])
    q, k = rotate(q, rope), np.repeat(rotate(k, rope), HEADS // KV_HEADS, 0)
    v = np.repeat(v, HEADS // KV_HEADS, 0)
    s = np.where(mask[None], q @ k.transpose(0, 2, 1) / np.sqrt(np.float32(QK)), np.finfo(np.float32).min)
    out = (softmax(s, -1) @ v).transpose(1, 0, 2).reshape(t, HEADS * V)
    out = out * sigmoid(x @ w["self_attn/gate_proj/kernel"])
    return out @ w["self_attn/out_proj/kernel"]


def mlp(w, name):
    return {k.split("/")[1]: v for k, v in w.items() if k.startswith(name + "/")}


def block(x, w, seen, rope):
    x = x + 0.5 * hadamard_mlp(zc(x, w["pre_hada_norm_0/scale"]), mlp(w, "hadamard_mlp_0"))
    h = attention(zc(x, w["ZCRMSNorm_0/scale"]), w, seen[None, :], rope)
    x = x + sigmoid(w["attn_gate"]) * zc(h, w["post_attn_norm/scale"])
    h = zc(x, w["conv_norm/scale"]) @ w["pw1/kernel"]
    h = h[:, :DIM] * sigmoid(h[:, DIM:]) * seen[:, None]
    hp = np.pad(h, ((KERNEL // 2, KERNEL // 2), (0, 0)))
    h = sum(hp[i:i + len(h)] * w["dw"][i, 0] for i in range(KERNEL))
    x = x + silu(zc(h, w["conv_out_norm/scale"])) @ w["pw2/kernel"]
    return x + 0.5 * hadamard_mlp(zc(x, w["pre_hada_norm/scale"]), mlp(w, "hadamard_mlp"))


def sinkhorn(logits):
    for _ in range(SINKHORN):
        logits = logits - logsumexp(logits, -1)
        logits = logits - logsumexp(logits, -2)
    return np.exp(logits)


def lane_stack(p, prefix, x, block_fn):
    """4-lane mHC stack: block_fn(u, weights, layer) per layer, then the ZC-normalized lane mean."""
    t = len(x)
    stream = np.broadcast_to(x[:, None, :], (t, LANES, DIM)).astype(np.float32)
    for layer in range(LAYERS):
        hc = {k: p[f"{prefix}/mhc_{k}"][layer] for k in ("a_pre", "a_post", "a_res", "b_pre", "b_post", "b_res",
                                                         "phi_pre", "phi_post", "phi_res")}
        lane = np.eye(LANES, dtype=np.float32)[layer % LANES]
        nx = rms_unit(stream.reshape(t, LANES * DIM))
        hpre = sigmoid(hc["a_pre"] * (nx @ hc["phi_pre"]) + hc["b_pre"] + 8 * lane - 4)
        u = np.einsum("tn,tnc->tc", hpre, stream)
        blocks = f"{prefix}/layers/block/"
        w = {k[len(blocks):]: v[layer] for k, v in p.items() if k.startswith(blocks)}
        y = block_fn(u, w, layer) - u
        hpost = 2 * sigmoid(hc["a_post"] * (nx @ hc["phi_post"]) + hc["b_post"] - 4 * (1 - lane))
        hres = sinkhorn(hc["a_res"] * (nx @ hc["phi_res"]).reshape(t, LANES, LANES) + hc["b_res"])
        stream = np.einsum("tij,tjc->tic", hres, stream) + hpost[..., None] * y[:, None, :]
    return zc(stream.mean(1), p[f"{prefix}/final_norm/scale"])


def encode(p, mel, valid):
    """[frames, 512] encoder states for one clip's [frames, 80] features; only the first `length` are valid."""
    x, length = stem(p, mel.astype(np.float32), valid)
    x = np.pad(x, ((0, len(x) % 2), (0, 0)))
    seen, rope = np.arange(len(x)) < length, rope_tables(len(x))
    return lane_stack(p, "encoder", x, lambda u, w, _: block(u, w, seen, rope)), length


def sinusoids(frames):
    ang = np.arange(frames)[:, None] * np.exp(-np.log(10000.0) / (DIM // 2 - 1) * np.arange(DIM // 2))
    return np.concatenate([np.sin(ang), np.cos(ang)], -1).astype(np.float32)


def engram_indices(tokens):
    u, idx = np.asarray(tokens, np.uint32), []
    for o, order in enumerate(ORDERS):
        for h in range(HASHES):
            acc = np.full(len(u), (0x9E3779B9 * (o * HASHES + h + 1)) & 0xFFFFFFFF, np.uint32)
            for j in range(order):
                acc = (acc ^ shift(u, j)) * np.uint32(0x01000193)
            idx.append((acc ^ (acc >> np.uint32(15))) % np.uint32(SLOTS))
    return np.stack(idx, -1)


def engram(p, site, tokens):
    t, e = len(tokens), f"engrams_{site}/"
    ok = np.stack([np.arange(t) >= order - 1 for order in ORDERS for _ in range(HASHES)], -1)
    x = (p[e + "embedding"][np.arange(TABLES), engram_indices(tokens)] * ok[..., None]).reshape(t, TABLES * SUB)
    v = x @ p[e + "value_proj/kernel"]
    return x @ p[e + "key_proj/kernel"], sum(p[e + "taps"][j] * shift(v, j * max(ORDERS)) for j in range(ENGRAM_TAPS))


def cross_attention(x, mem, w):
    q = (x @ w["cross_attn/q_proj/kernel"]).reshape(len(x), HEADS, QK).transpose(1, 0, 2)
    k = (mem @ w["cross_attn/k_proj/kernel"]).reshape(len(mem), HEADS, QK).transpose(1, 0, 2)
    v = (mem @ w["cross_attn/v_proj/kernel"]).reshape(len(mem), HEADS, V).transpose(1, 0, 2)
    q, k = zc(q, w["cross_attn/q_norm/scale"]), zc(k, w["cross_attn/k_norm/scale"])
    out = (softmax(q @ k.transpose(0, 2, 1) / np.sqrt(np.float32(QK)), -1) @ v).transpose(1, 0, 2)
    out = out.reshape(len(x), HEADS * V) * sigmoid(x @ w["cross_attn/gate_proj/kernel"])
    return out @ w["cross_attn/out_proj/kernel"]


def decoder_block(x, w, mem, mask, rope, kv):
    if kv is not None:
        alpha = sigmoid((rms_unit(x) * rms_unit(kv[0])).sum(-1, keepdims=True) / np.sqrt(np.float32(DIM)))
        x = x + alpha * kv[1]
    x = x + sigmoid(w["attn_gate"]) * zc(attention(zc(x, w["ZCRMSNorm_0/scale"]), w, mask, rope),
                                         w["post_attn_norm/scale"])
    x = x + sigmoid(w["cross_gate"]) * zc(cross_attention(zc(x, w["cross_norm/scale"]), mem, w),
                                          w["post_cross_norm/scale"])
    return x + hadamard_mlp(zc(x, w["pre_hada_norm/scale"]), mlp(w, "hadamard_mlp"))


def decoder_logits(p, tokens, enc):
    """[len(tokens), VOCAB] causal logits for a token prefix over [frames, 512] valid encoder states."""
    t = len(tokens)
    mem = enc + sigmoid(p["pe_gate"]) * sinusoids(len(enc))
    x = p["embedding/embedding"][tokens] * np.sqrt(np.float32(DIM))
    kv = {site: engram(p, s, tokens) for s, site in enumerate(SITES)}
    mask, rope = np.tri(t, dtype=bool), rope_tables(t)
    h = lane_stack(p, "stack", x, lambda u, w, layer: decoder_block(u, w, mem, mask, rope, kv.get(layer)))
    return h @ p["embedding/embedding"].T


def transcribe(p, enc, language=None, max_tokens=MAX_TOKENS):
    """Greedy decode: [BOS, language tag, text..., EOS] token ids and the [steps, VOCAB] logits behind them."""
    tokens, logits = [BOS], []
    while len(tokens) < max_tokens:
        row = decoder_logits(p, tokens, enc)[-1]
        logits.append(row)
        if len(tokens) == 1:
            tokens.append(TEXT + (LANGUAGES.index(language) if language else int(row[TEXT:].argmax())))
            continue
        tokens.append(int(row[:TEXT].argmax()))
        if tokens[-1] == EOS:
            break
    return np.array(tokens, np.int32), np.array(logits, np.float32)


def detokenize(pieces, tokens):
    return b"".join(pieces[t] for t in tokens[2:] if t != EOS)
