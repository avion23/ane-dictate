# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.5.4"]
# ///
"""Export Whistle for ane-native: the encoder as one MIL 1.3 function per clip-length bucket over a shared MILBlob v2
weight file, verified in NumPy, the decoder as folded FP16 matrices, float32 vectors and Kronecker factors
(decoder.bin), the detokenizer table (vocab.bin), and FP32 NumPy references for each clip."""

import argparse
import hashlib
import itertools
import math
import struct
import sys
from pathlib import Path
from urllib.request import urlopen

import ir
import numpy as np
import reference as R

FRAMES = R.MAX_SAMPLES // R.HOP + 1
# Mel frames per encoder function; a clip runs in the smallest one that holds it. On an M4 Max every function adds
# about 7 s of ANE compilation; 30 s evaluates in 10.7 ms, 10 s in 2.8 ms, and a 5 s function would in 1.6 ms.
BUCKETS = {"main": FRAMES, "s10": 10 * R.RATE // R.HOP + 1}
CASES = (160, 1279, 1440, 2721, 48000, 160159, 160160, R.MAX_SAMPLES - 1, R.MAX_SAMPLES)
CHECKPOINT = ("https://huggingface.co/Cactus-Compute/whistle/resolve/88cb00eeb8928ddbcd410b491584f938ba030b07/"
              "checkpoints/whistle.safetensors", "5fd58c246f522ecee2b568b306598a3befdc274c225e3a7376abce277ab3d107")
VOCAB = ("https://huggingface.co/Cactus-Compute/needle3/resolve/c95d25b4efa1e9601e785d92438e4ade0dbddbf8/"
         "tokenizer/tokenizer.vocab", "7c87aa0da9f19b5d5a97824ec94555d6e73766f2a60e51e7ebe0b7c61ded3b33")
ASSETS = Path.home() / "Library/Caches/ane-dictate"
DECODER_MAGIC, DECODER_VERSION = b"WHSTLDEC", 2
PROBES = ("stem", *(f"layer{i}" for i in range(R.LAYERS)))


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def download(url, sha256):
    """The pinned asset in the cache, fetched if absent. A download is verified before it takes the cached
    name, so a truncated or tampered transfer is discarded instead of failing every later run."""
    path = ASSETS / url.rsplit("/", 1)[1]
    if not path.exists():
        ASSETS.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        try:
            with urlopen(url, timeout=60) as response, open(part, "wb") as f:
                while chunk := response.read(1 << 20):
                    f.write(chunk)
            if file_sha256(part) != sha256:
                raise ValueError(f"checksum mismatch downloading {url}")
            part.rename(path)
        finally:
            part.unlink(missing_ok=True)
    if file_sha256(path) != sha256:
        raise ValueError(f"checksum mismatch: {path}")
    return path


def pieces(path):
    """Detokenized bytes per id: control ids empty, <0xNN> one byte, U+2581 a space, then the language tags."""
    names = [line.split("\t", 1)[0] for line in path.read_text("utf-8").removesuffix("\n").split("\n")] if path else \
        ["<pad>", "</s>", "<s>", "<unk>"] + [f"\u2581w{i}" for i in range(4, R.TEXT)]
    if len(names) != R.TEXT:
        raise ValueError(f"{path}: expected {R.TEXT} pieces, got {len(names)}")
    out = [b"" if i <= R.UNK else bytes([int(n[3:5], 16)]) if len(n) == 6 and n.startswith("<0x") and n[-1] == ">"
           else n.replace("\u2581", " ").encode("utf-8") for i, n in enumerate(names)]
    return out + [f"<|{language}|>".encode() for language in R.LANGUAGES]


def vocab_bin(items):
    offsets = np.cumsum([0] + [len(b) for b in items], dtype=np.uint32)
    return struct.pack("<I", len(items)) + offsets.astype("<u4").tobytes() + b"".join(items)


def kron_matrix(a, b, perm=None):
    m = R.kron_apply(np.eye(R.DIM), a.astype(np.float64), b.astype(np.float64))
    return m if perm is None else m[:, perm]


def fold_hadamard(w, scale, gain):
    """HadamardMLP(ZCRMSNorm(x)) on the unit-RMS x: softmax(x @ cond_v) @ cond_u + d2 gates silu(x @ w1 + b2) @ w23."""
    p1, p2 = R.hada_perms()
    w23 = kron_matrix(w("w2a"), w("w2b"), p2) * w("d3") @ kron_matrix(w("w3a"), w("w3b")) * (gain * w("d4"))
    return {"cond_v": scale[:, None] * w("cond_v"), "cond_u": w("cond_u") * w("d2"), "d2": w("d2"), "b2": w("b2"),
            "w1": (scale * w("d1"))[:, None] * kron_matrix(w("w1a"), w("w1b"), p1), "w23": w23}


def fold_mhc(p, prefix, layer):
    """[LANES * DIM, 24] kernel and bias giving pre | post | res logits from the unit-RMS stream."""
    hc = {k: p[f"{prefix}/mhc_{k}"][layer].astype(np.float64) for k in
          ("a_pre", "a_post", "a_res", "b_pre", "b_post", "b_res", "phi_pre", "phi_post", "phi_res")}
    lane = np.eye(R.LANES)[layer % R.LANES]
    kernel = np.concatenate([hc["a_pre"] * hc["phi_pre"], hc["a_post"] * hc["phi_post"],
                             hc["a_res"] * hc["phi_res"]], 1)
    return kernel, np.concatenate([hc["b_pre"] + 8 * lane - 4, hc["b_post"] - 4 * (1 - lane), hc["b_res"].ravel()])


def frames(valid):
    for _ in range(3):
        valid = (valid + 1) // 2
    return valid


def build(p, name, mel_frames, weights, probes=()):
    g, named, T = ir.Graph(name, weights), {}, frames(mel_frames)

    def L(name, layer):
        return p[f"encoder/layers/block/{name}"][layer].astype(np.float64)

    def dense(x, kernel, bias=None):
        return g.conv(x, np.asarray(kernel).T[:, :, None, None], bias)

    def column(v):
        return g.const(np.asarray(v).reshape(1, -1, 1, 1), "c")

    def sigmoid(x):
        return g.unary("inverse", g.add(g.unary("exp", g.mul(x, -1.0)), 1.0))

    def silu(x):
        return g.mul(x, sigmoid(x))

    def norm(x, axis=1):
        peak = g.add(g.reduce("max", g.unary("abs", x), (axis,)), 2.0 ** -14)
        inv = g.unary("inverse", peak)
        x = g.mul(x, inv)
        root_eps = g.mul(inv, math.sqrt(R.EPS))
        ms = g.add(g.reduce("mean", g.mul(x, x), (axis,)), g.mul(root_eps, root_eps))
        return g.mul(x, g.unary("rsqrt", ms))

    def hadamard(x, layer, mlp, pre):
        f = fold_hadamard(lambda name: L(f"{mlp}/{name}", layer), 1 + L(pre, layer), 0.5)
        gain = dense(g.softmax(dense(x, f["cond_v"]), 1), f["cond_u"], f["d2"])
        return dense(silu(g.add(g.mul(gain, dense(x, f["w1"])), column(f["b2"]))), f["w23"])

    def rope(z, cos, sin):
        lo, hi = g.slice(z, 2, 0, R.QK // 2), g.slice(z, 2, R.QK // 2, R.QK)
        return g.concat([g.sub(g.mul(lo, cos), g.mul(hi, sin)), g.add(g.mul(hi, cos), g.mul(lo, sin))], 2)

    def attention(x, layer, kbias, cos, sin):
        kernels = [L(f"self_attn/{n}_proj/kernel", layer) for n in ("q", "k", "v", "gate")]
        proj = dense(x, (1 + L("ZCRMSNorm_0/scale", layer))[:, None] * np.concatenate(kernels, 1))
        edges = np.cumsum([0] + [k.shape[1] for k in kernels])
        q, k, v, gate = (g.slice(proj, 1, a, b) for a, b in itertools.pairwise(edges))
        q = g.reshape(q, (1, R.HEADS, R.QK, T))
        k = g.reshape(k, (1, R.KV_HEADS, R.QK, T))
        v = g.reshape(v, (1, R.KV_HEADS, R.V, T))
        q_gain = (1 + L("self_attn/q_norm/scale", layer)) / math.sqrt(R.QK)
        q = rope(g.mul(norm(q, 2), g.const(q_gain.reshape(1, 1, -1, 1), "qg")), cos, sin)
        k_gain = 1 + L("self_attn/k_norm/scale", layer)
        k = rope(g.mul(norm(k, 2), g.const(k_gain.reshape(1, 1, -1, 1), "kg")), cos, sin)
        group, heads = [], R.HEADS // R.KV_HEADS
        for i in range(R.KV_HEADS):
            scores = g.matmul(g.slice(k, 1, i, i + 1), g.slice(q, 1, heads * i, heads * (i + 1)), transpose_x=True)
            weights = g.softmax(g.add(scores, kbias), 2)
            group.append(g.matmul(g.slice(v, 1, i, i + 1), weights))
        out = g.reshape(g.concat(group, 1), (1, R.HEADS * R.V, 1, T))
        out = dense(g.mul(out, sigmoid(gate)), L("self_attn/out_proj/kernel", layer))
        gain = (1 + L("post_attn_norm/scale", layer)) * R.sigmoid(L("attn_gate", layer))
        return g.mul(norm(out), column(gain))

    def convolution(x, layer, valid):
        h = dense(x, (1 + L("conv_norm/scale", layer))[:, None] * L("pw1/kernel", layer))
        h = g.mul(g.mul(g.slice(h, 1, 0, R.DIM), sigmoid(g.slice(h, 1, R.DIM, 2 * R.DIM))), valid)
        h = g.conv(h, L("dw", layer)[:, 0].T[:, None, None, :], pad=(0, 0, R.KERNEL // 2, R.KERNEL // 2), groups=R.DIM)
        h = silu(g.mul(norm(h), column(1 + L("conv_out_norm/scale", layer))))
        return dense(h, L("pw2/kernel", layer))

    def block(u, layer, valid, kbias, cos, sin):
        i0 = hadamard(norm(u), layer, "hadamard_mlp_0", "pre_hada_norm_0/scale")
        x = g.add(u, i0)
        i1 = attention(norm(x), layer, kbias, cos, sin)
        x = g.add(x, i1)
        i2 = convolution(norm(x), layer, valid)
        x = g.add(x, i2)
        i3 = hadamard(norm(x), layer, "hadamard_mlp", "pre_hada_norm/scale")
        return g.add(g.add(i0, i1), g.add(i2, i3))

    def lse_sub(x, axis, stable):
        if stable:
            x = g.sub(x, g.reduce("max", x, (axis,)))
        total = g.reduce("sum", g.unary("exp", x), (axis,))
        return g.sub(x, g.unary("log", total))

    def sinkhorn(logits):
        for i in range(R.SINKHORN):
            logits = lse_sub(lse_sub(logits, 2, i == 0), 1, i == 0)
        return g.reshape(g.unary("exp", logits), (1, R.LANES * R.LANES, 1, T))

    mel, valid = g.input("mel", (1, 1, R.MELS, mel_frames)), g.input("valid", (1, 1, 1, mel_frames))
    masks = [g.slice(valid, 3, 0, mel_frames, 2)]
    for _ in range(2):
        masks.append(g.slice(masks[-1], 3, 0, masks[-1].shape[3], 2))

    def hwio(w):
        return np.transpose(w[:, :, 0, :], (2, 1, 0))[:, None]

    x = g.mul(g.conv(mel, hwio(p["stem/w"]), stride=(2, 2), pad=(1, 1, 1, 1)), masks[0])
    for i in (1, 2):
        x = g.conv(silu(x), hwio(p[f"stem/dw_{i}"]), stride=(2, 2), pad=(1, 1, 1, 1), groups=R.STEM)
        x = dense(g.mul(x, masks[i]), p[f"stem/pw_{i}/kernel"])
    out = p["stem/out/kernel"].reshape(R.STEM, 10, R.DIM).transpose(2, 0, 1)[..., None]
    x = named["stem"] = g.conv(silu(x), out, name="stem")
    valid = masks[2]
    kbias = g.reshape(g.mul(g.sub(valid, 1.0), 1e4), (1, 1, T, 1))
    cos, sin = (g.const(t.T[None, None], n) for t, n in zip(R.rope_tables(T), ("cos", "sin"), strict=True))

    stream = g.concat([x] * R.LANES, 1)
    for layer in range(R.LAYERS):
        proj = dense(norm(stream), *fold_mhc(p, "encoder", layer))
        pre = sigmoid(g.slice(proj, 1, 0, R.LANES))
        post = g.mul(sigmoid(g.slice(proj, 1, R.LANES, 2 * R.LANES)), 2.0)
        res = sinkhorn(g.reshape(g.slice(proj, 1, 2 * R.LANES, proj.shape[1]), (1, R.LANES, R.LANES, T)))
        lanes = [g.slice(stream, 1, n * R.DIM, (n + 1) * R.DIM) for n in range(R.LANES)]
        u = g.mul(g.slice(pre, 1, 0, 1), lanes[0])
        for n in range(1, R.LANES):
            u = g.add(u, g.mul(g.slice(pre, 1, n, n + 1), lanes[n]))
        y = block(u, layer, valid, kbias, cos, sin)
        mixed = []
        for i in range(R.LANES):
            acc = g.mul(g.slice(post, 1, i, i + 1), y)
            for j in range(R.LANES):
                acc = g.add(acc, g.mul(g.slice(res, 1, i * R.LANES + j, i * R.LANES + j + 1), lanes[j]))
            mixed.append(acc)
        stream = named[f"layer{layer}"] = g.concat(mixed, 1, name=f"layer{layer}")

    lanes = [g.mul(g.slice(stream, 1, n * R.DIM, (n + 1) * R.DIM), 1.0 / R.LANES) for n in range(R.LANES)]
    mean = g.add(g.add(lanes[0], lanes[1]), g.add(lanes[2], lanes[3]))
    g.output(g.mul(norm(mean), column(1 + p["encoder/final_norm/scale"].astype(np.float64)), "encoder"))
    for name in probes:
        g.output(named[name])
    return g


def write_decoder(path, p, max_tokens):
    """decoder.bin: a 72-byte header with the geometry, a float32 section of vectors and Kronecker factors, then a
    16-bit section of FP16 matrices ([out][in] for matrix-vector products) and the two uint16 HadamardMLP
    permutations, each section in the order samples/whistle/decoder.cpp reads it."""
    def L(name, layer):
        return p[f"stack/layers/block/{name}"][layer].astype(np.float64)

    f32, f16 = [], []
    a, b = (p[f"stack/layers/block/hadamard_mlp/w1{f}"].shape[1] for f in "ab")
    f32.append(1 + p["stack/final_norm/scale"].astype(np.float64))
    f16 += [p["embedding/embedding"], R.sigmoid(p["pe_gate"]) * R.sinusoids(frames(FRAMES)),
            np.concatenate([L(f"cross_attn/{n}_proj/kernel", i) for i in range(R.LAYERS) for n in "kv"], 1)]
    for i in range(R.LAYERS):
        kernel, bias = fold_mhc(p, "stack", i)

        def h(name, i=i):
            return L(f"hadamard_mlp/{name}", i)

        s = 1 + L("pre_hada_norm/scale", i)
        f32 += [bias, np.concatenate([L(f"self_attn/{n}_taps", i) for n in "qkv"], 1),
                (1 + L("self_attn/q_norm/scale", i)) / math.sqrt(R.QK), 1 + L("self_attn/k_norm/scale", i),
                (1 + L("post_attn_norm/scale", i)) * R.sigmoid(L("attn_gate", i)),
                (1 + L("cross_attn/q_norm/scale", i)) / math.sqrt(R.QK), 1 + L("cross_attn/k_norm/scale", i),
                (1 + L("post_cross_norm/scale", i)) * R.sigmoid(L("cross_gate", i)),
                s[:, None] * h("cond_v"), h("cond_u") * h("d2"), h("d2"), h("b2"), s * h("d1"),
                h("w1a"), h("w1b"), h("w2a"), h("w2b"), h("d3"), h("w3a"), h("w3b"), h("d4")]
        f16 += [kernel.T,
                ((1 + L("ZCRMSNorm_0/scale", i))[:, None] *
                 np.concatenate([L(f"self_attn/{n}_proj/kernel", i) for n in ("q", "k", "v", "gate")], 1)).T,
                L("self_attn/out_proj/kernel", i).T,
                ((1 + L("cross_norm/scale", i))[:, None] *
                 np.concatenate([L(f"cross_attn/{n}_proj/kernel", i) for n in ("q", "gate")], 1)).T,
                L("cross_attn/out_proj/kernel", i).T]
    for site in range(len(R.SITES)):
        e = f"engrams_{site}/"
        f32.append(p[e + "taps"])
        f16 += [p[e + "embedding"], np.concatenate([p[e + "key_proj/kernel"], p[e + "value_proj/kernel"]], 1).T]
    with np.errstate(over="ignore"):  # an overflow becomes inf, which the check below reports
        f32 = [np.ascontiguousarray(x, "<f4") for x in f32]
        f16 = [np.ascontiguousarray(x, "<f2") for x in f16] + [np.asarray(R.hada_perms(), "<u2")]
    if not all(np.isfinite(x).all() for x in f32 + f16[:-1]):
        raise ValueError("decoder weights are non-finite or overflow float32/float16")
    n32, n16 = sum(x.size for x in f32), sum(x.size for x in f16)
    with open(path, "wb") as f:
        f.write(struct.pack("<8s16I", DECODER_MAGIC, DECODER_VERSION, R.VOCAB, R.TEXT, R.LAYERS, R.LANES, R.DIM,
                            R.HEADS, R.KV_HEADS, R.QK, R.V, a, b, max_tokens, frames(FRAMES), n32, n16))
        for x in f32 + f16:
            f.write(x.tobytes())


def feeds(mel, valid, mel_frames):
    x = np.zeros((R.MELS, mel_frames), np.float32)
    x[:, :len(mel)] = mel.T
    return {"mel": x, "valid": (np.arange(mel_frames) < valid).astype(np.float32)}


def compare(a, b):
    cos = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-30)
    return float(np.abs(a - b).max()), float(cos.min())


def synthetic_clip(seed, n):
    rng = np.random.default_rng([seed, n])
    t = np.arange(n) / R.RATE
    tone = sum(rng.uniform(0.05, 0.2) * np.sin(2 * np.pi * (rng.uniform(80, 4000) * t + rng.uniform(-300, 300) * t * t))
               for _ in range(4))
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.5, 4) * t)
    return np.clip(tone * envelope + 0.02 * rng.standard_normal(n), -1, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", type=int, metavar="SEED", help="deterministic random weights of the real shapes")
    source.add_argument("--checkpoint", type=Path, metavar="PATH", help="Cactus-Compute/whistle safetensors file")
    source.add_argument("--download", action="store_true",
                        help="fetch the pinned checkpoint into ~/Library/Caches/ane-dictate")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audio", type=Path, nargs="*", default=[],
                        help="mono 16 kHz PCM16 WAVs to verify and write references for")
    parser.add_argument("--cases", action="store_true", help="also generate synthetic edge-length clips into OUT")
    parser.add_argument("--probe", default="", help="comma-separated extra outputs: stem, layer0..layer7")
    parser.add_argument("--lang", choices=R.LANGUAGES + ("auto",), default="auto", help="reference decode language")
    parser.add_argument("--max-tokens", type=int, default=R.MAX_TOKENS, metavar="N",
                        help=f"decoder sequence cap including BOS and the language tag, 3 to {R.MAX_TOKENS}")
    args = parser.parse_args()
    if not 3 <= args.max_tokens <= R.MAX_TOKENS:
        parser.error(f"--max-tokens expects 3 to {R.MAX_TOKENS}")
    probes = [s for s in args.probe.split(",") if s]
    if len(set(probes)) != len(probes) or not set(probes) <= set(PROBES):
        parser.error(f"--probe expects distinct names from {', '.join(PROBES)}")

    if args.synthetic is not None:
        params, vocab = R.synthetic(args.synthetic), pieces(None)
    else:
        params = R.load(download(*CHECKPOINT) if args.download else args.checkpoint)
        vocab = pieces(download(*VOCAB))
    args.out.mkdir(parents=True, exist_ok=True)
    write_decoder(args.out / "decoder.bin", params, args.max_tokens)
    (args.out / "vocab.bin").write_bytes(vocab_bin(vocab))
    clips = []
    for path in args.audio:
        clips.append((path.stem, R.read_wav(path)))
    if args.cases:
        for n in CASES + (R.MAX_SAMPLES + 1,):
            R.write_wav(args.out / f"case_{n}.wav", synthetic_clip(args.synthetic or 0, n))
            clips.append((f"case_{n}", R.read_wav(args.out / f"case_{n}.wav")))
    weights = ir.Weights()
    graphs = [build(params, name, n, weights, probes) for name, n in BUCKETS.items()]
    (args.out / "encoder.mil").write_text(ir.mil(graphs))
    (args.out / "weight.bin").write_bytes(weights.bin())
    small = sum(int(((np.abs(b) < 2.0 ** -14) & (b != 0)).sum()) for b in weights.blobs)
    zero = sum(int(((b.astype(np.float16) == 0) & (b != 0)).sum()) for b in weights.blobs)
    print(f"graph: {len(graphs)} functions of {len(graphs[0].nodes)} ops for "
          f"{', '.join(str(n) for n in BUCKETS.values())} mel frames, "
          f"{sum(b.size for b in weights.blobs) * 2 / 2**20:.1f} MiB shared FP16 weights, "
          f"{small} subnormal and {zero} flushed weights")

    worst = 0.0
    for name, wav in clips:
        if not R.HOP <= len(wav) <= R.MAX_SAMPLES:
            print(f"{name}: {len(wav)} samples outside 160 to 480000; no reference written")
            continue
        mel, valid = R.features(wav)
        feeds(mel, valid, FRAMES)["mel"].tofile(args.out / f"{name}.features.f32")
        ref, n = R.encode(params, mel, valid)
        ref = ref[:n]
        ref.tofile(args.out / f"{name}.encoder.f32")
        graph = min((g for g in graphs if g.inputs[0].shape[3] > valid), key=lambda g: g.inputs[0].shape[3])
        fed = feeds(mel, valid, graph.inputs[0].shape[3])
        ir32 = graph.run(fed)
        ir16 = graph.run(fed, fp16=True)
        for probe in probes:
            ir32[probe].tofile(args.out / f"{name}.{probe}.f32")
        e32, c32 = compare(ir32["encoder"][0, :, 0, :n].T, ref)
        e16, c16 = compare(ir16["encoder"][0, :, 0, :n].T, ref)
        print(f"{name}: {n} frames in {graph.name}; IR FP32 vs reference max|err| {e32:.2e} min cos {c32:.8f}; "
              f"FP16 emulation max|err| {e16:.3g} min cos {c16:.6f}")
        if not np.isfinite(ir16["encoder"]).all():
            raise RuntimeError(f"{name}: FP16 emulation produced non-finite values")
        if not e32 <= 1e-3 or frames(valid) != n:
            raise RuntimeError(f"{name}: folded graph disagrees with the reference")
        worst = max(worst, 1 - c16)
        tokens, logits = R.transcribe(params, ref, None if args.lang == "auto" else args.lang, args.max_tokens)
        tokens.astype("<i4").tofile(args.out / f"{name}.tokens.i32")
        logits.tofile(args.out / f"{name}.logits.f32")
        text = R.detokenize(vocab, tokens).decode("utf-8", "replace")
        print(f"{name}: {len(tokens)} tokens, {vocab[tokens[1]].decode()} {text!r}")
    print(f"ok: worst FP16-emulated per-frame cosine {1 - worst:.6f}")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(str(error))
