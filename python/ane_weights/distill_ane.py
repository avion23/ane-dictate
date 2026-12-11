"""End-to-end MLX ANE-STE self-distillation for `parakeet-tdt-0.6b-v3-ane-q4`.

Simulates exact M4 Max 65,536-entry FP16 hardware LUTs (`sigmoid` / `silu`) and group-32 4-bit
quantization via Straight-Through Estimators (STE), while enforcing residual-stream norm
conditioning (`sum(x^2) < 10,000 << 32,768`) so unguarded 1-op `mb.layer_norm` runs with
zero sticky-Inf events even under 0 dBFS speech + impulse stress inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from enum import StrEnum
from functools import partial
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_map
from scipy.signal import butter, fftconvolve, sosfilt

from ane_weights.acoustics import live_frontier_pairs, multi_condition_pairs
from ane_weights.audio import (
    QUIET_SPEECH_RMS_DBFS,
    SAY_BIN,
    build_stress_audio_clips,
    compute_mel,
    pink_noise,
    quiet_speech_copy,
    read_wav_f32,
    synthesize_say,
    write_wav_f32,
)
from ane_weights.gauges import apply_residual_scale_gauge, residual_stream_alphas
from ane_weights.geometry import checkpoint_health_stats
from ane_weights.gptq import (
    compute_parakeet_outlier_sets,
    discover_wav_paths,
    expected_parakeet_linear_ops,
    read_audio_16k_f32,
)
from ane_weights.parakeet_ref import (
    ParakeetMLX,
    _dw_conv1d,
    _guarded_layer_norm,
    _layer_norm,
    _lstm_pred_step,
    _rel_shift,
    _silu,
    build_right_context_attn_mask,
    cap_mlx_cache,
    relative_positions_mlx,
)
from ane_weights.policy import (
    ANE_M2_ACC_LIMIT,
    FP16_MAX,
    LINEAR2_PRE_SCALE,
    LN_EPS_FP16,
    LN_MAX_EPS_OVER_MIN_VAR,
    Q8_FP16_SCALE_FLOOR,
    Q8_INT8_MAX,
    LnGuard,
    conformer_bn_scale,
    default_cache_dir,
    encoder_layer_prefix,
    fold_conformer_bn,
    ln_is_guarded,
)
from ane_weights.safetensors_io import (
    DERIVED_META_KEY,
    STAGE_META_KEY,
    derived_safetensors_metadata,
    link_companion_files,
    load_safetensors_numpy,
    load_vocab,
    read_safetensors_metadata,
    resolve_safetensors_path,
    resolve_stock_safetensors_path,
    save_safetensors_numpy,
    sha256_file,
)
from ane_weights.tdt_loss import tdt_joint_utterance_loss
from ane_weights.transforms import (
    apply_algebraic_gauges,
    apply_fix_pipeline,
    measure_residual_ln_stats,
    recanonicalize_and_regauge,
    residual_gauge_report,
)
from ane_weights.types import (
    BLANK_ID,
    D_MODEL,
    DURATIONS,
    HEAD_DIM,
    HEADS,
    LAYERS,
    MAX_SYMBOLS,
    PRED_DIM,
    RATE,
    SUB_CHANNELS,
    SUB_FREQ,
    VOCAB,
    MagMode,
)

# 96 disjoint unlabeled self-distillation sentences (zero overlap with eval/quality.py, bench/latency.py,
# LibriSpeech human test clips, or gptq.CALIBRATION_PROMPTS).
DISTILL_PROMPTS: tuple[str, ...] = (
    "A gentle breeze rustled the cedar branches above the stone courtyard before dawn.",
    "Database migrations should always run inside explicit transactions with rollback verification.",
    "Fourteen volunteers planted maple saplings along the eastern ridge throughout Saturday morning.",
    "Remember to check tire pressure before driving across high mountain passes in January.",
    "Acoustic echo cancellation depends on accurate impulse response estimation during double talk.",
    "Fresh basil, toasted pine nuts, and aged pecorino blend smoothly into vibrant green pesto.",
    "The telemetry satellite transmitted forty eight megabytes of atmospheric temperature profiles.",
    "Engineers replaced the worn brass bearings with ceramic races to reduce rotational friction.",
    "Every morning at six thirty, bakeries along the harbor unload warm sourdough loaves.",
    "Linear programming relaxations often reveal tight lower bounds for combinatorial scheduling.",
    "Wildflowers bloomed early across the coastal bluffs after weeks of steady spring rain.",
    "Please double check the shipping manifest before sealing the refrigerated container.",
    "Violinists tuned their strings carefully while the conductor reviewed the opening tempo.",
    "Solar microgrids kept critical clinic equipment online throughout the regional blackout.",
    "High precision calipers measured the machined aluminum housing within five micrometers.",
    "Autumn fog drifted slowly through the redwood canyon as hikers reached the summit.",
    "Distributed consensus protocols tolerate delayed packets without violating safety invariants.",
    "Caramelized onions add deep savory sweetness to traditional French buckwheat galettes.",
    "Seismographs detected minor tremors twenty kilometers offshore shortly after midnight.",
    "Always label sample vials with both collection timestamp and solvent concentration.",
    "Cardinals and blue jays gathered around the backyard feeder following the snowstorm.",
    "Compiler vectorization passes fused three consecutive elementwise loops into a single kernel.",
    "Museum conservators cleaned centuries of soot from the Renaissance fresco using soft brushes.",
    "Reserve two conference rooms on Wednesday afternoon for the quarterly architecture review.",
    "Tidal currents surge rapidly through narrow rocky channels between the outer islands.",
    "Roasted beets pair nicely with whipped goat cheese, walnuts, and citrus vinaigrette.",
    "Checksums verified that every archived disk image survived migration without bit flips.",
    "Geologists mapped ancient basalt flows exposed along the vertical river gorge walls.",
    "Clear documentation helps new contributors understand subtle invariants in legacy modules.",
    "Cyclists climbed twelve switchbacks before descending into the sunlit valley below.",
    "Refrigerant compressors require periodic leak inspection to maintain peak thermal efficiency.",
    "Cellists practiced sustained bow strokes to achieve a warmer tone in the lower register.",
    "Automated nightly builds flagged a minor regression in floating point rounding behavior.",
    "Sea otters floated effortlessly among giant kelp fronds near the sheltered cove.",
    "Simmer vegetable broth slowly with bay leaves, peppercorns, and charred ginger slices.",
    "Observatories scheduled deep sky exposures during the darkest phase of the lunar cycle.",
    "Compact heat exchangers transfer waste warmth from exhaust ducts into incoming fresh air.",
    "Librarians digitized fragile nineteenth century maritime charts onto archival storage.",
    "Keep emergency flashlights and spare alkaline batteries inside an accessible kitchen drawer.",
    "Hummingbirds hovered briefly beside crimson salvias before darting toward the pine trees.",
    "Matrix factorization uncovered latent seasonal patterns across regional electricity demand.",
    "Bronze bells chimed across the cobblestone plaza just as evening lanterns flickered on.",
    "Verify that every sensor channel reports finite readings after cold boot initialization.",
    "Mountain goats navigated steep granite ledges effortlessly above the glacial moraine.",
    "Whisk egg yolks steadily over gentle steam until the custard coats the wooden spoon.",
    "Packet captures confirmed that congestion control stabilized throughput within two seconds.",
    "Pelicans glided inches above breaking surf along the empty morning shoreline.",
    "Store roasted coffee beans inside opaque airtight canisters away from direct sunlight.",
    "Spectrometers resolved faint sodium emission lines from the distant exoplanet atmosphere.",
    "Carpenters scribed curved oak molding to match the uneven plaster hallway wall.",
    "Benchmark workloads should isolate cold startup overhead from steady state execution latency.",
    "Dragonflies skimmed over calm pond reeds while frogs called from muddy banks.",
    "Blend steamed cauliflower with roasted garlic, olive oil, and lemon zest until silky.",
    "Meteorologists tracked rapidly falling barometric pressure ahead of the advancing front.",
    "Calibration weights must be handled with lint free gloves to avoid surface contamination.",
    "Swallows nested beneath wooden rafters inside the quiet agricultural barn.",
    "Cache line alignment eliminated false sharing across worker threads on multi core chips.",
    "Glaciers carved broad U shaped valleys across the northern peninsula millennia ago.",
    "Measure dry ingredients by weight rather than volume whenever baking delicate pastries.",
    "Submersible cameras filmed bioluminescent jellyfish drifting across the abyssal plain.",
    "Ensure that watchdog timers reset cleanly when background worker queues drain completely.",
    "Herons stood motionless beside shallow marsh pools waiting for silver minnows.",
    "Toasted sesame oil and rice vinegar brighten crisp cucumber salads within minutes.",
    "Laser interferometers measure sub nanometer mirror displacements inside vacuum chambers.",
    "Bookbinders stitched linen signatures tightly before gluing the marbled paper cover.",
    "Floating point accumulators overflow silently when partial sums cross hardware thresholds.",
    "Foxes trotted quietly across frosted meadows beneath a pale crescent moon.",
    "Steep loose leaf oolong tea for ninety seconds in water cooled below boiling.",
    "Traffic engineers synchronized downtown intersections to reduce idling emissions at rush hour.",
    "Sailboats tacked briskly against gusty afternoon winds across the wide bay.",
    "Profile memory bandwidth saturation before rewriting inner loops in assembly.",
    "Cranberries ripen across flooded sandy bogs throughout late October in New England.",
    "Polish cast iron skillets lightly with neutral oil while still warm from cooking.",
    "Satellite altimeters detect subtle millimeter variations in global sea surface height.",
    "Draft horses pulled heavy timber sleds along packed snow trails in quiet forests.",
    "Precompute constant projections at load time instead of repeating matrix multiplies per frame.",
    "Almonds, figs, and dark chocolate squares make practical trail rations for long hikes.",
    "Optical encoders report shaft angles with twelve bit resolution at ten kilohertz.",
    "Monsoon clouds gathered over distant limestone peaks during the humid afternoon.",
    "Keep shared state immutable whenever possible to simplify concurrent reasoning.",
    "Bakers scored rustic rye loaves deeply so steam could escape evenly in the oven.",
    "Magnetometers recorded brief geomagnetic disturbances following the solar flare.",
    "Inspect rubber hoses annually for hairline cracks near metal hose clamps.",
    "Kingfishers perched on willow branches overhanging clear gravel riffles.",
    "Reduce maple syrup gently until thick bubbles form across the copper pan.",
    "Unit tests should exercise boundary exponents, subnormals, and negative zero inputs.",
    "Barnacles encrusted weathered pilings exposed during the unusually low spring tide.",
    "Sort calibration logs chronologically before computing rolling percentile summaries.",
    "Maple leaves turned brilliant amber and scarlet along the quiet country lane.",
    "Verify checksum signatures immediately after downloading firmware bundles over cellular links.",
    "Sparrows chirped noisily inside ivy hedges as afternoon rain began tapering off.",
    "Simmering chickpeas with cumin, smoked paprika, and tomatoes yields a hearty stew.",
    "Acoustic arrays localize sound sources using microsecond time difference of arrival.",
    "Always detach debugging probes before measuring production power consumption.",
    "Canoes slipped silently across mirror smooth lake water at sunrise.",
    "Numerical stability improves dramatically when orthogonal projections remove constant offsets.",
)

MULTILINGUAL_INTERROGATIVE_PROMPTS: tuple[tuple[str, str], ...] = (
    ("en", "Did the backup server finish replicating forty two gigabytes before midnight?"),
    ("en", "Why does the right edge horizon drop punctuation when background chatter rises?"),
    ("en", "Could you confirm whether flight 418 leaves from gate twelve or nineteen?"),
    ("en", "How many milliseconds of trailing silence separate a comma from a question mark?"),
    ("en", "Should we rollback the deployment if calibration error crosses three percent?"),
    ("en", "Wait, that single weight blob saved five hundred megabytes on disk!"),
    ("de", "Können Sie prüfen, ob das Paket um 14:30 Uhr im Lager eingetroffen ist?"),
    ("de", "Warum verliert das Modell am Satzende manchmal das Fragezeichen?"),
    ("de", "Haben wir für die Besprechung am Freitag schon 250 Euro eingeplant?"),
    ("de", "Achtung, die Temperatur im Prüfraum steigt über achtunddreißig Grad!"),
    ("fr", "Pouvez-vous confirmer si la livraison arrivera avant 16h30 demain?"),
    ("fr", "Pourquoi le décodeur hésite-t-il sur les deux dernières syllabes de la phrase?"),
    ("fr", "Combien de paquets ont traversé la passerelle pendant l'essai de charge?"),
    ("fr", "Formidable, la mémoire consommée reste sous quatre-vingts mégaoctets!"),
    ("es", "¿Podrías revisar si el presupuesto de 350 euros cubre las licencias nuevas?"),
    ("es", "¿Cuándo termina la sincronización automática de los archivos cifrados?"),
    ("es", "¿Qué latencia máxima observamos durante la prueba con ruido de cafetería?"),
    ("es", "¡Excelente, ninguna palabra fantasma apareció durante los silencios largos!"),
    ("it", "Potresti controllare se l'aggiornamento parte automaticamente alle 18:15?"),
    ("it", "Quanti campioni acustici servono per stabilizzare il confine dell'ultima parola?"),
    ("it", "Perché il filtro vocale riduce il guadagno sotto quaranta decibel?"),
    ("nl", "Kun je nakijken of het rapport vóór 15:45 uur naar de klant is verzonden?"),
    ("nl", "Hoeveel geheugen gebruikt het gedeelde spraakmodel tijdens directe dictatie?"),
    ("nl", "Waarom verschijnt het vraagteken pas na driehonderd milliseconden stilte?"),
)


def _installed_say_voices() -> list[str]:
    proc = subprocess.run([SAY_BIN, "-v", "?"], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return []
    voices: list[str] = []
    for line in proc.stdout.splitlines():
        if "en_" not in line:
            continue
        head = line.split("#", 1)[0].strip()
        if not head:
            continue
        name = head.split("(", 1)[0].strip().split()[0]
        if name not in voices:
            voices.append(name)
    # Filter out novelty voices that distort speech unnaturally
    novelty = {"Albert", "Bad", "Bahh", "Bells", "Boing", "Bubbles", "Cellos", "Good", "Jester", "Organ", "Superstar",
               "Trinoids", "Whisper", "Wobble", "Zarvox"}
    clean = [v for v in voices if v not in novelty]
    return clean or ["Samantha", "Daniel"]


def _extract_lut_u16(npz_obj: Any, key: str) -> np.ndarray:
    arr = np.asarray(npz_obj[key], dtype=np.uint16).reshape(-1)
    if arr.shape != (65536,):
        raise ValueError(f"Expected 65536-entry LUT for {key!r}, got {arr.shape}")
    if "x" in npz_obj:
        x_idx = np.asarray(npz_obj["x"], dtype=np.uint16).reshape(-1)
        if x_idx.shape != (65536,):
            raise ValueError(f"Expected 65536-entry x index for {key!r}, got {x_idx.shape}")
        if not np.array_equal(x_idx, np.arange(65536, dtype=np.uint16)):
            reordered = np.empty(65536, dtype=np.uint16)
            reordered[x_idx] = arr
            return reordered
    return arr


def _read_lut_dir(lut_dir: Path) -> tuple[np.ndarray, np.ndarray, str] | None:
    """(sig_u16, silu_u16, source_tag) from ane_m4_luts.npz or act_sigmoid/act_silu.npz in `lut_dir`, else None."""
    bundle = lut_dir / "ane_m4_luts.npz"
    if bundle.is_file():
        with np.load(bundle) as z:
            return _extract_lut_u16(z, "sigmoid"), _extract_lut_u16(z, "silu"), str(bundle)
    sig_p = lut_dir / "act_sigmoid.npz"
    silu_p = lut_dir / "act_silu.npz"
    if sig_p.is_file() and silu_p.is_file():
        with np.load(sig_p) as zs, np.load(silu_p) as zl:
            return _extract_lut_u16(zs, "standalone"), _extract_lut_u16(zl, "standalone"), str(lut_dir)
    return None


def _load_luts_with_source(
    lut_dir: Path | None = None,
    *,
    allow_analytical_fallback: bool = False,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Loads 65,536-entry sigmoid/silu LUTs and returns (sig_u16, silu_u16, source_tag).

    Without `lut_dir` the silicon vectors under `default_cache_dir() / "ane_silicon_vectors"` are required;
    missing hardware LUTs raise FileNotFoundError unless `allow_analytical_fallback=True` is explicitly passed.
    """
    if lut_dir is not None:
        found = _read_lut_dir(Path(lut_dir))
        if found is None:
            raise FileNotFoundError(f"Missing ane_m4_luts.npz or act_sigmoid/silu.npz in {lut_dir}")
        return found
    silicon_dir = default_cache_dir() / "ane_silicon_vectors"
    found = _read_lut_dir(silicon_dir)
    if found is not None:
        return found
    if not allow_analytical_fallback:
        raise FileNotFoundError(
            f"Missing hardware silicon LUTs under {silicon_dir} "
            "(pass --lut-dir or allow_analytical_fallback=True for analytical FP16 tables)"
        )

    # Analytical FP16 fallback (only used when explicitly opted in via allow_analytical_fallback=True)
    x_u16 = np.arange(65536, dtype=np.uint16)
    x_f16 = x_u16.view(np.float16)
    finite_mask = np.isfinite(x_f16)
    x_f32 = np.zeros(65536, dtype=np.float32)
    x_f32[finite_mask] = x_f16[finite_mask].astype(np.float32)
    sig_f32 = 1.0 / (1.0 + np.exp(-np.clip(x_f32, -40.0, 40.0)))
    silu_f32 = x_f32 * sig_f32
    sig_f16 = np.where(finite_mask, sig_f32, np.where(x_f16 > 0, np.inf, 0.0)).astype(np.float16)
    silu_f16 = np.where(finite_mask, silu_f32, np.where(x_f16 > 0, np.inf, 0.0)).astype(np.float16)
    sig_u16 = np.where(np.isnan(x_f16), np.uint16(0x7E00), sig_f16.view(np.uint16))
    silu_u16 = np.where(np.isnan(x_f16), np.uint16(0x7E00), silu_f16.view(np.uint16))
    return sig_u16, silu_u16, "analytical_fp16"


def load_ane_activation_luts(
    lut_dir: Path | None = None,
    *,
    allow_analytical_fallback: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Loads the exact 65,536-entry uint16->uint16 M4 Max hardware LUTs for sigmoid and silu."""
    sig_u16, silu_u16, _ = _load_luts_with_source(
        lut_dir, allow_analytical_fallback=allow_analytical_fallback
    )
    return sig_u16, silu_u16


def probe_ane_luts(
    lut_dir: Path | None = None,
    *,
    allow_analytical_fallback: bool = False,
) -> dict[str, Any]:
    """Verifies the 65,536-entry M4 Max sigmoid/silu LUTs across all finite FP16 inputs."""
    sig_u16, silu_u16, source = _load_luts_with_source(
        lut_dir, allow_analytical_fallback=allow_analytical_fallback
    )
    x_f16 = np.arange(65536, dtype=np.uint16).view(np.float16)
    finite_domain = np.isfinite(x_f16)
    sig_fin = sig_u16[finite_domain].view(np.float16).astype(np.float32)
    silu_fin = silu_u16[finite_domain].view(np.float16).astype(np.float32)
    if not np.all(np.isfinite(sig_fin)):
        raise ValueError("Sigmoid LUT contains non-finite values on finite FP16 domain")
    if not np.all(np.isfinite(silu_fin)):
        raise ValueError("SiLU LUT contains non-finite values on finite FP16 domain")

    x_fin_f32 = x_f16[finite_domain].astype(np.float32)
    mid_mask = np.abs(x_fin_f32) < 16.0
    ref_sig = 1.0 / (1.0 + np.exp(-x_fin_f32[mid_mask]))
    ref_silu = x_fin_f32[mid_mask] * ref_sig
    idx_zero = int(np.float16(0.0).view(np.uint16))
    return {
        "source": source,
        "is_hardware_silicon": source != "analytical_fp16",
        "entries": int(sig_u16.size),
        "finite_domain_entries": int(np.sum(finite_domain)),
        "sigmoid_at_0": float(sig_u16[idx_zero : idx_zero + 1].view(np.float16)[0]),
        "silu_at_0": float(silu_u16[idx_zero : idx_zero + 1].view(np.float16)[0]),
        "sigmoid_max_err_lt16": float(np.max(np.abs(sig_fin[mid_mask] - ref_sig))),
        "silu_max_err_lt16": float(np.max(np.abs(silu_fin[mid_mask] - ref_silu))),
    }


def lut_u16_to_mx_f32(lut_u16: np.ndarray) -> mx.array:
    """Converts a 65,536-entry uint16 FP16 bit-table to an MLX float32 lookup array."""
    arr_f16 = np.asarray(lut_u16, dtype=np.uint16).view(np.float16)
    # Replace non-finite outputs (from Inf/NaN input indices) with 0 so table indexing never injects NaN gradients.
    arr_f32 = np.where(np.isfinite(arr_f16), arr_f16.astype(np.float32), np.float32(0.0))
    return mx.array(arr_f32, dtype=mx.float32)


def ane_lut_ste(
    x: mx.array,
    lut_f32: mx.array,
    exact_fn: Callable[[mx.array], mx.array],
) -> mx.array:
    """Exact forward M4 Max ANE hardware LUT evaluation with smooth Straight-Through Estimator gradient."""
    x_clamped = mx.clip(x, -FP16_MAX, FP16_MAX)
    idx = x_clamped.astype(mx.float16).view(mx.uint16).astype(mx.int32)
    y_lut = lut_f32[idx].astype(x.dtype)
    y_exact = exact_fn(x)
    return mx.stop_gradient(y_lut) + (y_exact - mx.stop_gradient(y_exact))


def ste_q4_group32(w: mx.array, group_size: int = 32, clip_sigma: float = 4.5) -> mx.array:
    """Straight-Through Estimator for 4-bit (`group_size=32` along out_c) quantization."""
    out_c, in_c = w.shape
    if group_size < 1 or out_c % group_size != 0:
        raise ValueError(f"out_c={out_c} must be divisible by group_size={group_size}")
    ng = out_c // group_size
    wg = w.reshape(ng, group_size, in_c)
    lo = mx.min(wg, axis=(1, 2), keepdims=True)
    hi = mx.max(wg, axis=(1, 2), keepdims=True)
    if clip_sigma > 0.0:
        mean = mx.mean(wg, axis=(1, 2), keepdims=True)
        std = mx.sqrt(mx.mean((wg - mean) ** 2, axis=(1, 2), keepdims=True) + 1e-12)
        lo = mx.maximum(lo, mean - clip_sigma * std)
        hi = mx.minimum(hi, mean + clip_sigma * std)
    step = mx.maximum((hi - lo) / 15.0, 1e-8)
    wq = mx.clip(mx.round((wg - lo) / step), 0.0, 15.0) * step + lo
    wq = wq.reshape(out_c, in_c)
    return mx.stop_gradient(wq) + (w - mx.stop_gradient(w))


def ste_q8_per_row(w: mx.array) -> mx.array:
    """Straight-Through Estimator for per-row symmetric INT8 quantization."""
    peak = mx.max(mx.abs(w), axis=1, keepdims=True)
    scale = mx.maximum(peak / Q8_INT8_MAX, Q8_FP16_SCALE_FLOOR)
    wq = mx.clip(mx.round(w / scale), -Q8_INT8_MAX, Q8_INT8_MAX) * scale
    return mx.stop_gradient(wq) + (w - mx.stop_gradient(w))


def fast_mlx_kmeans_group32(w_mx: mx.array, group_size: int = 32, n_iter: int = 8) -> mx.array:
    """Computes 16-centroid FP16 k-means LUTs per group_size output rows via sorted prefix-sum binary search."""
    out_c, in_c = w_mx.shape
    if out_c % group_size != 0:
        raise ValueError(f"out_c={out_c} must be divisible by group_size={group_size}")
    ng = out_c // group_size
    n_elems = group_size * in_c
    wg = w_mx.reshape(ng, n_elems).astype(mx.float32)
    s = mx.sort(wg, axis=1)
    p_sum = mx.concatenate([mx.zeros((ng, 1), dtype=mx.float32), mx.cumsum(s, axis=1)], axis=1)
    idx_init = np.clip(((0.5 + np.arange(16)) / 16.0 * n_elems).astype(np.int32), 0, n_elems - 1)
    c = s[:, mx.array(idx_init)]
    steps = max(int(math.ceil(math.log2(n_elems + 1))), 1)
    zeros_b = mx.zeros((ng, 1), dtype=mx.int32)
    full_b = mx.full((ng, 1), n_elems, dtype=mx.int32)
    for _ in range(n_iter):
        m = 0.5 * (c[:, :-1] + c[:, 1:])
        lo = mx.zeros((ng, 15), dtype=mx.int32)
        hi = mx.full((ng, 15), n_elems, dtype=mx.int32)
        for _ in range(steps):
            mid = (lo + hi) >> 1
            val = mx.take_along_axis(s, mx.minimum(mid, n_elems - 1), axis=1)
            go_r = val <= m
            lo = mx.where(go_r, mx.minimum(mid + 1, hi), lo)
            hi = mx.where(go_r, hi, mid)
        bounds = mx.concatenate([zeros_b, lo, full_b], axis=1)
        pref = mx.take_along_axis(p_sum, bounds, axis=1)
        sums = pref[:, 1:] - pref[:, :-1]
        cnts = (bounds[:, 1:] - bounds[:, :-1]).astype(mx.float32)
        c = mx.sort(mx.where(cnts > 0.0, sums / mx.maximum(cnts, 1.0), c), axis=1)
    return mx.clip(c, -FP16_MAX, FP16_MAX).astype(mx.float16).astype(mx.float32)


@mx.compile
def _snap_q4_compiled(w: mx.array, cents: mx.array, group_size: int = 32) -> mx.array:
    """Snaps each group_size-row block to its nearest sorted centroid via midpoint thresholds."""
    out_c, in_c = w.shape
    ng = out_c // group_size
    wg = w.reshape(ng, group_size, in_c)
    c_sorted = mx.sort(cents, axis=1)
    mids = 0.5 * (c_sorted[:, :-1] + c_sorted[:, 1:])
    parts: list[mx.array] = []
    for c0 in range(0, in_c, 1024):
        c1 = min(c0 + 1024, in_c)
        sub = wg[:, :, c0:c1]
        idx = mx.sum(sub[..., None] > mids[:, None, None, :], axis=-1).astype(mx.int32)
        wq = mx.take_along_axis(c_sorted[:, None, :], idx.reshape(ng, -1)[..., None], axis=-1).reshape(
            ng, group_size, c1 - c0
        )
        parts.append(wq)
    wq_all = mx.concatenate(parts, axis=2) if len(parts) > 1 else parts[0]
    return wq_all.reshape(out_c, in_c)


def ste_q4_kmeans(w: mx.array, cents: mx.array, group_size: int = 32) -> mx.array:
    """Straight-Through Estimator snapping each 32-row group to its 16 FP16 k-means centroids."""
    out_c, _ = w.shape
    if group_size < 1 or out_c % group_size != 0:
        raise ValueError(f"out_c={out_c} must be divisible by group_size={group_size}")
    wq_all = _snap_q4_compiled(w, cents, group_size)
    return mx.stop_gradient(wq_all) + (w - mx.stop_gradient(w))


def _apply_disturbance(rng: np.random.Generator, x: np.ndarray, idx: int) -> np.ndarray:
    mode = idx % 5
    if mode == 0:
        pad = 0.002 * pink_noise(rng, int(0.35 * RATE))
        return np.concatenate([pad, x, pad]).astype(np.float32)
    if mode == 1:
        # +12 dB SNR pink noise + 60 Hz hum + trailing pause
        sig_rms = float(np.sqrt(np.mean(x**2) + 1e-12))
        t = np.arange(len(x), dtype=np.float32) / RATE
        noise = 0.85 * pink_noise(rng, len(x)) + 0.15 * np.sin(2.0 * math.pi * 60.0 * t).astype(np.float32)
        n_rms = float(np.sqrt(np.mean(noise**2) + 1e-12))
        y = x + noise * ((sig_rms / (10.0 ** (12.0 / 20.0))) / n_rms)
        tail = 0.004 * pink_noise(rng, int(0.50 * RATE))
        return np.clip(np.concatenate([y, tail]), -0.98, 0.98).astype(np.float32)
    if mode == 2:
        # 450 ms reverb
        n_ir = int(0.45 * RATE)
        t = np.arange(n_ir, dtype=np.float32) / RATE
        ir = np.zeros(n_ir, dtype=np.float32)
        ir[0] = 1.0
        for d_ms, amp in ((11, 0.35), (23, 0.24), (37, 0.16), (53, 0.11)):
            ir[int(d_ms * RATE / 1000)] += amp
        tail_idx = int(0.02 * RATE)
        ir[tail_idx:] += 0.14 * rng.standard_normal(n_ir - tail_idx).astype(np.float32) * np.exp(
            -6.9078 * t[tail_idx:] / 0.45
        )
        y = fftconvolve(x, ir, mode="full")[: len(x)].astype(np.float32)
        y *= float(np.sqrt(np.mean(x**2) + 1e-12) / np.sqrt(np.mean(y**2) + 1e-12))
        return np.clip(y, -0.98, 0.98).astype(np.float32)
    if mode == 3:
        # Quiet dropoff + silence tail
        mid = len(x) // 2
        ramp = np.ones(len(x), dtype=np.float32)
        ramp[mid:] = 0.16
        pad = 0.0015 * pink_noise(rng, int(0.45 * RATE))
        return np.concatenate([x * ramp, pad]).astype(np.float32)
    # Bandlimited / rate-varied clean with trailing silence
    sos = butter(2, [160.0, 6200.0], btype="bandpass", fs=RATE, output="sos")
    y = sosfilt(sos, x).astype(np.float32)
    pad = 0.002 * pink_noise(rng, int(0.40 * RATE))
    return np.clip(np.concatenate([pad, y * 0.7, pad]), -0.98, 0.98).astype(np.float32)


def load_distill_corpus(
    corpus_dir: Path,
    *,
    num_clips: int | None = None,
) -> list[np.ndarray]:
    """Loads clips from an external generator corpus (manifest.json + WAVs or recursive .wav tree)."""
    src = Path(corpus_dir)
    wavs = discover_wav_paths(src)
    if not wavs:
        return []
    if num_clips is not None:
        if num_clips < 1:
            raise ValueError(f"num_clips must be >= 1, got {num_clips}")
        wavs = wavs[:num_clips]
    return [read_audio_16k_f32(p) for p in wavs]


def generate_distill_corpus(
    corpus_dir: Path,
    *,
    num_clips: int | None = 96,
    seed: int = 20261205,
    allow_tts_synthesis: bool = False,
) -> list[np.ndarray]:
    """Loads manifest/WAV corpus from `corpus_dir`, or synthesizes via `say` when `allow_tts_synthesis=True`."""
    corpus_path = Path(corpus_dir)
    # Raises for a missing manifest/WAV file path, so a mistyped manifest can never fall through to synthesis.
    loaded = load_distill_corpus(corpus_path, num_clips=num_clips)
    if loaded:
        return loaded
    if not allow_tts_synthesis:
        raise FileNotFoundError(
            f"Distillation corpus missing or empty at {corpus_path} "
            "(pass allow_tts_synthesis=True to synthesize via macOS say)"
        )

    n_target = 96 if num_clips is None else int(num_clips)
    corpus_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    voices = _installed_say_voices()
    rates = (150, 165, 180, 195, 210)
    clips: list[np.ndarray] = []

    for idx in range(n_target):
        text = DISTILL_PROMPTS[idx % len(DISTILL_PROMPTS)]
        wav_path = corpus_path / f"distill_{idx:03d}.wav"
        if wav_path.is_file():
            clips.append(read_wav_f32(wav_path))
            continue
        voice = voices[(idx + (idx // len(DISTILL_PROMPTS))) % len(voices)]
        rate = rates[(idx + (idx // len(DISTILL_PROMPTS))) % len(rates)]
        raw = synthesize_say(text, wav_path, voice, rate_wpm=rate)
        disturbed = _apply_disturbance(rng, raw, idx)
        write_wav_f32(wav_path, disturbed)
        clips.append(disturbed)

    return clips


def compute_residual_scale_alphas(
    weights: dict[str, np.ndarray],
    clips: Sequence[np.ndarray],
    *,
    target_sum_x2: float = 2000.0,
    min_alpha_l0: float | None = None,
    max_ln_eps_ratio: float = LN_MAX_EPS_OVER_MIN_VAR,
) -> list[float]:
    """Measures peak sum(x^2) and min variance at each layer's 5 LayerNorm sites and derives the scales alpha_l.

    The measured variances floor alpha_l of L1..L23 (`gauges.residual_stream_alphas`), so a layer whose worst
    frame is far above its quietest one starts above `target_sum_x2` instead of with LN_EPS_FP16 comparable to
    its variance and FP16-subnormal weights; the LayerNorm barrier of the distillation loss then has to bring
    that layer under the accumulator limit.
    """
    max_sx2, min_var = measure_residual_ln_stats(weights, clips)
    return residual_stream_alphas(
        max_sx2,
        target_sum_x2=target_sum_x2,
        min_alpha_l0=min_alpha_l0,
        layer_min_var=min_var,
        max_ln_eps_ratio=max_ln_eps_ratio,
    )


def _compute_subsampling_feat(teacher: ParakeetMLX, mel_mx: mx.array) -> mx.array:
    """Computes frozen Conv2d subsampling output [1, T, SUB_CHANNELS * SUB_FREQ] before pre_encode.out."""
    x_c = mx.expand_dims(mel_mx, -1)
    x_c = mx.maximum(mx.conv2d(x_c, teacher.sub_conv_w[0], (2, 2), (1, 1)) + teacher.sub_conv_b[0], 0.0)
    x_c = mx.conv2d(x_c, teacher.sub_conv_w[1], (2, 2), (1, 1), (1, 1), SUB_CHANNELS) + teacher.sub_conv_b[1]
    x_c = mx.maximum(mx.conv2d(x_c, teacher.sub_conv_w[2]) + teacher.sub_conv_b[2], 0.0)
    x_c = mx.conv2d(x_c, teacher.sub_conv_w[3], (2, 2), (1, 1), (1, 1), SUB_CHANNELS) + teacher.sub_conv_b[3]
    x_c = mx.maximum(mx.conv2d(x_c, teacher.sub_conv_w[4]) + teacher.sub_conv_b[4], 0.0)
    b_sz, t_len, _, _ = x_c.shape
    return mx.reshape(mx.transpose(x_c, (0, 1, 3, 2)), (b_sz, t_len, SUB_CHANNELS * SUB_FREQ))


def _pack_topk_teacher_logits(logits_2d: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Packs [S, OUTPUTS] teacher logits into compact (tok_idx uint16, tok_logits fp16, dur_logits fp16)."""
    if top_k < 1 or top_k > VOCAB + 1:
        raise ValueError(f"top_k must be in [1, {VOCAB + 1}], got {top_k}")
    tok_logits = logits_2d[:, : VOCAB + 1]
    dur_logits = np.clip(logits_2d[:, VOCAB + 1 :], -FP16_MAX, FP16_MAX).astype(np.float16)
    k_eff = min(top_k, VOCAB + 1)
    top_idx = np.argpartition(tok_logits, -k_eff, axis=1)[:, -k_eff:]
    top_vals = np.take_along_axis(tok_logits, top_idx, axis=1)
    order = np.argsort(-top_vals, axis=1)
    top_idx = np.take_along_axis(top_idx, order, axis=1)
    top_vals = np.take_along_axis(top_vals, order, axis=1)
    # Guarantee BLANK_ID is present in every step's support so blank/non-blank boundary is always calibrated.
    has_blank = np.any(top_idx == BLANK_ID, axis=1)
    for r in np.flatnonzero(~has_blank):
        top_idx[r, -1] = BLANK_ID
        top_vals[r, -1] = tok_logits[r, BLANK_ID]
    return (
        top_idx.astype(np.uint16),
        np.clip(top_vals, -FP16_MAX, FP16_MAX).astype(np.float16),
        dur_logits,
    )


def _corpus_fingerprint(
    clips: Sequence[np.ndarray],
    alphas: Sequence[float],
    top_k: int | None,
    teacher_weights: dict[str, np.ndarray],
    teacher_clips: Sequence[np.ndarray] | None = None,
    valid_samples: Sequence[int | None] | None = None,
) -> str:
    """Content digest of everything cached teacher targets are a function of: teacher weights and every sample."""
    h = hashlib.sha256()
    has_paired = teacher_clips is not None
    has_frontier = valid_samples is not None and any(v is not None for v in valid_samples)
    v_tag = "v4" if has_frontier else "v3"
    h.update(f"{v_tag};n={len(clips)};top_k={top_k};paired={int(has_paired)};".encode())
    if has_frontier and valid_samples is not None:
        h.update(",".join("" if v is None else str(int(v)) for v in valid_samples).encode() + b";")
    for a in alphas:
        h.update(f"{float(a):.7g},".encode())
    for c in clips:
        arr = np.ascontiguousarray(c, dtype=np.float32)
        h.update(arr.size.to_bytes(8, "little"))
        h.update(arr.data)
    if teacher_clips is not None:
        for tc in teacher_clips:
            arr = np.ascontiguousarray(tc, dtype=np.float32)
            h.update(arr.size.to_bytes(8, "little"))
            h.update(arr.data)
    for key in sorted(teacher_weights):
        arr = np.ascontiguousarray(teacher_weights[key])
        h.update(f"{key}:{arr.dtype.str}:{arr.shape};".encode())
        h.update(arr.data)
    return h.hexdigest()[:16]


def save_teacher_targets_cache(
    cache_path: Path,
    targets: Sequence[dict[str, Any]],
    *,
    meta: dict[str, Any],
) -> None:
    """Persists compact FP16 precomputed teacher targets to a packed, pickle-free .npz archive."""
    if not targets:
        raise ValueError("Cannot save empty teacher targets cache")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    t_lens = np.array([int(it["t_len"]) for it in targets], dtype=np.int32)
    sup_t_lens = np.array([int(it.get("supervise_t", it["t_len"])) for it in targets], dtype=np.int32)
    frontier_flags = np.array([1 if it.get("is_live_frontier") else 0 for it in targets], dtype=np.uint8)
    s_lens = np.array([int(it["step_t"].shape[0]) for it in targets], dtype=np.int32)
    payload: dict[str, Any] = {
        "meta_json": np.array(json.dumps(meta, sort_keys=True)),
        "t_lens": t_lens,
        "sup_t_lens": sup_t_lens,
        "frontier_flags": frontier_flags,
        "s_lens": s_lens,
        "sub_feat_cat": np.concatenate([np.asarray(it["sub_feat"], dtype=np.float16) for it in targets], axis=0),
        "h23_cat": np.concatenate([np.asarray(it["teacher_h23"], dtype=np.float16) for it in targets], axis=0),
        "step_t_cat": np.concatenate([np.asarray(it["step_t"], dtype=np.int32) for it in targets], axis=0),
        "pred_vecs_cat": np.concatenate([np.asarray(it["pred_vecs"], dtype=np.float16) for it in targets], axis=0),
    }
    if all("target_tokens" in it and "lattice_pred_vecs" in it for it in targets):
        payload["u_lens"] = np.array([int(np.asarray(it["target_tokens"]).shape[0]) for it in targets], dtype=np.int32)
        payload["l_lens"] = np.array(
            [int(np.asarray(it["lattice_pred_vecs"]).shape[0]) for it in targets], dtype=np.int32
        )
        payload["target_tokens_cat"] = np.concatenate(
            [np.asarray(it["target_tokens"], dtype=np.int32).reshape(-1) for it in targets], axis=0
        )
        payload["lattice_pred_vecs_cat"] = np.concatenate(
            [np.asarray(it["lattice_pred_vecs"], dtype=np.float16) for it in targets], axis=0
        )
    if "teacher_logits" in targets[0]:
        payload["logits_cat"] = np.concatenate(
            [np.asarray(it["teacher_logits"], dtype=np.float16) for it in targets], axis=0
        )
    else:
        payload["tok_topk_idx_cat"] = np.concatenate(
            [np.asarray(it["tok_topk_idx"], dtype=np.uint16) for it in targets], axis=0
        )
        payload["tok_topk_logits_cat"] = np.concatenate(
            [np.asarray(it["tok_topk_logits"], dtype=np.float16) for it in targets], axis=0
        )
        payload["dur_logits_cat"] = np.concatenate(
            [np.asarray(it["dur_logits"], dtype=np.float16) for it in targets], axis=0
        )
    tmp_path = cache_path.with_name(f".{cache_path.name}.tmp.npz")
    np.savez(str(tmp_path), **payload)
    tmp_path.replace(cache_path)


def load_teacher_targets_cache(
    cache_path: Path,
    *,
    expected_meta: dict[str, Any] | None = None,
) -> list[dict[str, Any]] | None:
    """Loads packed compact FP16 teacher targets from disk if present and matching `expected_meta`."""
    if not cache_path.is_file():
        return None
    with np.load(str(cache_path), allow_pickle=False) as z:
        stored_meta = json.loads(str(z["meta_json"].item()))
        if expected_meta is not None:
            for k, v in expected_meta.items():
                if stored_meta.get(k) != v:
                    return None
        t_lens = z["t_lens"]
        sup_t_lens = z["sup_t_lens"] if "sup_t_lens" in z else t_lens
        frontier_flags = z["frontier_flags"] if "frontier_flags" in z else np.zeros_like(t_lens, dtype=np.uint8)
        s_lens = z["s_lens"]
        sub_cat = z["sub_feat_cat"]
        h23_cat = z["h23_cat"]
        step_t_cat = z["step_t_cat"]
        pred_cat = z["pred_vecs_cat"]
        has_full = "logits_cat" in z
        logits_cat = z["logits_cat"] if has_full else None
        idx_cat = z["tok_topk_idx_cat"] if not has_full else None
        val_cat = z["tok_topk_logits_cat"] if not has_full else None
        dur_cat = z["dur_logits_cat"] if not has_full else None
        has_lattice = all(k in z for k in ("u_lens", "l_lens", "target_tokens_cat", "lattice_pred_vecs_cat"))
        u_lens = z["u_lens"] if has_lattice else None
        l_lens = z["l_lens"] if has_lattice else None
        tok_cat = z["target_tokens_cat"] if has_lattice else None
        lat_pv_cat = z["lattice_pred_vecs_cat"] if has_lattice else None

    items: list[dict[str, Any]] = []
    t_off = 0
    s_off = 0
    u_off = 0
    l_off = 0
    for idx_i, (t_len_np, sup_np, f_flag, s_len_np) in enumerate(
        zip(t_lens, sup_t_lens, frontier_flags, s_lens, strict=True)
    ):
        t_l = int(t_len_np)
        s_l = int(s_len_np)
        rec: dict[str, Any] = {
            "sub_feat": np.ascontiguousarray(sub_cat[t_off : t_off + t_l], dtype=np.float16),
            "t_len": t_l,
            "supervise_t": int(sup_np),
            "is_live_frontier": bool(int(f_flag)),
            "teacher_h23": np.ascontiguousarray(h23_cat[t_off : t_off + t_l], dtype=np.float16),
            "step_t": np.ascontiguousarray(step_t_cat[s_off : s_off + s_l], dtype=np.int32),
            "pred_vecs": np.ascontiguousarray(pred_cat[s_off : s_off + s_l], dtype=np.float16),
        }
        if has_lattice:
            assert u_lens is not None and l_lens is not None and tok_cat is not None and lat_pv_cat is not None
            u_l = int(u_lens[idx_i])
            l_l = int(l_lens[idx_i])
            rec["target_tokens"] = np.ascontiguousarray(tok_cat[u_off : u_off + u_l], dtype=np.int32)
            rec["lattice_pred_vecs"] = np.ascontiguousarray(lat_pv_cat[l_off : l_off + l_l], dtype=np.float16)
            u_off += u_l
            l_off += l_l
        if has_full:
            assert logits_cat is not None
            rec["teacher_logits"] = np.ascontiguousarray(logits_cat[s_off : s_off + s_l], dtype=np.float16)
        else:
            assert idx_cat is not None and val_cat is not None and dur_cat is not None
            rec["tok_topk_idx"] = np.ascontiguousarray(idx_cat[s_off : s_off + s_l], dtype=np.uint16)
            rec["tok_topk_logits"] = np.ascontiguousarray(val_cat[s_off : s_off + s_l], dtype=np.float16)
            rec["dur_logits"] = np.ascontiguousarray(dur_cat[s_off : s_off + s_l], dtype=np.float16)
        items.append(rec)
        t_off += t_l
        s_off += s_l
    return items


def extract_teacher_targets(
    teacher: ParakeetMLX,
    student_ref: ParakeetMLX,
    clips: Sequence[np.ndarray],
    *,
    teacher_clips: Sequence[np.ndarray] | None = None,
    valid_samples: Sequence[int | None] | None = None,
    top_k: int | None = None,
    compact_fp16: bool = True,
    cache_path: Path | None = None,
    cache_meta: dict[str, Any] | None = None,
    progress: bool = False,
) -> list[dict[str, Any]]:
    """Precomputes compact teacher h_23, TDT logits/top-k, and gauge-aligned student_ref pred_vecs.

    When `teacher_clips` is supplied (clean-teacher / noisy-student denoising distillation), `sub_feat` is
    computed from `clips[i]` (the disturbed student audio) while `teacher_h23`, `step_t`, `pred_vecs`, and
    `teacher_logits` are computed from `teacher_clips[i]` (the sample-aligned clean reference audio).
    """
    if teacher_clips is not None and len(teacher_clips) != len(clips):
        raise ValueError(f"teacher_clips length {len(teacher_clips)} != clips length {len(clips)}")
    if valid_samples is not None and len(valid_samples) != len(clips):
        raise ValueError(f"valid_samples length {len(valid_samples)} != clips length {len(clips)}")
    if cache_path is not None:
        cached = load_teacher_targets_cache(cache_path, expected_meta=cache_meta)
        if cached is not None:
            return cached

    embed_np = np.array(teacher.embed_w, dtype=np.float32)
    out_w = np.array(teacher.joint_out_w, dtype=np.float32)
    out_b = np.array(teacher.joint_out_b, dtype=np.float32)
    wx_list = [np.array(m, dtype=np.float32) for m in teacher.lstm_wx]
    wh_list = [np.array(m, dtype=np.float32) for m in teacher.lstm_wh]
    b_list = [np.array(m, dtype=np.float32) for m in teacher.lstm_b]
    pred_w = np.array(teacher.joint_pred_w, dtype=np.float32)
    pred_b = np.array(teacher.joint_pred_b, dtype=np.float32)

    s_wx_list = [np.array(m, dtype=np.float32) for m in student_ref.lstm_wx]
    s_wh_list = [np.array(m, dtype=np.float32) for m in student_ref.lstm_wh]
    s_b_list = [np.array(m, dtype=np.float32) for m in student_ref.lstm_b]
    s_pred_w = np.array(student_ref.joint_pred_w, dtype=np.float32)
    s_pred_b = np.array(student_ref.joint_pred_b, dtype=np.float32)

    target_dtype = np.float16 if compact_fp16 else np.float32
    items: list[dict[str, Any]] = []
    for c_idx, clip in enumerate(clips):
        t_clip = teacher_clips[c_idx] if teacher_clips is not None else clip
        v_samp = valid_samples[c_idx] if valid_samples is not None else None
        if v_samp is None and t_clip.size != clip.size:
            raise ValueError(
                f"teacher_clips[{c_idx}] length {t_clip.size} != student clips[{c_idx}] length {clip.size}"
            )
        if v_samp is not None and not (0 < int(v_samp) <= min(clip.size, t_clip.size)):
            raise ValueError(
                f"valid_samples[{c_idx}]={v_samp} out of range for student={clip.size}, teacher={t_clip.size}"
            )
        mel_np, _ = compute_mel(clip, mag_mode=MagMode.L2)
        mel_mx = mx.array(mel_np, dtype=mx.float32)
        sub_feat = _compute_subsampling_feat(teacher, mel_mx)
        if t_clip is clip:
            t_mel_mx = mel_mx
        else:
            t_mel_np, _ = compute_mel(t_clip, mag_mode=MagMode.L2)
            t_mel_mx = mx.array(t_mel_np, dtype=mx.float32)
        enc_proj, t_states = teacher.encode_all(t_mel_mx, return_hidden=True)
        assert t_states is not None
        t_h23 = t_states[-1][0]
        mx.eval(sub_feat, enc_proj, t_h23)
        t_len = int(sub_feat.shape[1])
        t_full_len = int(t_h23.shape[0])
        if v_samp is None:
            if t_len != t_full_len:
                raise ValueError(
                    f"clip {c_idx}: student sub_feat frames {t_len} != teacher h23 frames {t_full_len}"
                )
            sup_t = t_len
        else:
            # FastConformer stride is 8 * 160 = 1280 samples (80 ms); supervise active prefix frames before 240 ms pad.
            sup_t = max(1, min(t_len, t_full_len, int(v_samp) // 1280))
        enc_np = np.array(enc_proj[0], dtype=np.float32)
        h_s = np.zeros((2, PRED_DIM), dtype=np.float32)
        c_s = np.zeros((2, PRED_DIM), dtype=np.float32)
        sh_s = np.zeros((2, PRED_DIM), dtype=np.float32)
        sc_s = np.zeros((2, PRED_DIM), dtype=np.float32)
        embed_row = np.zeros(PRED_DIM, dtype=np.float32)
        pred_vec, h_s, c_s = _lstm_pred_step(embed_row, h_s, c_s, wx_list, wh_list, b_list, pred_w, pred_b)
        s_pred_vec, sh_s, sc_s = _lstm_pred_step(
            embed_row, sh_s, sc_s, s_wx_list, s_wh_list, s_b_list, s_pred_w, s_pred_b
        )
        stale = False

        t_steps: list[int] = []
        pred_vecs: list[np.ndarray] = []
        t_logits: list[np.ndarray] = []
        target_tokens: list[int] = []
        lattice_pred_vecs: list[np.ndarray] = [s_pred_vec.copy()]
        step = 0
        symbols = 0
        while step < sup_t:
            if stale:
                pred_vec, h_s, c_s = _lstm_pred_step(embed_row, h_s, c_s, wx_list, wh_list, b_list, pred_w, pred_b)
                s_pred_vec, sh_s, sc_s = _lstm_pred_step(
                    embed_row, sh_s, sc_s, s_wx_list, s_wh_list, s_b_list, s_pred_w, s_pred_b
                )
                lattice_pred_vecs.append(s_pred_vec.copy())
                stale = False
            hidden = np.maximum(enc_np[step] + pred_vec, 0.0)
            logits = out_w @ hidden + out_b
            t_steps.append(step)
            pred_vecs.append(s_pred_vec.copy())
            t_logits.append(logits.astype(np.float32))
            tok_id = int(np.argmax(logits[: VOCAB + 1]))
            dur_idx = int(np.argmax(logits[VOCAB + 1 :]))
            skip = DURATIONS[dur_idx]
            if tok_id != BLANK_ID:
                target_tokens.append(tok_id)
                embed_row = embed_np[tok_id]
                stale = True
            advance = 1 if (tok_id == BLANK_ID and skip == 0) else skip
            step += advance
            if advance != 0:
                symbols = 0
            else:
                symbols += 1
                if symbols >= MAX_SYMBOLS:
                    step += 1
                    symbols = 0

        sub_np = np.array(sub_feat[0], dtype=np.float32)
        h23_raw = np.array(t_h23, dtype=np.float32)
        if v_samp is None:
            h23_np = h23_raw
        else:
            h23_np = np.zeros((t_len, h23_raw.shape[-1]), dtype=np.float32)
            h23_np[:sup_t] = h23_raw[:sup_t]
        pv_np = np.stack(pred_vecs).astype(np.float32)
        lg_np = np.stack(t_logits).astype(np.float32)
        if compact_fp16:
            sub_np = np.clip(sub_np, -FP16_MAX, FP16_MAX).astype(target_dtype)
            h23_np = np.clip(h23_np, -FP16_MAX, FP16_MAX).astype(target_dtype)
            pv_np = np.clip(pv_np, -FP16_MAX, FP16_MAX).astype(target_dtype)

        if stale:
            _, _, _ = _lstm_pred_step(embed_row, h_s, c_s, wx_list, wh_list, b_list, pred_w, pred_b)
            s_pred_vec, sh_s, sc_s = _lstm_pred_step(
                embed_row, sh_s, sc_s, s_wx_list, s_wh_list, s_b_list, s_pred_w, s_pred_b
            )
            lattice_pred_vecs.append(s_pred_vec.copy())
        lat_pv_np = np.stack(lattice_pred_vecs).astype(np.float32)
        if compact_fp16:
            lat_pv_np = np.clip(lat_pv_np, -FP16_MAX, FP16_MAX).astype(target_dtype)
        rec: dict[str, Any] = {
            "sub_feat": np.ascontiguousarray(sub_np),
            "t_len": t_len,
            "supervise_t": sup_t,
            "is_live_frontier": v_samp is not None,
            "teacher_h23": np.ascontiguousarray(h23_np),
            "step_t": np.asarray(t_steps, dtype=np.int32),
            "pred_vecs": np.ascontiguousarray(pv_np),
            "target_tokens": np.asarray(target_tokens, dtype=np.int32),
            "lattice_pred_vecs": np.ascontiguousarray(lat_pv_np),
        }
        if top_k is not None:
            tok_idx, tok_vals, dur_vals = _pack_topk_teacher_logits(lg_np, top_k)
            rec["tok_topk_idx"] = tok_idx
            rec["tok_topk_logits"] = tok_vals
            rec["dur_logits"] = dur_vals
        else:
            if compact_fp16:
                lg_np = np.clip(lg_np, -FP16_MAX, FP16_MAX).astype(np.float16)
            rec["teacher_logits"] = np.ascontiguousarray(lg_np)
        items.append(rec)

        if progress and (c_idx + 1) % 64 == 0:
            print(f"  [teacher] cached {c_idx + 1}/{len(clips)} clips ...", flush=True)

    if cache_path is not None:
        save_teacher_targets_cache(cache_path, items, meta=cache_meta or {"num_clips": len(items)})
    return items


def _build_student_params(weights: dict[str, np.ndarray]) -> dict[str, Any]:
    """Packs trainable encoder + joint.enc parameters into an MLX pytree."""
    layers_p: list[dict[str, mx.array]] = []
    macaron = np.float32(LINEAR2_PRE_SCALE)
    for i in range(LAYERS):
        p = encoder_layer_prefix(i)
        dw_w, dw_b = fold_conformer_bn(
            weights[p + "conv.batch_norm.weight"],
            weights[p + "conv.batch_norm.bias"],
            weights[p + "conv.batch_norm.running_mean"],
            weights[p + "conv.batch_norm.running_var"],
            weights[p + "conv.depthwise_conv.weight"],
        )
        qkv_w = np.concatenate(
            [
                weights[p + "self_attn.linear_q.weight"],
                weights[p + "self_attn.linear_k.weight"],
                weights[p + "self_attn.linear_v.weight"],
            ],
            axis=0,
        ).astype(np.float32)
        layers_p.append(
            {
                "ff1_nw": mx.array(weights[p + "norm_feed_forward1.weight"].astype(np.float32)),
                "ff1_nb": mx.array(weights[p + "norm_feed_forward1.bias"].astype(np.float32)),
                "ff1_w1": mx.array(weights[p + "feed_forward1.linear1.weight"].astype(np.float32)),
                "ff1_w2": mx.array(weights[p + "feed_forward1.linear2.weight"].astype(np.float32) * macaron),
                "att_nw": mx.array(weights[p + "norm_self_att.weight"].astype(np.float32)),
                "att_nb": mx.array(weights[p + "norm_self_att.bias"].astype(np.float32)),
                "qkv_w": mx.array(qkv_w),
                "att_out_w": mx.array(weights[p + "self_attn.linear_out.weight"].astype(np.float32)),
                "pos_w": mx.array(weights[p + "self_attn.linear_pos.weight"].astype(np.float32)),
                "pos_u": mx.array(weights[p + "self_attn.pos_bias_u"].astype(np.float32)),
                "pos_v": mx.array(weights[p + "self_attn.pos_bias_v"].astype(np.float32)),
                "conv_nw": mx.array(weights[p + "norm_conv.weight"].astype(np.float32)),
                "conv_nb": mx.array(weights[p + "norm_conv.bias"].astype(np.float32)),
                "pw1_w": mx.array(
                    weights[p + "conv.pointwise_conv1.weight"].astype(np.float32).reshape(2 * D_MODEL, D_MODEL)
                ),
                "dw_w": mx.array(dw_w),
                "dw_b": mx.array(dw_b),
                "pw2_w": mx.array(
                    weights[p + "conv.pointwise_conv2.weight"].astype(np.float32).reshape(D_MODEL, D_MODEL)
                ),
                "ff2_nw": mx.array(weights[p + "norm_feed_forward2.weight"].astype(np.float32)),
                "ff2_nb": mx.array(weights[p + "norm_feed_forward2.bias"].astype(np.float32)),
                "ff2_w1": mx.array(weights[p + "feed_forward2.linear1.weight"].astype(np.float32)),
                "ff2_w2": mx.array(weights[p + "feed_forward2.linear2.weight"].astype(np.float32) * macaron),
                "out_nw": mx.array(weights[p + "norm_out.weight"].astype(np.float32)),
                "out_nb": mx.array(weights[p + "norm_out.bias"].astype(np.float32)),
            }
        )
    return {
        "sub_out_w": mx.array(weights["encoder.pre_encode.out.weight"].astype(np.float32)),
        "sub_out_b": mx.array(weights["encoder.pre_encode.out.bias"].astype(np.float32)),
        "layers": layers_p,
        "joint_enc_w": mx.array(weights["joint.enc.weight"].astype(np.float32)),
        "joint_enc_b": mx.array(weights["joint.enc.bias"].astype(np.float32)),
    }


def _export_student_params(base_weights: dict[str, np.ndarray], params: dict[str, Any]) -> dict[str, np.ndarray]:
    """Writes trained MLX parameters back into a Parakeet safetensors-compatible dict."""
    out = {k: np.array(v, copy=True) for k, v in base_weights.items()}
    out["encoder.pre_encode.out.weight"] = np.array(params["sub_out_w"], dtype=np.float32)
    out["encoder.pre_encode.out.bias"] = np.array(params["sub_out_b"], dtype=np.float32)
    out["joint.enc.weight"] = np.array(params["joint_enc_w"], dtype=np.float32)
    out["joint.enc.bias"] = np.array(params["joint_enc_b"], dtype=np.float32)

    unfold_macaron = np.float32(1.0 / LINEAR2_PRE_SCALE)
    for i in range(LAYERS):
        p = encoder_layer_prefix(i)
        lp = params["layers"][i]
        out[p + "norm_feed_forward1.weight"] = np.array(lp["ff1_nw"], dtype=np.float32)
        out[p + "norm_feed_forward1.bias"] = np.array(lp["ff1_nb"], dtype=np.float32)
        out[p + "feed_forward1.linear1.weight"] = np.array(lp["ff1_w1"], dtype=np.float32)
        out[p + "feed_forward1.linear2.weight"] = np.array(lp["ff1_w2"], dtype=np.float32) * unfold_macaron
        out[p + "norm_self_att.weight"] = np.array(lp["att_nw"], dtype=np.float32)
        out[p + "norm_self_att.bias"] = np.array(lp["att_nb"], dtype=np.float32)
        qkv = np.array(lp["qkv_w"], dtype=np.float32)
        out[p + "self_attn.linear_q.weight"] = qkv[0:D_MODEL]
        out[p + "self_attn.linear_k.weight"] = qkv[D_MODEL : 2 * D_MODEL]
        out[p + "self_attn.linear_v.weight"] = qkv[2 * D_MODEL : 3 * D_MODEL]
        out[p + "self_attn.linear_out.weight"] = np.array(lp["att_out_w"], dtype=np.float32)
        out[p + "self_attn.linear_pos.weight"] = np.array(lp["pos_w"], dtype=np.float32)
        out[p + "self_attn.pos_bias_u"] = np.array(lp["pos_u"], dtype=np.float32)
        out[p + "self_attn.pos_bias_v"] = np.array(lp["pos_v"], dtype=np.float32)
        out[p + "norm_conv.weight"] = np.array(lp["conv_nw"], dtype=np.float32)
        out[p + "norm_conv.bias"] = np.array(lp["conv_nb"], dtype=np.float32)
        pw1_key = p + "conv.pointwise_conv1.weight"
        pw2_key = p + "conv.pointwise_conv2.weight"
        pw1_shape = out[pw1_key].shape if pw1_key in out else (2 * D_MODEL, 1, D_MODEL)
        pw2_shape = out[pw2_key].shape if pw2_key in out else (D_MODEL, 1, D_MODEL)
        out[pw1_key] = np.array(lp["pw1_w"], dtype=np.float32).reshape(pw1_shape)
        out[pw2_key] = np.array(lp["pw2_w"], dtype=np.float32).reshape(pw2_shape)
        mean = out[p + "conv.batch_norm.running_mean"].astype(np.float32)
        sc = conformer_bn_scale(out[p + "conv.batch_norm.weight"], out[p + "conv.batch_norm.running_var"])
        dw_w_folded = np.array(lp["dw_w"], dtype=np.float32)
        dw_b_folded = np.array(lp["dw_b"], dtype=np.float32)
        out[p + "conv.depthwise_conv.weight"] = dw_w_folded / np.where(np.abs(sc) > 1e-12, sc, 1.0)[:, None, None]
        out[p + "conv.batch_norm.bias"] = dw_b_folded + mean * sc
        out[p + "norm_feed_forward2.weight"] = np.array(lp["ff2_nw"], dtype=np.float32)
        out[p + "norm_feed_forward2.bias"] = np.array(lp["ff2_nb"], dtype=np.float32)
        out[p + "feed_forward2.linear1.weight"] = np.array(lp["ff2_w1"], dtype=np.float32)
        out[p + "feed_forward2.linear2.weight"] = np.array(lp["ff2_w2"], dtype=np.float32) * unfold_macaron
        out[p + "norm_out.weight"] = np.array(lp["out_nw"], dtype=np.float32)
        out[p + "norm_out.bias"] = np.array(lp["out_nb"], dtype=np.float32)
    return out


def _kl_div_logits(
    teacher_logits: mx.array,
    student_logits: mx.array,
    temp: float = 1.0,
    mask: mx.array | None = None,
) -> mx.array:
    """KL(P_teacher || P_student) over last axis using log_softmax for numerical stability."""
    t_scaled = teacher_logits.astype(mx.float32) / temp
    s_scaled = student_logits.astype(mx.float32) / temp
    t_logp = t_scaled - mx.logsumexp(t_scaled, axis=-1, keepdims=True)
    s_logp = s_scaled - mx.logsumexp(s_scaled, axis=-1, keepdims=True)
    t_p = mx.exp(t_logp)
    kl_elem = mx.sum(t_p * (t_logp - s_logp), axis=-1) * (temp * temp)
    if mask is not None:
        m = mask.astype(mx.float32)
        return mx.sum(kl_elem * m) / mx.maximum(mx.sum(m), 1.0)
    return mx.mean(kl_elem)


def _kl_div_topk_logits(
    tok_topk_idx: mx.array,
    tok_topk_logits: mx.array,
    student_tok_logits: mx.array,
    temp: float = 1.0,
    mask: mx.array | None = None,
) -> mx.array:
    """KL(P_teacher_topk || P_student_full) using exact full-vocab student log_softmax partition."""
    t_scaled = tok_topk_logits.astype(mx.float32) / temp
    t_logp = t_scaled - mx.logsumexp(t_scaled, axis=-1, keepdims=True)
    t_p = mx.exp(t_logp)
    s_scaled = student_tok_logits.astype(mx.float32) / temp
    s_lse = mx.logsumexp(s_scaled, axis=-1, keepdims=True)
    s_gathered = mx.take_along_axis(s_scaled, tok_topk_idx.astype(mx.int32), axis=-1) - s_lse
    kl_elem = mx.sum(t_p * (t_logp - s_gathered), axis=-1) * (temp * temp)
    if mask is not None:
        m = mask.astype(mx.float32)
        return mx.sum(kl_elem * m) / mx.maximum(mx.sum(m), 1.0)
    return mx.mean(kl_elem)


def build_warmup_cosine_schedule(
    lr: float,
    total_steps: int,
    *,
    warmup_steps: int | None = None,
    warmup_frac: float = 0.08,
    min_lr_ratio: float = 0.1,
) -> Callable[[mx.array], mx.array]:
    """Builds a linear-warmup + cosine-decay LR schedule with explicit step bounds."""
    n_steps = max(int(total_steps), 1)
    if warmup_steps is None:
        w_steps = max(1, min(int(round(n_steps * warmup_frac)), n_steps - 1)) if n_steps > 1 else 0
    else:
        w_steps = max(0, min(int(warmup_steps), max(n_steps - 1, 0)))
    if w_steps <= 0 or n_steps <= 1:
        return optim.cosine_decay(lr, n_steps, end=lr * min_lr_ratio)
    warmup = optim.linear_schedule(lr * 0.05, lr, w_steps)
    cosine = optim.cosine_decay(lr, n_steps - w_steps, end=lr * min_lr_ratio)
    return optim.join_schedules([warmup, cosine], [w_steps])


def residual_ln_cliff_penalty(
    z_in: mx.array,
    *,
    ln_barrier_limit: float = 10000.0,
    headroom_abs_limit: float = 64.0,
    valid_mask: mx.array | None = None,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Computes residual LayerNorm sum(x^2) cliff barrier, abs headroom penalty, peak sum(x^2), and peak |x|."""
    sx2 = mx.sum(z_in * z_in, axis=-1)
    abs_frame = mx.max(mx.abs(z_in), axis=-1)
    if valid_mask is not None:
        vm = valid_mask.astype(mx.float32)
        sx2 = sx2 * vm
        abs_frame = abs_frame * vm
    mx_sx2 = mx.max(sx2)
    mx_abs = mx.max(abs_frame)
    ln_pen = mx.sum(mx.maximum(sx2 - ln_barrier_limit, 0.0) ** 2)
    abs_excess = mx.maximum(mx.abs(z_in) - headroom_abs_limit, 0.0) ** 2
    if valid_mask is not None:
        abs_excess = abs_excess * valid_mask.astype(mx.float32)[..., None]
    hr_pen = mx.sum(abs_excess)
    return ln_pen, hr_pen, mx_sx2, mx_abs


def _quant_ste_op(
    op_name: str,
    w: mx.array,
    snaps: dict[str, mx.array],
    q8_set: set[str],
    q4_set: set[str],
) -> mx.array:
    if op_name in q8_set:
        return w
    if op_name in q4_set:
        return ste_q8_per_row(w)
    if op_name in snaps:
        return snaps[op_name] + (w - mx.stop_gradient(w))
    return ste_q4_group32(w, group_size=32)


def ane_student_forward(
    p_tree: dict[str, Any],
    sub_feat: mx.array,
    pos: mx.array,
    snaps: dict[str, mx.array],
    *,
    sig_lut_mx: mx.array,
    silu_lut_mx: mx.array,
    alpha_mx: Sequence[mx.array],
    q8_set: set[str],
    q4_set: set[str],
    valid_mask: mx.array | None = None,
    attn_mask: mx.array | None = None,
    right_context_frames: int | None = None,
    ln_barrier_limit: float = 10000.0,
    headroom_abs_limit: float = 64.0,
    ln_guard: LnGuard = LnGuard.NONE,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Differentiable batched ANE-STE student encoder forward pass across residual blocks and LUTs.

    Layers that keep the peak guard under `ln_guard` normalize x / max(0.25 * peak, 1) like the exported
    graph and are exempt from the sum(x^2) barrier and headroom penalties, which exist for unguarded LayerNorms.
    """
    x = (mx.matmul(sub_feat.astype(mx.float32), p_tree["sub_out_w"].T) + p_tree["sub_out_b"]) * alpha_mx[0]
    ln_pen = mx.array(0.0, dtype=mx.float32)
    headroom_pen = mx.array(0.0, dtype=mx.float32)
    max_sx2_obs = mx.array(0.0, dtype=mx.float32)
    max_abs_obs = mx.array(0.0, dtype=mx.float32)
    n_layers = len(p_tree["layers"])
    vm3 = valid_mask.astype(mx.float32)[..., None] if valid_mask is not None else None
    # ANE/CoreML LayerNorm adds LN_EPS_FP16 (1e-5 is FP16-subnormal); after the residual gauge shrinks the
    # stream, that epsilon is no longer negligible against per-frame variance, so the student must train on it.
    guarded = False

    def layer_norm(z_in: mx.array, weight: mx.array, bias: mx.array) -> mx.array:
        return (_guarded_layer_norm if guarded else _layer_norm)(z_in, weight, bias, LN_EPS_FP16)

    def record_ln_input(z_in: mx.array) -> None:
        nonlocal ln_pen, headroom_pen, max_sx2_obs, max_abs_obs
        if guarded:
            return
        lp_i, hp_i, sx2_i, abs_i = residual_ln_cliff_penalty(
            z_in,
            ln_barrier_limit=ln_barrier_limit,
            headroom_abs_limit=headroom_abs_limit,
            valid_mask=valid_mask,
        )
        ln_pen = ln_pen + lp_i
        headroom_pen = headroom_pen + hp_i
        max_sx2_obs = mx.maximum(max_sx2_obs, sx2_i)
        max_abs_obs = mx.maximum(max_abs_obs, abs_i)

    for i in range(n_layers):
        lp = p_tree["layers"][i]
        a_i = alpha_mx[i]
        a_next = alpha_mx[i + 1] if i + 1 < n_layers else mx.array(1.0, dtype=mx.float32)
        guarded = ln_is_guarded(ln_guard, i)
        b_sz, t_len, _ = x.shape

        # 1. FF1
        record_ln_input(x)
        h1 = layer_norm(x, lp["ff1_nw"], lp["ff1_nb"])
        ff1_up = mx.matmul(h1, _quant_ste_op(f"l{i}_ff1_up", lp["ff1_w1"], snaps, q8_set, q4_set).T)
        ff1_act = ane_lut_ste(ff1_up, silu_lut_mx, _silu)
        x1 = x + mx.matmul(ff1_act, _quant_ste_op(f"l{i}_ff1_down", lp["ff1_w2"] * a_i, snaps, q8_set, q4_set).T)

        # 2. RelPos MHA
        record_ln_input(x1)
        ha = layer_norm(x1, lp["att_nw"], lp["att_nb"])
        qkv = mx.matmul(ha, _quant_ste_op(f"l{i}_qkv", lp["qkv_w"], snaps, q8_set, q4_set).T)
        q_r, k_r, v_r = mx.split(qkv, 3, axis=-1)
        q_r = q_r.reshape(b_sz, t_len, HEADS, HEAD_DIM)
        k = k_r.reshape(b_sz, t_len, HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        v = v_r.reshape(b_sz, t_len, HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        p_proj = mx.matmul(pos, lp["pos_w"].T).reshape(1, 2 * t_len - 1, HEADS, HEAD_DIM).transpose(0, 2, 1, 3)
        ac = mx.matmul((q_r + lp["pos_u"]).transpose(0, 2, 1, 3), k.swapaxes(-2, -1)) * (1.0 / math.sqrt(HEAD_DIM))
        bd = _rel_shift(mx.matmul((q_r + lp["pos_v"]).transpose(0, 2, 1, 3), p_proj.swapaxes(-2, -1)), t_len)
        eff_mask = attn_mask
        if right_context_frames is not None:
            rc_mask = build_right_context_attn_mask(t_len, right_context_frames, ac.dtype)
            eff_mask = rc_mask if eff_mask is None else (eff_mask + rc_mask)
        scores = ac + bd if eff_mask is None else (ac + bd + eff_mask)
        o = mx.matmul(mx.softmax(scores, axis=-1), v).transpose(0, 2, 1, 3).reshape(b_sz, t_len, D_MODEL)
        x2 = x1 + mx.matmul(o, _quant_ste_op(f"l{i}_att_out", lp["att_out_w"] * a_i, snaps, q8_set, q4_set).T)

        # 3. Conv module (mask padding before depthwise conv so padded frames cannot leak across kernel=9)
        record_ln_input(x2)
        hc = layer_norm(x2, lp["conv_nw"], lp["conv_nb"])
        pa, pb = mx.split(mx.matmul(hc, _quant_ste_op(f"l{i}_pw1", lp["pw1_w"], snaps, q8_set, q4_set).T), 2, axis=-1)
        g = pa * ane_lut_ste(pb, sig_lut_mx, mx.sigmoid)
        if vm3 is not None:
            g = g * vm3
        z = _dw_conv1d(g, lp["dw_w"], lp["dw_b"], right_context_frames=right_context_frames)
        z_act = ane_lut_ste(z, silu_lut_mx, _silu)
        x3 = x2 + mx.matmul(z_act, _quant_ste_op(f"l{i}_pw2", lp["pw2_w"] * a_i, snaps, q8_set, q4_set).T)

        # 4. FF2
        record_ln_input(x3)
        h2 = layer_norm(x3, lp["ff2_nw"], lp["ff2_nb"])
        ff2_up = mx.matmul(h2, _quant_ste_op(f"l{i}_ff2_up", lp["ff2_w1"], snaps, q8_set, q4_set).T)
        ff2_act = ane_lut_ste(ff2_up, silu_lut_mx, _silu)
        x4 = x3 + mx.matmul(ff2_act, _quant_ste_op(f"l{i}_ff2_down", lp["ff2_w2"] * a_i, snaps, q8_set, q4_set).T)

        # 5. Out norm (scaled by alpha_{i+1} for layer i+1, or unscaled at final layer)
        record_ln_input(x4)
        x = layer_norm(x4, lp["out_nw"] * a_next, lp["out_nb"] * a_next)

    enc = mx.matmul(x, _quant_ste_op("enc", p_tree["joint_enc_w"], snaps, q8_set, q4_set).T) + p_tree["joint_enc_b"]
    return enc, x, ln_pen, headroom_pen, max_sx2_obs, max_abs_obs


def _bucket_size(n: int, step: int = 16) -> int:
    return max(step, ((n + step - 1) // step) * step)


def _collate_target_batch(
    items: Sequence[dict[str, Any]],
    *,
    bucket_step: int = 16,
    frontier_loss_boost: float = 2.0,
) -> dict[str, Any]:
    """Pads a mini-batch of compact teacher targets to discrete (T_bucket, S_bucket) shapes."""
    b_sz = len(items)
    max_t = max(int(it["t_len"]) for it in items)
    max_s = max(int(it["step_t"].shape[0]) for it in items)
    t_b = _bucket_size(max_t, bucket_step)
    s_b = _bucket_size(max_s, bucket_step)

    sub_dim = int(items[0]["sub_feat"].shape[-1])
    h_dim = int(items[0]["teacher_h23"].shape[-1])
    p_dim = int(items[0]["pred_vecs"].shape[-1])

    sub_pad = np.zeros((b_sz, t_b, sub_dim), dtype=np.float16)
    h23_pad = np.zeros((b_sz, t_b, h_dim), dtype=np.float16)
    valid_mask = np.zeros((b_sz, t_b), dtype=np.float32)
    h23_mask = np.zeros((b_sz, t_b), dtype=np.float32)
    attn_mask = np.full((b_sz, 1, 1, t_b), -1e4, dtype=np.float32)
    step_t_pad = np.zeros((b_sz, s_b), dtype=np.int32)
    step_mask = np.zeros((b_sz, s_b), dtype=np.float32)
    pred_pad = np.zeros((b_sz, s_b, p_dim), dtype=np.float16)

    has_full = "teacher_logits" in items[0]
    if has_full:
        out_dim = int(items[0]["teacher_logits"].shape[-1])
        logits_pad = np.zeros((b_sz, s_b, out_dim), dtype=np.float16)
    else:
        k_dim = int(items[0]["tok_topk_idx"].shape[-1])
        topk_idx_pad = np.zeros((b_sz, s_b, k_dim), dtype=np.uint16)
        topk_val_pad = np.zeros((b_sz, s_b, k_dim), dtype=np.float16)
        dur_pad = np.zeros((b_sz, s_b, len(DURATIONS)), dtype=np.float16)

    for b, it in enumerate(items):
        tl = int(it["t_len"])
        sup_t = max(1, min(tl, int(it.get("supervise_t", tl))))
        is_front = bool(it.get("is_live_frontier", False))
        sl = int(it["step_t"].shape[0])
        sub_arr = np.asarray(it["sub_feat"], dtype=np.float16)
        if sub_arr.ndim == 3:
            sub_arr = sub_arr[0]
        sub_pad[b, :tl] = sub_arr
        h23_pad[b, :tl] = np.asarray(it["teacher_h23"], dtype=np.float16)
        valid_mask[b, :tl] = 1.0
        h23_mask[b, :sup_t] = 1.0
        attn_mask[b, 0, 0, :tl] = 0.0
        st_arr = np.asarray(it["step_t"], dtype=np.int32)
        step_t_pad[b, :sl] = st_arr
        step_mask[b, :sl] = 1.0
        if is_front and frontier_loss_boost > 0.0:
            # Rightmost 3 active frames (240 ms LiveStream::right_horizon) carry extra causal lookahead weight.
            f_lo = max(0, sup_t - 3)
            h23_mask[b, f_lo:sup_t] = 1.0 + float(frontier_loss_boost)
            step_mask[b, :sl] = np.where(st_arr >= f_lo, 1.0 + float(frontier_loss_boost), 1.0)
        pred_pad[b, :sl] = np.asarray(it["pred_vecs"], dtype=np.float16)
        if has_full:
            logits_pad[b, :sl] = np.asarray(it["teacher_logits"], dtype=np.float16)
        else:
            topk_idx_pad[b, :sl] = np.asarray(it["tok_topk_idx"], dtype=np.uint16)
            topk_val_pad[b, :sl] = np.asarray(it["tok_topk_logits"], dtype=np.float16)
            dur_pad[b, :sl] = np.asarray(it["dur_logits"], dtype=np.float16)

    batch: dict[str, Any] = {
        "t_bucket": t_b,
        "s_bucket": s_b,
        "sub_feat": mx.array(sub_pad),
        "pos": relative_positions_mlx(t_b, mx.float32),
        "valid_mask": mx.array(valid_mask),
        "h23_mask": mx.array(h23_mask),
        "attn_mask": mx.array(attn_mask),
        "teacher_h23": mx.array(h23_pad),
        "step_t": mx.array(step_t_pad),
        "step_mask": mx.array(step_mask),
        "pred_vecs": mx.array(pred_pad),
        "has_full": has_full,
    }
    if has_full:
        batch["teacher_logits"] = mx.array(logits_pad)
    else:
        batch["tok_topk_idx"] = mx.array(topk_idx_pad)
        batch["tok_topk_logits"] = mx.array(topk_val_pad)
        batch["dur_logits"] = mx.array(dur_pad)
    if all("target_tokens" in it and "lattice_pred_vecs" in it for it in items):
        batch["lattice_items"] = [
            (
                max(1, min(int(it["t_len"]), int(it.get("supervise_t", it["t_len"])))),
                np.asarray(it["target_tokens"], dtype=np.int32),
                mx.array(np.asarray(it["lattice_pred_vecs"], dtype=np.float32)),
            )
            for it in items
        ]
    return batch


class Curriculum(StrEnum):
    """How an epoch draws its clips from the acoustic strata (clean and quiet speech)."""

    COSINE = "cosine"  # temperature-balanced start, cosine transition to uniform over the strata
    NONE = "none"  # every training item exactly once per epoch


class TrainScope(StrEnum):
    """Trainable parameter scope to prevent 600M-parameter overfitting on compact corpora."""

    FULL = "full"  # all 24 FastConformer blocks + pre_encode + joint.enc (for >= 500h corpora)
    HEAD_AND_TOP4 = "head_and_top4"  # layers 20..23 + joint.enc
    ATTENTION_CONV_HEAD = "attention_conv_head"  # self_attn + conv + norms across all layers + joint.enc (FFNs frozen)


def mask_grads_for_train_scope(grads: dict[str, Any], scope: TrainScope) -> dict[str, Any]:
    """Zeros gradients on frozen submodules according to `scope`."""
    if scope is TrainScope.FULL:
        return grads
    out = dict(grads)
    if scope is TrainScope.HEAD_AND_TOP4:
        out["sub_out_w"] = mx.zeros_like(grads["sub_out_w"])
        out["sub_out_b"] = mx.zeros_like(grads["sub_out_b"])
        new_layers = []
        for idx, lg in enumerate(grads["layers"]):
            if idx < LAYERS - 4:
                new_layers.append({k: mx.zeros_like(v) for k, v in lg.items()})
            else:
                new_layers.append(lg)
        out["layers"] = new_layers
        return out
    if scope is TrainScope.ATTENTION_CONV_HEAD:
        out["sub_out_w"] = mx.zeros_like(grads["sub_out_w"])
        out["sub_out_b"] = mx.zeros_like(grads["sub_out_b"])
        ffn_keys = {"ff1_w1", "ff1_w2", "ff2_w1", "ff2_w2"}
        out["layers"] = [
            {k: (mx.zeros_like(v) if k in ffn_keys else v) for k, v in lg.items()}
            for lg in grads["layers"]
        ]
        return out
    raise ValueError(f"Unsupported TrainScope: {scope}")


def restore_frozen_params_for_train_scope(
    params: dict[str, Any],
    prev_params: dict[str, Any],
    scope: TrainScope,
) -> None:
    """Restores frozen parameter leaves in-place so decoupled weight decay cannot drift frozen weights."""
    if scope is TrainScope.FULL:
        return
    if scope is TrainScope.HEAD_AND_TOP4:
        params["sub_out_w"] = prev_params["sub_out_w"]
        params["sub_out_b"] = prev_params["sub_out_b"]
        for idx in range(min(LAYERS - 4, len(params["layers"]))):
            params["layers"][idx] = prev_params["layers"][idx]
        return
    if scope is TrainScope.ATTENTION_CONV_HEAD:
        params["sub_out_w"] = prev_params["sub_out_w"]
        params["sub_out_b"] = prev_params["sub_out_b"]
        ffn_keys = ("ff1_w1", "ff1_w2", "ff2_w1", "ff2_w2")
        for cur_layer, prev_layer in zip(params["layers"], prev_params["layers"], strict=True):
            for k in ffn_keys:
                if k in cur_layer:
                    cur_layer[k] = prev_layer[k]
        return
    raise ValueError(f"Unsupported TrainScope: {scope}")


def step_scoped_optimizer(
    optimizer: Any,
    params: dict[str, Any],
    grads_in: dict[str, Any],
    *,
    scope: TrainScope,
    max_grad_norm: float,
) -> mx.array:
    """Masks gradients by `scope`, clips global norm, steps `optimizer`, and preserves frozen weights."""
    scoped = mask_grads_for_train_scope(grads_in, scope)
    clipped, g_norm = optim.clip_grad_norm(scoped, max_norm=max_grad_norm)
    prev_params = tree_map(lambda x: x, params) if scope is not TrainScope.FULL else None
    optimizer.update(params, clipped)
    if prev_params is not None:
        restore_frozen_params_for_train_scope(params, prev_params, scope)
    return g_norm


# arXiv:2509.14128v2 section 4.3: the within-group corpus temperature and the language temperature of the
# fine-tuning stage whose weights then move to uniform along a cosine.
CURRICULUM_ALPHA = 0.2
CURRICULUM_BETA = 0.5
STRATUM_CLEAN = 0
STRATUM_QUIET = 1


def hierarchical_temperature_weights(
    corpus_sizes_by_group: Mapping[str, Mapping[str, float]],
    *,
    alpha: float = CURRICULUM_ALPHA,
    beta: float = CURRICULUM_BETA,
) -> dict[tuple[str, str], float]:
    """Two-tier temperature sampling of arXiv:2509.14128v2 section 3.3.1: p[(group, corpus)], summing to 1.

    Within a group l (a language, or a language pair) of total size N_l, corpus c of size n(c) gets
    w_c = (n(c) / N_l)^alpha and p_c = w_c / sum_c' w_c'. Across groups, w_l = (N_l / N_total)^beta and
    p_l = w_l / sum_l' w_l'. An entry is sampled with p_{c,l} = p_l * p_c. An exponent of 1 samples in proportion
    to size, 0 uniformly; values between upsample the small corpora (alpha) and the small languages (beta)
    without letting them dominate. The paper pre-trains with alpha = beta = 0.5 and fine-tunes from
    alpha = 0.2, beta = 0.5 (the defaults). Sizes are hours, clips or any other positive measure.
    """
    for name, value in (("alpha", alpha), ("beta", beta)):
        if not (math.isfinite(value) and 0.0 <= value <= 1.0):
            raise ValueError(f"{name} must be in [0, 1], got {value}")
    if not corpus_sizes_by_group:
        raise ValueError("hierarchical_temperature_weights needs at least one group")
    group_totals: dict[str, float] = {}
    for group, corpora in corpus_sizes_by_group.items():
        if not corpora:
            raise ValueError(f"group {group!r} has no corpus")
        for corpus, size in corpora.items():
            if not (math.isfinite(size) and size > 0.0):
                raise ValueError(f"size of {group!r}/{corpus!r} must be finite and > 0, got {size}")
        group_totals[group] = float(sum(corpora.values()))
    total = sum(group_totals.values())
    group_w = {group: (n_l / total) ** beta for group, n_l in group_totals.items()}
    group_norm = sum(group_w.values())
    weights: dict[tuple[str, str], float] = {}
    for group, corpora in corpus_sizes_by_group.items():
        corpus_w = {corpus: (size / group_totals[group]) ** alpha for corpus, size in corpora.items()}
        corpus_norm = sum(corpus_w.values())
        for corpus, w_c in corpus_w.items():
            weights[group, corpus] = (group_w[group] / group_norm) * (w_c / corpus_norm)
    norm = sum(weights.values())  # 1 up to rounding: sum_l p_l * sum_c p_c
    return {key: value / norm for key, value in weights.items()}


def _probabilities(weights: Sequence[float] | np.ndarray, what: str) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim != 1 or w.size == 0:
        raise ValueError(f"{what} must be a non-empty vector, got shape {w.shape}")
    if not (np.all(np.isfinite(w)) and np.all(w >= 0.0) and float(w.sum()) > 0.0):
        raise ValueError(f"{what} must be finite, non-negative and not all zero")
    return w / w.sum()


def cosine_curriculum_weights(
    start_weights: Sequence[float] | np.ndarray,
    step: int,
    total_steps: int,
    *,
    target_weights: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Sampling weights at `step` of the data-balancing schedule of arXiv:2509.14128v2 section 4.3 (Figure 7).

    target + (start - target) * 0.5 * (1 + cos(pi * s / total_steps)) with s = step clamped to
    [0, total_steps]: the start weights at step 0, the target (uniform 1 / K when omitted) from `total_steps` on,
    with zero slope at both ends, so the data distribution does not jump when fine-tuning begins. Both vectors
    are normalized to sum to 1, and every point of the path is their convex combination, hence a distribution.
    A schedule of zero steps is already complete.
    """
    if total_steps < 0:
        raise ValueError(f"total_steps must be >= 0, got {total_steps}")
    start = _probabilities(start_weights, "start_weights")
    if target_weights is None:
        target = np.full(start.size, 1.0 / start.size)
    else:
        target = _probabilities(target_weights, "target_weights")
        if target.size != start.size:
            raise ValueError(f"{start.size} start weights but {target.size} target weights")
    if total_steps == 0:
        return target
    factor = 0.5 * (1.0 + math.cos(math.pi * min(max(step, 0), total_steps) / max(total_steps, 1)))
    return target + (start - target) * factor


def stratified_epoch_indices(
    stratum_ids: Sequence[int] | np.ndarray, weights: Sequence[float] | np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """One epoch's items, len(stratum_ids) of them, with stratum k holding the share `weights[k]`.

    The quotas are the largest-remainder apportionment of the epoch size, so they are exact up to one item and
    carry no sampling noise. Within a stratum the items come from random permutations of its members, repeated
    when the quota exceeds the stratum: an upsampled stratum shows every member before any member twice.
    """
    ids = np.asarray(stratum_ids, dtype=np.int64)
    probs = _probabilities(weights, "weights")
    if ids.ndim != 1 or ids.size == 0:
        raise ValueError("stratum_ids must be a non-empty vector")
    if ids.min() < 0 or ids.max() >= probs.size:
        raise ValueError(f"stratum ids must lie in [0, {probs.size}), got [{ids.min()}, {ids.max()}]")
    exact = probs * ids.size
    quotas = np.floor(exact).astype(np.int64)
    remainder = ids.size - int(quotas.sum())
    quotas[np.argsort(-(exact - quotas), kind="stable")[:remainder]] += 1
    picked: list[np.ndarray] = []
    for k, quota in enumerate(quotas):
        members = np.flatnonzero(ids == k)
        if quota and members.size == 0:
            raise ValueError(f"stratum {k} has weight {probs[k]:.4f} but no items")
        rounds = [rng.permutation(members) for _ in range(-(-int(quota) // max(members.size, 1)))]
        picked.append(np.concatenate(rounds)[:quota] if rounds else members[:0])
    return np.concatenate(picked)


def _make_epoch_batches(
    targets: Sequence[dict[str, Any]],
    batch_size: int,
    rng: np.random.Generator,
    *,
    bucket_step: int = 16,
    order: np.ndarray | None = None,
    frontier_loss_boost: float = 2.0,
) -> list[dict[str, Any]]:
    """Groups clips by similar length (with mild jitter) into padded mini-batches and shuffles batch order.

    `order` lists the target indices of this epoch (`stratified_epoch_indices`); every target once when omitted.
    """
    if order is not None:
        targets = [targets[int(i)] for i in order]
    n = len(targets)
    if batch_size <= 1:
        order = rng.permutation(n)
        return [
            _collate_target_batch([targets[int(i)]], bucket_step=1, frontier_loss_boost=frontier_loss_boost)
            for i in order
        ]
    lengths = np.array([int(it["t_len"]) for it in targets], dtype=np.float64)
    jitter = rng.uniform(-4.0, 4.0, size=n)
    sorted_idx = np.argsort(lengths + jitter)
    chunks = [sorted_idx[k : k + batch_size] for k in range(0, n, batch_size)]
    batch_perm = rng.permutation(len(chunks))
    return [
        _collate_target_batch(
            [targets[int(i)] for i in chunks[int(b)]],
            bucket_step=bucket_step,
            frontier_loss_boost=frontier_loss_boost,
        )
        for b in batch_perm
    ]


def distill_loss_from_targets(
    p_tree: dict[str, Any],
    batch: dict[str, Any],
    snaps: dict[str, mx.array],
    *,
    joint_out_w: mx.array,
    joint_out_b: mx.array,
    sig_lut_mx: mx.array,
    silu_lut_mx: mx.array,
    alpha_mx: Sequence[mx.array],
    q8_set: set[str],
    q4_set: set[str],
    ln_barrier_limit: float = 10000.0,
    ln_barrier_weight: float = 1e-4,
    headroom_abs_limit: float = 64.0,
    headroom_weight: float = 1e-3,
    kl_temp: float = 1.5,
    ln_guard: LnGuard = LnGuard.NONE,
    right_context_frames: int | None = None,
    tdt_lattice_weight: float = 0.0,
    joint_norm_anchor_weight: float = 0.0,
    target_joint_enc_norm: float | None = None,
) -> tuple[mx.array, tuple[mx.array, mx.array, mx.array]]:
    """Computes masked multi-clip distillation loss + LayerNorm barrier + headroom telemetry."""
    if tdt_lattice_weight > 0.0 and "lattice_items" not in batch:
        raise ValueError(
            "tdt_lattice_weight > 0 requires 'lattice_items' in batch "
            "(ensure teacher targets include target_tokens and lattice_pred_vecs)"
        )
    vm = batch["valid_mask"]
    hm = batch.get("h23_mask", vm)
    sm = batch["step_mask"]
    enc_s, h23_s, ln_pen, hr_pen, max_sx2, max_abs = ane_student_forward(
        p_tree,
        batch["sub_feat"],
        batch["pos"],
        snaps,
        sig_lut_mx=sig_lut_mx,
        silu_lut_mx=silu_lut_mx,
        alpha_mx=alpha_mx,
        q8_set=q8_set,
        q4_set=q4_set,
        valid_mask=vm,
        attn_mask=batch["attn_mask"],
        right_context_frames=right_context_frames,
        ln_barrier_limit=ln_barrier_limit,
        headroom_abs_limit=headroom_abs_limit,
        ln_guard=ln_guard,
    )
    h23_t = batch["teacher_h23"].astype(mx.float32)
    hm_sum = mx.maximum(mx.sum(hm), 1.0)
    mse = mx.sum(mx.mean((h23_s - h23_t) ** 2, axis=-1) * hm) / hm_sum
    dot = mx.sum(h23_s * h23_t, axis=-1)
    nrm = mx.sqrt(mx.sum(h23_s * h23_s, axis=-1) * mx.sum(h23_t * h23_t, axis=-1) + 1e-12)
    cos_loss = mx.sum((1.0 - dot / nrm) * hm) / hm_sum

    s_frames = mx.take_along_axis(enc_s, batch["step_t"][..., None], axis=1)
    j_hidden = mx.maximum(s_frames + batch["pred_vecs"].astype(mx.float32), 0.0)
    s_logits = mx.matmul(j_hidden, joint_out_w.T) + joint_out_b

    if batch["has_full"]:
        t_logits = batch["teacher_logits"].astype(mx.float32)
        tok_kl = _kl_div_logits(t_logits[..., : VOCAB + 1], s_logits[..., : VOCAB + 1], temp=kl_temp, mask=sm)
        dur_kl = _kl_div_logits(t_logits[..., VOCAB + 1 :], s_logits[..., VOCAB + 1 :], temp=kl_temp, mask=sm)
    else:
        tok_kl = _kl_div_topk_logits(
            batch["tok_topk_idx"],
            batch["tok_topk_logits"],
            s_logits[..., : VOCAB + 1],
            temp=kl_temp,
            mask=sm,
        )
        dur_kl = _kl_div_logits(batch["dur_logits"], s_logits[..., VOCAB + 1 :], temp=kl_temp, mask=sm)

    b_scale = float(max(int(batch["sub_feat"].shape[0]), 1))
    total = (
        1.0 * tok_kl
        + 0.5 * dur_kl
        + 2.0 * mse
        + 1.0 * cos_loss
        + ln_barrier_weight * (ln_pen / b_scale)
        + headroom_weight * (hr_pen / b_scale)
    )
    if tdt_lattice_weight > 0.0:
        lat_losses = [
            tdt_joint_utterance_loss(
                enc_s[b_i, :sup_t],
                lat_pv,
                joint_out_w,
                joint_out_b,
                y_toks,
            )
            for b_i, (sup_t, y_toks, lat_pv) in enumerate(batch["lattice_items"])
        ]
        if lat_losses:
            total = total + float(tdt_lattice_weight) * (sum(lat_losses) / float(len(lat_losses)))
    if joint_norm_anchor_weight > 0.0 and target_joint_enc_norm is not None and target_joint_enc_norm > 0.0:
        enc_fro = mx.sqrt(mx.sum(p_tree["joint_enc_w"] * p_tree["joint_enc_w"]) + 1e-12)
        total = total + float(joint_norm_anchor_weight) * ((enc_fro / float(target_joint_enc_norm) - 1.0) ** 2)
    return total, (tok_kl, max_sx2, max_abs)


def newton_schulz_orthogonalize(grad: mx.array, steps: int = 5) -> mx.array:
    """Quintic Newton-Schulz orthogonalization of a 2D gradient (Jordan et al., Muon).

    Returns approximately U @ V.T of grad's SVD in float32: with these coefficients the singular
    values land in roughly [0.7, 1.2] after the default 5 steps rather than exactly at 1. A zero
    gradient returns zeros.
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    rows, cols = grad.shape
    transposed = rows > cols
    x = grad.T if transposed else grad
    x = x.astype(mx.float32)
    norm = mx.sqrt(mx.sum(x * x)) + 1e-7
    x = x / norm
    for _ in range(steps):
        gram = x @ x.T
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x
    if transposed:
        x = x.T
    return x


class MuonHybridOptimizer:
    """Muon orthogonalized momentum for 2D weight matrices (>=16x16) paired with AdamW for 1D/small tensors.

    Only exactly-2D leaves with both sides >= 16 take the Muon step (Nesterov momentum `beta`,
    Newton-Schulz orthogonalization, step lr * 0.2 * sqrt(max(rows, cols)), decoupled weight decay);
    every other leaf, including 3D pointwise-conv kernels, takes AdamW at the unscaled schedule.

    Mirrors the two mlx.optimizers.Optimizer members the distillation loop uses: `state` (pass it to
    mx.compile inputs/outputs) and `update(params, grads)`, which rewrites the `params` dict in
    place. `params` must be a tree of dicts and lists with mx.array leaves.
    """

    def __init__(
        self,
        learning_rate: Callable[[mx.array], mx.array],
        *,
        weight_decay: float = 1e-5,
        beta: float = 0.95,
        ns_steps: int = 5,
    ) -> None:
        self._schedule = learning_rate
        self._weight_decay = float(weight_decay)
        self._beta = float(beta)
        self._ns_steps = int(ns_steps)
        self._adamw = optim.AdamW(learning_rate=learning_rate, weight_decay=weight_decay)
        self.state: dict[str, Any] = {"step": mx.array(0), "adamw": self._adamw.state, "muon_m": {}}

    @staticmethod
    def _is_muon_matrix(arr: mx.array) -> bool:
        return arr.ndim == 2 and min(arr.shape) >= 16

    def init(self, params: dict[str, Any]) -> None:
        adam_params = tree_map(lambda p: mx.zeros((1,), dtype=p.dtype) if self._is_muon_matrix(p) else p, params)
        self._adamw.init(adam_params)
        self.state["adamw"] = self._adamw.state
        self.state["muon_m"] = tree_map(lambda p: mx.zeros_like(p) if self._is_muon_matrix(p) else None, params)
        self.state["step"] = mx.array(0)

    def update(self, params: dict[str, Any], grads: dict[str, Any]) -> None:
        if not self.state["muon_m"]:
            self.init(params)
        step = self.state["step"]
        lr_val = self._schedule(step)
        self.state["step"] = step + 1

        adam_p = tree_map(lambda p: mx.zeros((1,), dtype=p.dtype) if self._is_muon_matrix(p) else p, params)
        adam_g = tree_map(lambda p, g: mx.zeros((1,), dtype=p.dtype) if self._is_muon_matrix(p) else g, params, grads)
        self._adamw.state = self.state["adamw"]
        self._adamw.update(adam_p, adam_g)
        self.state["adamw"] = self._adamw.state

        def _update_leaf(p: mx.array, g: mx.array, m_buf: mx.array | None, ap: mx.array) -> tuple[mx.array, Any]:
            if not self._is_muon_matrix(p):
                return ap, None
            m_prev = m_buf if m_buf is not None else mx.zeros_like(p)
            m_next = self._beta * m_prev + g
            g_nesterov = g + self._beta * m_next
            orth = newton_schulz_orthogonalize(g_nesterov, steps=self._ns_steps)
            rows, cols = p.shape
            rms_scale = 0.2 * math.sqrt(max(rows, cols))
            step_lr = lr_val * rms_scale
            p_next = p * (1.0 - step_lr * self._weight_decay) - step_lr * orth
            return p_next, m_next

        def _walk_update(p_node: Any, g_node: Any, m_node: Any, a_node: Any) -> tuple[Any, Any]:
            if isinstance(p_node, dict):
                pn_out, mn_out = {}, {}
                for k in p_node:
                    pn_out[k], mn_out[k] = _walk_update(p_node[k], g_node[k], m_node[k], a_node[k])
                return pn_out, mn_out
            if isinstance(p_node, list):
                pairs = [
                    _walk_update(p_i, g_i, m_i, a_i)
                    for p_i, g_i, m_i, a_i in zip(p_node, g_node, m_node, a_node, strict=True)
                ]
                return [x for x, _ in pairs], [y for _, y in pairs]
            return _update_leaf(p_node, g_node, m_node, a_node)

        new_params, new_muon_m = _walk_update(params, grads, self.state["muon_m"], adam_p)
        self.state["muon_m"] = new_muon_m
        params.clear()
        params.update(new_params)


# Quiet (-52 dBFS) augmentation: every QUIET_TRAIN_STRIDE-th corpus clip is trained on a second time at that
# level, and the first QUIET_PROBE_CLIPS clips are measured at it when the residual scales are derived.
QUIET_TRAIN_STRIDE = 4
QUIET_PROBE_CLIPS = 4
# sum(x^2) the residual gauge of the student aims for at every unguarded LayerNorm input: 16x under the
# accumulator limit, so the LayerNorm barrier of the loss (10,000) starts inactive.
DISTILL_TARGET_SUM_X2 = 2000.0


def _recanonicalize_trained(
    trained_unscaled: dict[str, np.ndarray],
    as_trained: dict[str, np.ndarray],
    stale_alphas: Sequence[float],
    probe_clips: Sequence[np.ndarray],
    *,
    min_alpha_l0: float | None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Post-distillation normalization: algebraic gauges on the trained weights, then freshly measured alphas.

    Returns the final weights and the `post_distill` report. The residual statistics are measured on the
    unscaled weights with the reference LayerNorm, as trained (what the stale alphas scale) and after the
    centering (what the fresh alphas scale); the scale gauge multiplies each layer's sum(x^2) by alpha^2
    exactly, so the sums either set of alphas leaves are those measurements times alpha^2. The Pre-LN column gauge is
    left out: it rescales input columns of matrices the student was just trained to quantize row by row.
    """
    stale_sums, _ = measure_residual_ln_stats(trained_unscaled, probe_clips)
    final_weights, steps = recanonicalize_and_regauge(
        trained_unscaled,
        lambda w: measure_residual_ln_stats(w, probe_clips),
        target_sum_x2=DISTILL_TARGET_SUM_X2,
        min_alpha_l0=min_alpha_l0,
        balance_pre_ln=False,
    )
    gauge = residual_gauge_report(steps).metrics
    fresh_alphas = [float(a) for a in gauge["alphas"]]
    per_layer = [
        {
            "layer": int(rec["layer"]),
            "alpha_stale": float(a_old),
            "alpha_fresh": float(rec["alpha"]),
            "sum_x2_stale_alpha": float(s_old) * float(a_old) ** 2,
            "sum_x2_fresh_alpha": float(rec["sum_x2_after"]),
        }
        for rec, a_old, s_old in zip(gauge["per_layer"], stale_alphas, stale_sums, strict=True)
    ]
    # Layer 0 keeps its peak guard when its scale is clamped, so the bound that matters is over the others.
    unguarded = per_layer[1:] if min_alpha_l0 is not None else per_layer
    report = {
        "probe_clips": len(probe_clips),
        "target_sum_x2": DISTILL_TARGET_SUM_X2,
        "alphas_stale": [round(float(a), 6) for a in stale_alphas],
        "alphas_fresh": [round(a, 6) for a in fresh_alphas],
        "max_abs_log_alpha_ratio": max(
            abs(math.log(r["alpha_fresh"] / r["alpha_stale"])) for r in per_layer
        ),
        "max_unguarded_sum_x2_stale_alpha": max(r["sum_x2_stale_alpha"] for r in unguarded),
        "max_unguarded_sum_x2_fresh_alpha": max(r["sum_x2_fresh_alpha"] for r in unguarded),
        "layers_needing_ln_guard": gauge["layers_needing_ln_guard"],
        "per_layer": per_layer,
        "gauge_steps": [
            {"name": s.name, "rel_l2_weight_delta": s.rel_l2_weight_delta, "changed_tensors": len(s.changed_tensors)}
            for s in steps
        ],
        "stats_as_trained": checkpoint_health_stats(as_trained),
        "stats_final": checkpoint_health_stats(final_weights),
    }
    return final_weights, report


def distill_parakeet_ane_q4(
    src_model_dir: Path,
    out_model_dir: Path,
    *,
    corpus_dir: Path,
    num_clips: int | None = None,
    epochs: int = 4,
    batch_size: int = 4,
    lr: float = 2e-5,
    warmup_frac: float = 0.08,
    warmup_steps: int | None = None,
    max_grad_norm: float = 1.0,
    ln_barrier_limit: float = 10000.0,
    ln_barrier_weight: float = 1e-4,
    headroom_abs_limit: float = 64.0,
    headroom_weight: float = 1e-3,
    lut_dir: Path | None = None,
    teacher_cache_dir: Path | None = None,
    teacher_top_k: int | None = None,
    q8_outliers: set[str] | None = None,
    q4_outliers: set[str] | None = None,
    seed: int = 20261205,
    precision: str = "q4",
    quiet_train_stride: int | None = None,
    multi_condition_stride: int | None = 2,
    live_frontier_stride: int | None = 0,
    frontier_loss_boost: float = 2.0,
    joint_norm_anchor_weight: float = 0.0,
    tdt_lattice_weight: float = 0.0,
    right_context_frames: int | None = None,
    causal_step_prob: float = 0.5,
    train_scope: str = "full",
    min_alpha_l0: float | None = None,
    ln_guard: LnGuard | None = None,
    optimizer_name: str = "adamw",
    post_canonicalize: bool = True,
    allow_tts_synthesis: bool = False,
    allow_analytical_lut_fallback: bool = False,
    curriculum: str = "cosine",
    _internal_pipeline_stage: bool = False,
) -> dict[str, Any]:
    """Runs end-to-end MLX ANE-STE self-distillation and saves the conditioned checkpoint.

    `curriculum` sets how an epoch draws from the two acoustic strata, clean speech and its -52 dBFS quiet
    copies. "cosine" follows arXiv:2509.14128v2 section 4.3: the first epoch samples the strata with the
    temperature-balanced weights of `hierarchical_temperature_weights` (alpha = 0.2), and the weights move to
    uniform along `cosine_curriculum_weights`, reaching it in the last epoch; an epoch keeps its size, the
    upsampled stratum repeating clips. "none" uses every item exactly once per epoch.

    Order of operations, each on the output of the one before:

      1. lossless canonical form of the source (`apply_fix_pipeline(canonicalize_pre_distill=True)`): every
         algebraic gauge, no weight clipping before training;
      2. corpus, plus -52 dBFS copies of every fourth clip, so the student is also matched to the teacher on
         soft-spoken input, and quiet copies among the norm probes, so the LayerNorm-epsilon floor of the
         residual gauge sees the variances quiet speech produces;
      3. residual-stream scales alpha measured on the canonical weights; training runs with them folded in;
      4. STE training;
      5. with `post_canonicalize` (default): the algebraic gauges again on the trained unscaled weights, then
         alpha measured afresh on the 0 dBFS stress clips and the norm probes. Gradient updates move the
         residual stream, so the pre-training alpha no longer puts sum(x^2) where it was asked to; the report's
         `post_distill` holds both sets of scales, the sums they leave and the checkpoint statistics before and
         after. `post_canonicalize=False` saves the weights exactly as trained (pre-training alpha applied),
         for a caller that measures them first and re-canonicalizes itself.

    `precision` selects the student's weight quantizer: "q4" (group-32 LUT, protected layers INT8) or "q8"
    (per-row INT8 everywhere except the FP16-kept outliers). `min_alpha_l0` clamps the residual gauge of
    layer 0 from below; layer 0 then trains and must be exported with its LayerNorm peak guard
    (`parakeet_coreml.py --guard-l0-only`), all other layers unguarded. None gauges all 24 layers for
    `--unguarded-ln`. `optimizer_name` selects "adamw" (default) or "muon" (2D Newton-Schulz + 1D AdamW).
    """
    if precision not in ("q4", "q8"):
        raise ValueError(f"precision must be 'q4' or 'q8', got {precision!r}")
    if optimizer_name not in ("adamw", "muon"):
        raise ValueError(f"optimizer_name must be 'adamw' or 'muon', got {optimizer_name!r}")
    eff_quiet_stride = (
        int(quiet_train_stride)
        if quiet_train_stride is not None
        else (2 if precision == "q4" else QUIET_TRAIN_STRIDE)
    )
    if eff_quiet_stride < 1:
        raise ValueError(f"quiet_train_stride must be >= 1, got {eff_quiet_stride}")
    sampling = Curriculum(curriculum)
    if multi_condition_stride is not None and multi_condition_stride < 0:
        raise ValueError(f"multi_condition_stride must be >= 0 or None, got {multi_condition_stride}")
    if live_frontier_stride is not None and live_frontier_stride < 0:
        raise ValueError(f"live_frontier_stride must be >= 0 or None, got {live_frontier_stride}")
    if not (math.isfinite(frontier_loss_boost) and frontier_loss_boost >= 0.0):
        raise ValueError(f"frontier_loss_boost must be finite and >= 0, got {frontier_loss_boost}")
    if not (math.isfinite(joint_norm_anchor_weight) and joint_norm_anchor_weight >= 0.0):
        raise ValueError(f"joint_norm_anchor_weight must be finite and >= 0, got {joint_norm_anchor_weight}")
    if not (math.isfinite(tdt_lattice_weight) and tdt_lattice_weight >= 0.0):
        raise ValueError(f"tdt_lattice_weight must be finite and >= 0, got {tdt_lattice_weight}")
    if right_context_frames is not None and right_context_frames < 0:
        raise ValueError(f"right_context_frames must be >= 0 or None, got {right_context_frames}")
    if not (math.isfinite(causal_step_prob) and 0.0 <= causal_step_prob <= 1.0):
        raise ValueError(f"causal_step_prob must lie in [0, 1], got {causal_step_prob}")
    scope_enum = TrainScope(train_scope)
    # Default to LnGuard.ALL from step 0 so training matches deployed CoreML ANE LayerNorm peak guards.
    resolved_guard = LnGuard(ln_guard) if ln_guard is not None else (
        LnGuard.ALL if min_alpha_l0 is None else LnGuard.L0_ONLY
    )
    ln_guard = resolved_guard
    t0 = time.perf_counter()
    src_path = Path(src_model_dir)
    out_path = Path(out_model_dir)
    if out_path.resolve() == src_path.resolve():
        raise ValueError("Refusing to overwrite source model directory")
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Start from the lossless canonical form of the source. Always rebuilt: a directory left by an interrupted
    #    run belongs to whatever source and preset that run had.
    src_st = resolve_stock_safetensors_path(src_path)
    src_sha256 = sha256_file(src_st)
    if not _internal_pipeline_stage:
        meta = read_safetensors_metadata(src_st)
        if meta.get(DERIVED_META_KEY) == "1":
            from ane_weights.pipeline import DirtySourceError

            raise DirtySourceError(
                f"{src_st} was already derived by ane_weights (stage={meta.get(STAGE_META_KEY, 'unknown')}); "
                "run `ane-weights pipeline` from the immutable stock checkpoint instead of re-distilling"
            )
    canon_dir = out_path / "_canon_init"
    if canon_dir.exists():
        shutil.rmtree(canon_dir)
    apply_fix_pipeline(
        src_st,
        canon_dir,
        canonicalize_pre_distill=True,
        _internal_pipeline_stage=_internal_pipeline_stage,
    )

    # 2. Load/generate unlabeled distillation corpus + multi-sentence pairs for T=32..112 coverage
    clips = generate_distill_corpus(
        corpus_dir, num_clips=num_clips, seed=seed, allow_tts_synthesis=allow_tts_synthesis
    )
    if not clips:
        raise ValueError(f"No clips loaded or synthesized from {corpus_dir}")
    quiet_pairs = [(quiet_speech_copy(c), c) for c in clips[::eff_quiet_stride]]
    mc_pairs = (
        multi_condition_pairs(
            np.random.default_rng(seed + 17), clips, stride=int(multi_condition_stride)
        )
        if (multi_condition_stride and len(clips) >= 2)
        else []
    )
    frontier_pairs = (
        live_frontier_pairs(np.random.default_rng(seed + 31), clips, stride=int(live_frontier_stride))
        if (live_frontier_stride and live_frontier_stride > 0)
        else []
    )
    train_clips = list(clips) + [s for s, _ in quiet_pairs] + [s for s, _ in mc_pairs]
    train_teacher_clips = list(clips) + [t for _, t in quiet_pairs] + [t for _, t in mc_pairs]
    train_valid_samples: list[int | None] = [None] * len(train_clips)
    quiet_train = [s for s, _ in quiet_pairs]
    max_pair_samples = int(24.0 * RATE)
    pair_limit = min(64 if len(clips) >= 200 else 32, len(clips) - 1)
    for j in range(0, pair_limit, 2):
        paired = np.concatenate([clips[j], clips[j + 1]])
        if paired.size <= max_pair_samples:
            train_clips.append(paired)
            train_teacher_clips.append(paired)
            train_valid_samples.append(None)
    for s_front, t_front, v_samp in frontier_pairs:
        train_clips.append(s_front)
        train_teacher_clips.append(t_front)
        train_valid_samples.append(int(v_samp))
    # Acoustic stratum of every training item, in the order of `train_clips` (and so of the teacher targets).
    stratum_ids = np.full(len(train_clips), STRATUM_CLEAN, dtype=np.int64)
    stratum_ids[len(clips) : len(clips) + len(quiet_train)] = STRATUM_QUIET
    stratum_sizes = {"clean": len(train_clips) - len(quiet_train), "quiet": len(quiet_train)}
    start_weights = list(hierarchical_temperature_weights({"speech": stratum_sizes}).values())

    rng = np.random.default_rng(seed + 1)
    stress_clip_a = np.clip(clips[0] / max(float(np.max(np.abs(clips[0]))), 1e-6), -1.0, 1.0).astype(np.float32)
    stress_clip_b = np.zeros(int(2.0 * RATE), dtype=np.float32)
    stress_clip_b[int(0.5 * RATE) : int(0.5 * RATE) + 32] = 1.0
    stress_clip_b[int(1.2 * RATE) : int(1.2 * RATE) + 32] = -1.0
    stress_clip_b += 0.01 * rng.standard_normal(len(stress_clip_b)).astype(np.float32)
    stress_clip_b = np.clip(stress_clip_b, -1.0, 1.0).astype(np.float32)
    quiet_probes = [quiet_speech_copy(c) for c in clips[:QUIET_PROBE_CLIPS]]
    norm_probe_clips = clips[:12] + quiet_probes + [stress_clip_a, stress_clip_b]

    # 3. Residual-stream scaling gauge so sum(x^2) starts well below 10,000 everywhere
    init_weights = load_safetensors_numpy(resolve_safetensors_path(canon_dir))
    if ln_guard is LnGuard.ALL:
        alphas = [1.0] * LAYERS
    else:
        alphas = compute_residual_scale_alphas(
            init_weights, norm_probe_clips, target_sum_x2=DISTILL_TARGET_SUM_X2, min_alpha_l0=min_alpha_l0
        )
    cond_weights = apply_residual_scale_gauge(init_weights, alphas)

    if q8_outliers is None or q4_outliers is None:
        auto_q8, auto_q4 = compute_parakeet_outlier_sets(cond_weights, precision)
        if precision == "q8":
            # Everything that is not kept in FP16 is per-row INT8: the "promoted to Q8" set of _quant_ste_op.
            auto_q4 = set(expected_parakeet_linear_ops()) - auto_q8
        q8_set = auto_q8 if q8_outliers is None else q8_outliers
        q4_set = auto_q4 if q4_outliers is None else q4_outliers
    else:
        q8_set = q8_outliers
        q4_set = q4_outliers

    # 4. Precompute/load compact FP16 teacher targets, then release frozen teacher weights from memory
    t_teacher0 = time.perf_counter()
    cache_path: Path | None = None
    cache_meta: dict[str, Any] | None = None
    teacher_weights = load_safetensors_numpy(src_st)
    if teacher_cache_dir is not None:
        cache_dir = Path(teacher_cache_dir)
        fp = _corpus_fingerprint(
            train_clips,
            alphas,
            teacher_top_k,
            teacher_weights,
            teacher_clips=train_teacher_clips,
            valid_samples=train_valid_samples,
        )
        cache_path = cache_dir / f"teacher_targets_{fp}.npz"
        cache_meta = {"fingerprint": fp, "num_clips": len(train_clips), "top_k": teacher_top_k}

    student_ref = ParakeetMLX.from_weights(cond_weights, load_vocab(src_path), dtype=mx.float32)
    joint_out_w = student_ref.joint_out_w
    joint_out_b = student_ref.joint_out_b
    mx.eval(joint_out_w, joint_out_b)

    targets = load_teacher_targets_cache(cache_path, expected_meta=cache_meta) if cache_path is not None else None
    if (
        targets is not None
        and tdt_lattice_weight > 0.0
        and not all("target_tokens" in it and "lattice_pred_vecs" in it for it in targets)
    ):
        targets = None
    cache_hit = targets is not None
    teacher = ParakeetMLX.from_weights(teacher_weights, load_vocab(src_path), dtype=mx.float32)
    if targets is None:
        targets = extract_teacher_targets(
            teacher,
            student_ref,
            train_clips,
            teacher_clips=train_teacher_clips,
            valid_samples=train_valid_samples,
            top_k=teacher_top_k,
            compact_fp16=True,
            cache_path=cache_path,
            cache_meta=cache_meta,
            progress=len(train_clips) >= 64,
        )
    stress_targets = (
        None
        if ln_guard is LnGuard.ALL
        else extract_teacher_targets(teacher, student_ref, [stress_clip_a, stress_clip_b], compact_fp16=True)
    )
    del teacher, teacher_weights, student_ref
    cap_mlx_cache(clear=True)
    teacher_extract_s = round(time.perf_counter() - t_teacher0, 2)

    lut_probe = probe_ane_luts(lut_dir, allow_analytical_fallback=allow_analytical_lut_fallback)
    sig_u16, silu_u16 = load_ane_activation_luts(lut_dir, allow_analytical_fallback=allow_analytical_lut_fallback)
    sig_lut_mx = lut_u16_to_mx_f32(sig_u16)
    silu_lut_mx = lut_u16_to_mx_f32(silu_u16)
    mx.eval(sig_lut_mx, silu_lut_mx)

    params = _build_student_params(init_weights)
    init_joint_enc_fro = float(np.linalg.norm(init_weights["joint.enc.weight"].astype(np.float64)))
    alpha_mx = [mx.array(float(a), dtype=mx.float32) for a in alphas]

    q4_layer_keys: list[tuple[str, int, str]] = []
    for i in range(LAYERS):
        for suffix, pkey in (
            ("ff1_up", "ff1_w1"),
            ("ff1_down", "ff1_w2"),
            ("qkv", "qkv_w"),
            ("att_out", "att_out_w"),
            ("pw1", "pw1_w"),
            ("pw2", "pw2_w"),
            ("ff2_up", "ff2_w1"),
            ("ff2_down", "ff2_w2"),
        ):
            op_name = f"l{i}_{suffix}"
            if op_name not in q8_set and op_name not in q4_set:
                q4_layer_keys.append((op_name, i, pkey))

    def refresh_kmeans_luts(p_tree: dict[str, Any]) -> dict[str, mx.array]:
        cents: dict[str, mx.array] = {}
        for op_name, l_idx, pkey in q4_layer_keys:
            w_eff = p_tree["layers"][l_idx][pkey]
            if pkey in ("ff1_w2", "att_out_w", "pw2_w", "ff2_w2"):
                w_eff = w_eff * alpha_mx[l_idx]
            cents[op_name] = fast_mlx_kmeans_group32(w_eff, group_size=32, n_iter=8)
        mx.eval(list(cents.values()))
        return cents

    def snap_q4_weights(p_tree: dict[str, Any], cents: dict[str, mx.array]) -> dict[str, mx.array]:
        snapped: dict[str, mx.array] = {}
        for op_name, l_idx, pkey in q4_layer_keys:
            w_eff = p_tree["layers"][l_idx][pkey]
            if pkey in ("ff1_w2", "att_out_w", "pw2_w", "ff2_w2"):
                w_eff = w_eff * alpha_mx[l_idx]
            snapped[op_name] = mx.stop_gradient(ste_q4_kmeans(w_eff, cents[op_name], group_size=32))
        mx.eval(list(snapped.values()))
        return snapped

    kmeans_cents = refresh_kmeans_luts(params)
    q4_snaps = snap_q4_weights(params, kmeans_cents)

    def _make_batch_loss(rc_frames: int | None):
        def _loss(p_tree: dict[str, Any], batch: dict[str, Any], snaps: dict[str, mx.array]) -> tuple[mx.array, Any]:
            return distill_loss_from_targets(
                p_tree,
                batch,
                snaps,
                joint_out_w=joint_out_w,
                joint_out_b=joint_out_b,
                sig_lut_mx=sig_lut_mx,
                silu_lut_mx=silu_lut_mx,
                alpha_mx=alpha_mx,
                q8_set=q8_set,
                q4_set=q4_set,
                ln_barrier_limit=ln_barrier_limit,
                ln_barrier_weight=ln_barrier_weight,
                headroom_abs_limit=headroom_abs_limit,
                headroom_weight=headroom_weight,
                ln_guard=ln_guard,
                right_context_frames=rc_frames,
                tdt_lattice_weight=tdt_lattice_weight,
                joint_norm_anchor_weight=joint_norm_anchor_weight,
                target_joint_enc_norm=init_joint_enc_fro,
            )
        return _loss

    _batch_loss = _make_batch_loss(None)
    _causal_batch_loss = _make_batch_loss(right_context_frames) if right_context_frames is not None else None

    def _stress_loss(
        p_tree: dict[str, Any],
        stress_batch: dict[str, Any],
        snaps: dict[str, mx.array],
    ) -> tuple[mx.array, Any]:
        _, _, ln_pen, hr_pen, max_sx2, max_abs = ane_student_forward(
            p_tree,
            stress_batch["sub_feat"],
            stress_batch["pos"],
            snaps,
            sig_lut_mx=sig_lut_mx,
            silu_lut_mx=silu_lut_mx,
            alpha_mx=alpha_mx,
            q8_set=q8_set,
            q4_set=q4_set,
            valid_mask=stress_batch["valid_mask"],
            attn_mask=stress_batch["attn_mask"],
            ln_barrier_limit=ln_barrier_limit,
            headroom_abs_limit=headroom_abs_limit,
            ln_guard=ln_guard,
        )
        b_scale = float(max(int(stress_batch["sub_feat"].shape[0]), 1))
        pen = ln_barrier_weight * (ln_pen / b_scale) + headroom_weight * (hr_pen / b_scale)
        return pen, (max_sx2, max_abs)

    eff_bs = max(int(batch_size), 1)
    n_batches_per_epoch = max((len(targets) + eff_bs - 1) // eff_bs, 1)
    total_steps = max(epochs * n_batches_per_epoch, 1)
    schedule = build_warmup_cosine_schedule(
        lr,
        total_steps,
        warmup_steps=warmup_steps,
        warmup_frac=warmup_frac,
        min_lr_ratio=0.1,
    )
    if optimizer_name == "muon":
        optimizer: Any = MuonHybridOptimizer(learning_rate=schedule, weight_decay=1e-5)
        optimizer.init(params)
    else:
        optimizer = optim.AdamW(learning_rate=schedule, weight_decay=1e-5)

    vg_raw = mx.value_and_grad(_batch_loss)
    vg_causal_raw = mx.value_and_grad(_causal_batch_loss) if _causal_batch_loss is not None else None
    use_compile_vg = tdt_lattice_weight <= 0.0
    if stress_targets is not None:
        vg_stress_raw = mx.value_and_grad(_stress_loss)
        stress_batch = _collate_target_batch(stress_targets, bucket_step=16)
        compiled_stress_vg: Any = mx.compile(vg_stress_raw)
    else:
        stress_batch = None
        compiled_stress_vg = None

    @partial(mx.compile, inputs=[params, optimizer.state], outputs=[params, optimizer.state])
    def compiled_opt_step(grads_in: dict[str, Any]) -> mx.array:
        return step_scoped_optimizer(optimizer, params, grads_in, scope=scope_enum, max_grad_norm=max_grad_norm)

    compiled_vg_cache: dict[tuple[int, int, int, bool], Any] = {}

    def _get_compiled_vg(b_sz: int, t_b: int, s_b: int, use_causal: bool = False) -> Any:
        target_vg = vg_causal_raw if (use_causal and vg_causal_raw is not None) else vg_raw
        if not use_compile_vg:
            return target_vg
        key = (b_sz, t_b, s_b, bool(use_causal and vg_causal_raw is not None))
        fn = compiled_vg_cache.get(key)
        if fn is None:
            fn = mx.compile(target_vg)
            compiled_vg_cache[key] = fn
        return fn

    snap_interval = max(1, 20 // eff_bs)
    stress_interval = max(1, 8 // eff_bs)

    t_train0 = time.perf_counter()
    history: list[dict[str, Any]] = []
    step_idx = 0
    if len(targets) != len(stratum_ids):
        raise ValueError(f"{len(targets)} teacher targets for {len(stratum_ids)} training clips")
    for ep in range(epochs):
        if ep > 0:
            kmeans_cents = refresh_kmeans_luts(params)
            q4_snaps = snap_q4_weights(params, kmeans_cents)
        if sampling is Curriculum.COSINE:
            stratum_weights = cosine_curriculum_weights(start_weights, ep, max(epochs - 1, 1))
            order = stratified_epoch_indices(stratum_ids, stratum_weights, rng)
        else:
            stratum_weights = np.array(list(stratum_sizes.values()), dtype=np.float64) / len(stratum_ids)
            order = None
        batches = _make_epoch_batches(
            targets, eff_bs, rng, bucket_step=16, order=order, frontier_loss_boost=frontier_loss_boost
        )
        ep_losses: list[float] = []
        ep_kls: list[float] = []
        ep_grad_norms: list[float] = []
        ep_max_sx2 = 0.0
        ep_max_abs = 0.0
        ep_ln_violations = 0
        for b_pos, batch in enumerate(batches):
            if step_idx > 0 and step_idx % snap_interval == 0:
                q4_snaps = snap_q4_weights(params, kmeans_cents)
            b_cur = int(batch["sub_feat"].shape[0])
            use_causal_step = bool(
                right_context_frames is not None and float(rng.random()) < float(causal_step_prob)
            )
            vg_fn = _get_compiled_vg(
                b_cur, int(batch["t_bucket"]), int(batch["s_bucket"]), use_causal=use_causal_step
            )
            (loss_val, (kl_val, max_sx2, max_abs)), grads = vg_fn(params, batch, q4_snaps)
            if compiled_stress_vg is not None and step_idx % stress_interval == 0:
                (s_pen, (s_sx2, s_abs)), s_grads = compiled_stress_vg(params, stress_batch, q4_snaps)
                loss_val = loss_val + s_pen
                max_sx2 = mx.maximum(max_sx2, s_sx2)
                max_abs = mx.maximum(max_abs, s_abs)
                grads = tree_map(lambda a, b: a + b, grads, s_grads)

            grad_norm = compiled_opt_step(grads)
            mx.eval(params, optimizer.state, loss_val, kl_val, max_sx2, max_abs, grad_norm)
            gn_f = float(grad_norm)
            if not math.isfinite(gn_f):
                raise FloatingPointError(f"Non-finite gradient norm at epoch {ep + 1} step {b_pos + 1}")
            sx2_f = float(max_sx2)
            abs_f = float(max_abs)
            if sx2_f >= ln_barrier_limit:
                ep_ln_violations += 1
            ep_losses.append(float(loss_val))
            ep_kls.append(float(kl_val))
            ep_grad_norms.append(gn_f)
            ep_max_sx2 = max(ep_max_sx2, sx2_f)
            ep_max_abs = max(ep_max_abs, abs_f)
            step_idx += 1
            if (b_pos + 1) % max(1, len(batches) // 4) == 0:
                print(
                    f"  [distill] ep {ep + 1} step {b_pos + 1}/{len(batches)}: "
                    f"loss={float(loss_val):.4f} kl={float(kl_val):.4f} gnorm={gn_f:.3f}",
                    flush=True,
                )

        cur_lr = float(schedule(mx.array(max(step_idx - 1, 0))))
        rec = {
            "epoch": ep + 1,
            "mean_loss": float(np.mean(ep_losses)),
            "mean_tok_kl": float(np.mean(ep_kls)),
            "mean_grad_norm": float(np.mean(ep_grad_norms)),
            "max_grad_norm": float(np.max(ep_grad_norms)),
            "max_ln_sum_x2": ep_max_sx2,
            "min_ln_acc_headroom": float(ANE_M2_ACC_LIMIT - ep_max_sx2),
            "ln_acc_headroom_ratio": float(ANE_M2_ACC_LIMIT / max(ep_max_sx2, 1e-6)),
            "max_abs_residual": ep_max_abs,
            "ln_barrier_violations": int(ep_ln_violations),
            "lr": cur_lr,
            "stratum_weights": dict(zip(stratum_sizes, (round(float(w), 6) for w in stratum_weights), strict=True)),
        }
        history.append(rec)
        cap_mlx_cache(clear=True)
        print(
            f"[distill] epoch {ep + 1}/{epochs}: loss={rec['mean_loss']:.4f} "
            f"tok_kl={rec['mean_tok_kl']:.4f} max_ln_sum_x2={rec['max_ln_sum_x2']:.1f} "
            f"(headroom={rec['min_ln_acc_headroom']:.1f}) lr={cur_lr:.2e}",
            flush=True,
        )

    student_train_s = round(time.perf_counter() - t_train0, 2)

    # The trained function is the unscaled parameters under the pre-training alphas: that is what student_forward
    # evaluated. It is saved as is only on request; by default the gauges are re-established on what training
    # produced.
    trained_unscaled = _export_student_params(init_weights, params)
    cap_mlx_cache(clear=True)
    as_trained = apply_residual_scale_gauge(trained_unscaled, alphas)
    post_distill: dict[str, Any] | None = None
    if post_canonicalize:
        if ln_guard is LnGuard.ALL:
            final_weights, gauge_steps = apply_algebraic_gauges(trained_unscaled, balance_pre_ln=False)
            post_distill = {
                "ln_guard": ln_guard.value,
                "gauge_steps": [
                    {
                        "name": s.name,
                        "rel_l2_weight_delta": s.rel_l2_weight_delta,
                        "changed_tensors": len(s.changed_tensors),
                    }
                    for s in gauge_steps
                ],
                "stats_as_trained": checkpoint_health_stats(as_trained),
                "stats_final": checkpoint_health_stats(final_weights),
            }
        else:
            probes = [clip["audio"] for clip in build_stress_audio_clips(None)] + norm_probe_clips
            final_weights, post_distill = _recanonicalize_trained(
                trained_unscaled, as_trained, alphas, probes, min_alpha_l0=min_alpha_l0
            )
    else:
        final_weights = as_trained
    del trained_unscaled, as_trained
    final_q8, final_q4 = compute_parakeet_outlier_sets(final_weights, precision)
    if precision == "q8":
        final_q4 = set(expected_parakeet_linear_ops()) - final_q8
    outlier_drift = {
        "fp16_kept_ops_trained_with": len(q8_set),
        "fp16_kept_ops_final": len(final_q8),
        "fp16_kept_ops_changed": sorted(q8_set ^ final_q8),
        "promoted_ops_changed": sorted(q4_set ^ final_q4),
    }
    if canon_dir.exists():
        shutil.rmtree(canon_dir)
    save_safetensors_numpy(
        out_path / "model.safetensors",
        final_weights,
        metadata=derived_safetensors_metadata("distill_ane", src_sha256),
    )
    link_companion_files(src_path, out_path)

    return {
        "src_model_dir": str(src_path),
        "out_model_dir": str(out_path),
        "num_clips": len(clips),
        "num_train_items": len(targets),
        "batch_size": eff_bs,
        "epochs": epochs,
        "teacher_top_k": teacher_top_k,
        "teacher_cache_hit": cache_hit,
        "teacher_extract_s": teacher_extract_s,
        "student_train_s": student_train_s,
        "lut_probe": lut_probe,
        "alphas": [round(float(a), 6) for a in alphas],
        "precision": precision,
        "optimizer": optimizer_name,
        "min_alpha_l0": min_alpha_l0,
        "ln_guard": ln_guard.value,
        "quiet_rms_dbfs": QUIET_SPEECH_RMS_DBFS,
        "quiet_train_stride": eff_quiet_stride,
        "num_quiet_train_clips": len(quiet_train),
        "curriculum": sampling.value,
        "stratum_sizes": stratum_sizes,
        "num_live_frontier_clips": len(frontier_pairs),
        "frontier_loss_boost": frontier_loss_boost,
        "joint_norm_anchor_weight": joint_norm_anchor_weight,
        "tdt_lattice_weight": tdt_lattice_weight,
        "right_context_frames": right_context_frames,
        "causal_step_prob": causal_step_prob,
        "train_scope": scope_enum.value,
        "num_norm_probe_clips": len(norm_probe_clips),
        "post_canonicalize": post_canonicalize,
        "post_distill": post_distill,
        "outlier_set_drift": outlier_drift,
        "history": history,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


CLI_DESCRIPTION = "End-to-end MLX ANE-STE self-distillation for Parakeet Q4"


def add_distill_arguments(ap: argparse.ArgumentParser) -> None:
    """Arguments of `ane-weights distill-ane`."""
    ap.add_argument("--src", required=True, help="Source Parakeet checkpoint directory")
    ap.add_argument("--out", required=True, help="Output distilled checkpoint directory")
    ap.add_argument(
        "--corpus-dir",
        required=True,
        help="Corpus directory (manifest.json + WAVs or .wav tree) or target dir to synthesize clips",
    )
    ap.add_argument(
        "--num-clips",
        type=int,
        default=None,
        help="Optional cap on corpus clips (default: all or 96 synth)",
    )
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup-frac", type=float, default=0.08)
    ap.add_argument("--warmup-steps", type=int, default=None)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--teacher-cache", default=None, help="Directory for compact FP16 teacher target cache")
    ap.add_argument("--top-k", type=int, default=None, help="Optional top-K token logits for compact teacher targets")
    ap.add_argument("--lut-dir", default=None, help="Directory containing 65,536-entry M4 hardware LUT .npz files")
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument(
        "--quiet-train-stride",
        type=int,
        default=None,
        help="Include every Nth clip as a -52 dBFS quiet training copy (default: 2 for q4, 4 for q8)",
    )
    ap.add_argument(
        "--multi-condition-stride",
        type=int,
        default=2,
        help="Include every Nth clip under shoebox-RIR / 8-talker cafe babble / boundary-crop conditions (0 disables)",
    )
    ap.add_argument(
        "--live-frontier-stride",
        type=int,
        default=0,
        help="Include every Nth clip as a LiveStream right-edge prefix paired against the full-context teacher",
    )
    ap.add_argument(
        "--frontier-loss-boost",
        type=float,
        default=2.0,
        help="Extra supervision weight on the rightmost 240 ms live frontier frames (default: 2.0)",
    )
    ap.add_argument(
        "--joint-norm-anchor",
        type=float,
        default=0.0,
        help="Penalty anchoring ||joint.enc.weight||_F to canonical acoustic-to-LM energy ratio during retraining",
    )
    ap.add_argument(
        "--tdt-lattice-weight",
        type=float,
        default=0.0,
        help="Weight on exact TDT transducer forward-backward lattice marginal loss (0 disables)",
    )
    ap.add_argument(
        "--right-context-frames",
        type=int,
        default=None,
        help="Bounded future right-context lookahead in 80 ms frames for stochastic causal masking (e.g. 2)",
    )
    ap.add_argument(
        "--causal-step-prob",
        type=float,
        default=0.5,
        help="Fraction of training batches using bounded right-context masking when --right-context-frames is set",
    )
    ap.add_argument(
        "--train-scope",
        choices=tuple(s.value for s in TrainScope),
        default=TrainScope.FULL.value,
        help="Trainable submodule scope (full, head_and_top4, attention_conv_head)",
    )
    ap.add_argument(
        "--curriculum",
        choices=tuple(c.value for c in Curriculum),
        default=Curriculum.COSINE.value,
        help="Clean/quiet stratum sampling per epoch: cosine schedule to uniform (arXiv:2509.14128v2 4.3) or none",
    )
    ap.add_argument("--precision", choices=("q4", "q8"), default="q4", help="Student weight quantizer")
    ap.add_argument(
        "--optimizer",
        choices=("adamw", "muon"),
        default="adamw",
        help="Optimizer for student distillation (adamw or 2D Newton-Schulz muon)",
    )
    ap.add_argument(
        "--min-alpha-l0",
        type=float,
        default=None,
        help="Lower clamp of the layer-0 residual gauge; layer 0 then keeps its LayerNorm peak guard",
    )
    ap.add_argument(
        "--ln-guard",
        choices=tuple(g.value for g in LnGuard),
        default=None,
        help="LayerNorm peak-guard policy during distillation (default: none if --min-alpha-l0 is omitted, else l0)",
    )
    ap.add_argument("--json", default=None, help="Optional JSON report path")


def run_distill_args(args: argparse.Namespace) -> int:
    """Runs the distillation described by parsed `add_distill_arguments` arguments; returns the exit code."""
    report = distill_parakeet_ane_q4(
        Path(args.src).expanduser().resolve(),
        Path(args.out).expanduser().resolve(),
        corpus_dir=Path(args.corpus_dir).expanduser().resolve(),
        num_clips=args.num_clips,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        warmup_frac=args.warmup_frac,
        warmup_steps=args.warmup_steps,
        max_grad_norm=args.max_grad_norm,
        lut_dir=Path(args.lut_dir).expanduser().resolve() if args.lut_dir else None,
        teacher_cache_dir=Path(args.teacher_cache).expanduser().resolve() if args.teacher_cache else None,
        teacher_top_k=args.top_k,
        seed=args.seed,
        precision=args.precision,
        quiet_train_stride=args.quiet_train_stride,
        multi_condition_stride=args.multi_condition_stride,
        live_frontier_stride=args.live_frontier_stride,
        frontier_loss_boost=args.frontier_loss_boost,
        joint_norm_anchor_weight=args.joint_norm_anchor,
        tdt_lattice_weight=args.tdt_lattice_weight,
        right_context_frames=args.right_context_frames,
        causal_step_prob=args.causal_step_prob,
        train_scope=args.train_scope,
        min_alpha_l0=args.min_alpha_l0,
        ln_guard=LnGuard(args.ln_guard) if args.ln_guard is not None else None,
        optimizer_name=args.optimizer,
        curriculum=args.curriculum,
    )
    if args.json:
        jp = Path(args.json).expanduser().resolve()
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


__all__ = [
    "CLI_DESCRIPTION",
    "DISTILL_PROMPTS",
    "Curriculum",
    "TrainScope",
    "mask_grads_for_train_scope",
    "restore_frozen_params_for_train_scope",
    "step_scoped_optimizer",
    "MULTILINGUAL_INTERROGATIVE_PROMPTS",
    "MuonHybridOptimizer",
    "add_distill_arguments",
    "ane_lut_ste",
    "ane_student_forward",
    "apply_residual_scale_gauge",
    "build_warmup_cosine_schedule",
    "compute_residual_scale_alphas",
    "cosine_curriculum_weights",
    "distill_loss_from_targets",
    "distill_parakeet_ane_q4",
    "extract_teacher_targets",
    "fast_mlx_kmeans_group32",
    "generate_distill_corpus",
    "hierarchical_temperature_weights",
    "load_ane_activation_luts",
    "load_distill_corpus",
    "load_teacher_targets_cache",
    "lut_u16_to_mx_f32",
    "newton_schulz_orthogonalize",
    "probe_ane_luts",
    "residual_ln_cliff_penalty",
    "run_distill_args",
    "save_teacher_targets_cache",
    "ste_q4_group32",
    "stratified_epoch_indices",
    "ste_q4_kmeans",
    "ste_q8_per_row",
]
