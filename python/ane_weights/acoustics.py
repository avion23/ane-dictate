"""Synthetic room acoustics for calibration, distillation and health gates.

A shoebox room impulse response by the image-source method (Allen & Berkley, 1979), an 8-talker cafe babble
mixture at an exact signal-to-noise ratio, ceramic dish clinks and tight boundary crops. Pure NumPy/SciPy: every
function draws from the `numpy.random.Generator` it is given and nothing else, so a seed reproduces a corpus.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from enum import StrEnum

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

from ane_weights.audio import pink_noise
from ane_weights.types import RATE

SPEED_OF_SOUND_M_S = 343.0
# Sabine/Eyring constant 24 ln(10) / c in s/m at c = 343 m/s: RT60 = EYRING_K * V / (-S ln(1 - alpha)).
EYRING_K = 0.1611
# Half-width in samples of the Hann-windowed sinc that places an image at its fractional delay.
_SINC_HALF_WIDTH = 8
# Peak ceiling of a mixture: above it the whole mixture is scaled down, which leaves its SNR as it is.
_PEAK_CEILING = 0.98
_MIN_WALL_CLEARANCE_M = 0.1


class AcousticCondition(StrEnum):
    """Conditions a calibration or distillation clip is put under."""

    CLEAN = "clean"
    CAFE_BABBLE = "cafe_babble"
    SHOEBOX_REVERB = "shoebox_reverb"
    QUIET_BANDLIMITED = "quiet_bandlimited"
    BOUNDARY_CROP = "boundary_crop"


# The order `condition_for_index` cycles through. Five conditions: coprime with the six calibration languages and
# with an every-other-clip interleave, so no language or voice is tied to one condition.
CONDITION_CYCLE: tuple[AcousticCondition, ...] = (
    AcousticCondition.CLEAN,
    AcousticCondition.CAFE_BABBLE,
    AcousticCondition.SHOEBOX_REVERB,
    AcousticCondition.QUIET_BANDLIMITED,
    AcousticCondition.BOUNDARY_CROP,
)
CAFE_SNR_DB_RANGE: tuple[float, float] = (5.0, 14.0)
REVERB_RT60_S_RANGE: tuple[float, float] = (0.25, 0.70)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def _mono(x: np.ndarray, what: str) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{what}: expected non-empty mono audio, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{what}: audio contains non-finite samples")
    return arr


def eyring_reflection(room_m: Sequence[float], rt60_s: float) -> float:
    """Wall reflection coefficient beta = exp(-EYRING_K * V / (S * rt60_s)) of the image-source model.

    Eyring's RT60 = EYRING_K * V / (-S ln(1 - alpha)) makes this the energy a wall reflects, 1 - alpha, in a
    diffuse field; the pressure coefficient of that theory is its square root. The image-source model of a
    rectangular room is not diffuse: its walls are mirrors, and the images along the longest axis, which meet a
    wall least often, carry its late decay. Measured on `shoebox_rir` (`measure_rt60`, -5 to -35 dB, image order
    24, room 6.5 x 5.2 x 3.1 m, source 0.7 m and 3.4 m away), the square root decays 1.6x slower than `rt60_s`
    asks (0.48, 0.74, 1.12 s for 0.30, 0.45, 0.70 s), this coefficient 0.71x to 0.81x as slow (0.21, 0.35,
    0.57 s). It is the closer of the two and errs towards the drier room.
    """
    lx, ly, lz = (float(v) for v in room_m)
    if min(lx, ly, lz) <= 0.0 or not all(math.isfinite(v) for v in (lx, ly, lz)):
        raise ValueError(f"room_m must be three positive finite lengths, got {tuple(room_m)}")
    if not (math.isfinite(rt60_s) and rt60_s > 0.0):
        raise ValueError(f"rt60_s must be positive and finite, got {rt60_s}")
    volume = lx * ly * lz
    surface = 2.0 * (lx * ly + ly * lz + lx * lz)
    return math.exp(-EYRING_K * volume / (surface * rt60_s))


def shoebox_rir(
    rng: np.random.Generator,
    room_m: Sequence[float] = (6.5, 5.2, 3.1),
    src_m: Sequence[float] = (2.1, 2.0, 1.4),
    mic_m: Sequence[float] = (2.6, 2.4, 1.2),
    rt60_s: float = 0.45,
    fs: int = RATE,
    max_order: int = 6,
    *,
    position_jitter_m: float = 0.15,
    hf_loss_db: float = 0.6,
) -> np.ndarray:
    """Impulse response from `src_m` to `mic_m` in a rectangular room, by the image-source method.

    Every wall reflects the pressure fraction `eyring_reflection(room_m, rt60_s)` (see there for the reverberation
    time that gives, which is 0.7x to 0.8x `rt60_s`). The images are those of the
    lattice cells within `max_order` room lengths of the longest axis, on every axis as many cells as reach as far,
    and of those the ones no farther than the nearest face of that lattice (2 * max_order * the longest room
    length): the response is complete up to that distance and ends there, faded out over its last 10 ms, rather
    than thinning out direction by direction.

    An image at distance d arrives d / c later with pressure beta^reflections / d, placed at its fractional sample
    by a Hann-windowed sinc. Walls take more of the treble: an image loses `hf_loss_db` at fs / 2 per reflection
    (linearly less below, nothing at 0 Hz; zero phase). The response is scaled so that the direct path has gain 1.

    `rng` moves source and microphone by up to `position_jitter_m` on each axis (0 for the exact positions), so
    repeated calls give distinct responses of the same room.
    """
    room = np.asarray(room_m, dtype=np.float64)
    src = np.asarray(src_m, dtype=np.float64)
    mic = np.asarray(mic_m, dtype=np.float64)
    if room.shape != (3,) or src.shape != (3,) or mic.shape != (3,):
        raise ValueError("room_m, src_m and mic_m must each hold three coordinates")
    if fs <= 0 or max_order < 0:
        raise ValueError(f"fs must be positive and max_order >= 0, got fs={fs}, max_order={max_order}")
    if not (math.isfinite(position_jitter_m) and position_jitter_m >= 0.0):
        raise ValueError(f"position_jitter_m must be finite and >= 0, got {position_jitter_m}")
    if not (math.isfinite(hf_loss_db) and hf_loss_db >= 0.0):
        raise ValueError(f"hf_loss_db must be finite and >= 0, got {hf_loss_db}")
    beta = eyring_reflection(room, rt60_s)
    if np.any(room <= 2.0 * _MIN_WALL_CLEARANCE_M):
        raise ValueError(f"room_m {tuple(room)} leaves no clearance from its walls")
    if position_jitter_m > 0.0:
        src = src + rng.uniform(-position_jitter_m, position_jitter_m, size=3)
        mic = mic + rng.uniform(-position_jitter_m, position_jitter_m, size=3)
        src = np.clip(src, _MIN_WALL_CLEARANCE_M, room - _MIN_WALL_CLEARANCE_M)
        mic = np.clip(mic, _MIN_WALL_CLEARANCE_M, room - _MIN_WALL_CLEARANCE_M)
    if np.any(src <= 0.0) or np.any(src >= room) or np.any(mic <= 0.0) or np.any(mic >= room):
        raise ValueError("src_m and mic_m must lie inside the room")
    direct = float(np.linalg.norm(src - mic))
    if direct < 1e-3:
        raise ValueError("source and microphone coincide")

    # Image lattice: cell n along an axis of length L holds the images (1 - 2p) * s + 2nL for p in {0, 1}, reached
    # by |2n - p| reflections off the two walls across that axis.
    reach = 2.0 * max_order * float(np.max(room))
    radius = max(reach, direct)
    axes_pos: list[np.ndarray] = []
    axes_refl: list[np.ndarray] = []
    for axis in range(3):
        cells = int(math.ceil(radius / (2.0 * room[axis]))) + 1
        n = np.arange(-cells, cells + 1, dtype=np.float64)
        pos = np.concatenate([src[axis] + 2.0 * n * room[axis], -src[axis] + 2.0 * n * room[axis]])
        refl = np.concatenate([np.abs(2.0 * n), np.abs(2.0 * n - 1.0)])
        axes_pos.append(pos - mic[axis])
        axes_refl.append(refl)
    dist = np.sqrt(
        axes_pos[0][:, None, None] ** 2 + axes_pos[1][None, :, None] ** 2 + axes_pos[2][None, None, :] ** 2
    ).ravel()
    refl = (axes_refl[0][:, None, None] + axes_refl[1][None, :, None] + axes_refl[2][None, None, :]).ravel()
    keep = dist <= radius
    dist = dist[keep]
    refl = refl[keep].astype(np.int64)

    gain = np.power(beta, refl) * (direct / dist)
    delay = dist * (float(fs) / SPEED_OF_SOUND_M_S)
    n_out = int(math.ceil(radius * fs / SPEED_OF_SOUND_M_S)) + _SINC_HALF_WIDTH + 2
    base = np.floor(delay).astype(np.int64)
    frac = delay - base
    taps = np.arange(-_SINC_HALF_WIDTH, _SINC_HALF_WIDTH + 1, dtype=np.float64)
    offset = taps[None, :] - frac[:, None]
    window = 0.5 * (1.0 + np.cos(np.pi * offset / (_SINC_HALF_WIDTH + 1)))
    kernel = np.sinc(offset) * window * gain[:, None]
    index = base[:, None] + taps[None, :].astype(np.int64)
    valid = (index >= 0) & (index < n_out)
    orders = int(refl.max()) + 1
    flat = (refl[:, None] * n_out + index)[valid]
    by_order = np.bincount(flat, weights=kernel[valid], minlength=orders * n_out).reshape(orders, n_out)

    if hf_loss_db > 0.0:
        freqs = np.fft.rfftfreq(n_out, 1.0 / fs)
        per_reflection_db = -hf_loss_db * freqs / (0.5 * fs)
        response = np.power(10.0, per_reflection_db[None, :] * np.arange(orders)[:, None] / 20.0)
        rir = np.fft.irfft(np.sum(np.fft.rfft(by_order, axis=1) * response, axis=0), n=n_out)
    else:
        rir = by_order.sum(axis=0)

    # The fade never reaches back into the direct path (a response of the direct path alone has no tail to fade).
    fade = min(int(0.010 * fs), n_out - (int(direct * fs / SPEED_OF_SOUND_M_S) + _SINC_HALF_WIDTH + 2))
    if fade > 1:
        rir[-fade:] *= 0.5 * (1.0 + np.cos(np.pi * np.arange(fade) / fade))
    if not np.all(np.isfinite(rir)):
        raise ValueError("shoebox_rir produced non-finite samples")
    return rir.astype(np.float32)


def direct_path_sample(rir: np.ndarray) -> int:
    """Index of the direct path of a `shoebox_rir` response: its first sample of at least half the peak."""
    mag = np.abs(np.asarray(rir, dtype=np.float64))
    if mag.size == 0 or float(mag.max()) <= 0.0:
        raise ValueError("impulse response is empty or silent")
    return int(np.argmax(mag >= 0.5 * mag.max()))


def measure_rt60(rir: np.ndarray, fs: int = RATE, *, decay_db: tuple[float, float] = (-5.0, -25.0)) -> float:
    """Reverberation time of `rir` from the slope of its Schroeder decay between the two `decay_db` levels."""
    energy = np.square(np.asarray(rir, dtype=np.float64))
    schroeder = np.cumsum(energy[::-1])[::-1]
    if schroeder.size == 0 or schroeder[0] <= 0.0:
        raise ValueError("impulse response is empty or silent")
    level = 10.0 * np.log10(np.maximum(schroeder / schroeder[0], 1e-30))
    hi, lo = decay_db
    start = int(np.argmax(level <= hi))
    stop = int(np.argmax(level <= lo))
    if stop <= start:
        raise ValueError(f"impulse response does not decay from {hi} to {lo} dB")
    slope, _ = np.polyfit(np.arange(start, stop + 1) / float(fs), level[start : stop + 1], 1)
    return float(-60.0 / slope)


def convolve_reverb(x: np.ndarray, rir: np.ndarray) -> np.ndarray:
    """`x` through `rir`, as long as `x` and aligned with it: the direct path of `rir` carries no delay."""
    dry = _mono(x, "convolve_reverb")
    start = direct_path_sample(rir)
    wet = fftconvolve(dry.astype(np.float64), np.asarray(rir, dtype=np.float64), mode="full")
    return wet[start : start + dry.size].astype(np.float32)


def dish_clink_burst(rng: np.random.Generator, fs: int = RATE) -> np.ndarray:
    """A cup set on its saucer: 3 to 6 damped modes of ceramic or glass between 2.0 and 5.8 kHz, peak 1.

    Every mode falls by 60 dB within its own decay time of 15 to 45 ms after a 0.5 ms attack; the burst is as
    long as its slowest mode, 240 to 720 samples at 16 kHz.
    """
    if fs <= 2 * 5800:
        raise ValueError(f"fs={fs} cannot carry modes up to 5.8 kHz")
    modes = int(rng.integers(3, 7))
    freqs = rng.uniform(2000.0, 5800.0, size=modes)
    decays = rng.uniform(0.015, 0.045, size=modes)
    amps = rng.uniform(0.3, 1.0, size=modes)
    phases = rng.uniform(0.0, 2.0 * math.pi, size=modes)
    n = int(math.ceil(float(decays.max()) * fs))
    t = np.arange(n, dtype=np.float64) / fs
    envelope = np.power(10.0, -3.0 * t[None, :] / decays[:, None])
    y = np.sum(amps[:, None] * envelope * np.sin(2.0 * math.pi * freqs[:, None] * t[None, :] + phases[:, None]), axis=0)
    attack = max(2, int(0.0005 * fs))
    y[:attack] *= 0.5 * (1.0 - np.cos(np.pi * np.arange(attack) / attack))
    return (y / float(np.max(np.abs(y)))).astype(np.float32)


def _position_at(
    rng: np.random.Generator, room: np.ndarray, center: np.ndarray, lo_m: float, hi_m: float
) -> np.ndarray:
    """A point inside `room` whose horizontal distance from `center` is drawn from [lo_m, hi_m]."""
    margin = 3.0 * _MIN_WALL_CLEARANCE_M
    for _ in range(64):
        bearing = rng.uniform(0.0, 2.0 * math.pi)
        r = rng.uniform(lo_m, hi_m)
        point = np.array(
            [center[0] + r * math.cos(bearing), center[1] + r * math.sin(bearing), rng.uniform(1.0, 1.7)]
        )
        if np.all(point >= margin) and np.all(point <= room - margin):
            return point
    raise ValueError(f"no position {lo_m}..{hi_m} m from {tuple(center)} fits in a room of {tuple(room)} m")


def _loop_with_crossfade(clip: np.ndarray, start: int, length: int, *, xfade: int) -> np.ndarray:
    """Loops `clip` starting at `start` to `length` samples with raised-cosine crossfades across wrap seams."""
    c_len = int(clip.size)
    if length <= 0 or c_len == 0:
        return np.zeros(max(0, length), dtype=np.float32)
    xf = min(max(0, int(xfade)), c_len // 4)
    if xf < 2:
        return np.resize(np.roll(clip, -start), length).astype(np.float32, copy=False)
    fade_in = 0.5 * (1.0 - np.cos(np.pi * (np.arange(xf, dtype=np.float64) + 0.5) / float(xf)))
    fade_out = 1.0 - fade_in
    clip64 = clip.astype(np.float64, copy=False)
    out = np.empty(length, dtype=np.float64)
    first_take = min(c_len - start, length)
    out[:first_take] = clip64[start : start + first_take]
    pos = first_take
    while pos < length:
        ov = min(xf, pos, c_len)
        out[pos - ov : pos] = out[pos - ov : pos] * fade_out[:ov] + clip64[:ov] * fade_in[:ov]
        take = min(c_len - ov, length - pos)
        if take > 0:
            out[pos : pos + take] = clip64[ov : ov + take]
            pos += take
        else:
            break
    return out.astype(np.float32)


def cafe_babble_mix(
    rng: np.random.Generator,
    target_speech: np.ndarray,
    babble_pool: Sequence[np.ndarray],
    snr_db: float = 8.0,
    rt60_s: float = 0.45,
    n_talkers: int = 8,
    clink_rate_hz: float = 0.8,
    fs: int = RATE,
    *,
    return_components: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`target_speech` as a microphone hears it at a cafe table, `snr_db` above the room.

    One shoebox room of about 6.5 x 5.2 x 3.1 m and reverberation time `rt60_s` holds everything. The target
    talks 0.4 to 1.0 m from the microphone (near to mid field: the critical distance of this room is about 0.9 m).
    `n_talkers` other voices, each a clip of `babble_pool` from a random point on and at its own level within
    +-3 dB, talk 2 m or more away through their own impulse responses: a diffuse field of uncorrelated voices.
    Under them runs ventilation rumble (pink noise below 180 Hz, 12 dB under the voices), and dishes clink at
    Poisson times, `clink_rate_hz` a second, peaking 12 to 20 dB above the RMS of the voices.

    The room (voices, rumble and clinks together) is scaled so that the RMS of the reverberant target over the
    whole clip is exactly `snr_db` above its RMS. A mixture peaking above 0.98 is scaled down as a whole, which
    changes no ratio. Returns the mixture, as long as `target_speech` and aligned with it; with
    `return_components` also the reverberant target and the scaled room, which add up to it.
    """
    target = _mono(target_speech, "target_speech")
    if n_talkers < 1:
        raise ValueError(f"n_talkers must be >= 1, got {n_talkers}")
    if not math.isfinite(snr_db):
        raise ValueError(f"snr_db must be finite, got {snr_db}")
    if not (math.isfinite(clink_rate_hz) and clink_rate_hz >= 0.0):
        raise ValueError(f"clink_rate_hz must be finite and >= 0, got {clink_rate_hz}")
    pool = [_mono(clip, f"babble_pool[{i}]") for i, clip in enumerate(babble_pool)]
    pool = [clip for clip in pool if _rms(clip) > 0.0]
    if not pool:
        raise ValueError("babble_pool holds no audible clip: a cafe needs voices")
    n = target.size

    room = np.array([6.5, 5.2, 3.1]) * rng.uniform(0.9, 1.15, size=3)
    mic = np.array([rng.uniform(0.35, 0.65) * room[0], rng.uniform(0.35, 0.65) * room[1], rng.uniform(0.7, 1.2)])
    near = _position_at(rng, room, mic, 0.4, 1.0)
    speech = convolve_reverb(target, shoebox_rir(rng, room, near, mic, rt60_s, fs, position_jitter_m=0.0))
    speech_rms = _rms(speech)
    if speech_rms <= 0.0:
        raise ValueError("target_speech is silent: it has no level to set the room against")

    farthest = 0.5 * float(np.hypot(room[0], room[1])) - 0.5
    xfade_samples = max(0, int(round(0.015 * fs)))
    voices = np.zeros(n, dtype=np.float64)
    for _ in range(n_talkers):
        clip = pool[int(rng.integers(len(pool)))]
        start = int(rng.integers(clip.size))
        talk = _loop_with_crossfade(clip, start, n, xfade=xfade_samples)
        far = _position_at(rng, room, mic, 2.0, max(farthest, 2.2))
        wet = convolve_reverb(talk, shoebox_rir(rng, room, far, mic, rt60_s, fs, position_jitter_m=0.0))
        wet_rms = _rms(wet)
        if wet_rms > 0.0:
            voices += wet.astype(np.float64) * (10.0 ** (rng.uniform(-3.0, 3.0) / 20.0) / wet_rms)
    voices_rms = _rms(voices)
    if voices_rms <= 0.0:
        raise ValueError("the babble voices are silent over the length of target_speech")

    rumble = sosfilt(butter(2, 180.0, btype="lowpass", fs=fs, output="sos"), pink_noise(rng, n).astype(np.float64))
    rumble_rms = _rms(rumble)
    room_noise = voices + (rumble * (voices_rms * 10.0 ** (-12.0 / 20.0) / rumble_rms) if rumble_rms > 0.0 else 0.0)
    for _ in range(int(rng.poisson(clink_rate_hz * n / fs))):
        clink = dish_clink_burst(rng, fs).astype(np.float64) * (voices_rms * 10.0 ** (rng.uniform(12.0, 20.0) / 20.0))
        at = int(rng.integers(n))
        stop = min(n, at + clink.size)
        room_noise[at:stop] += clink[: stop - at]

    room_noise *= speech_rms / (_rms(room_noise) * 10.0 ** (snr_db / 20.0))
    speech64 = speech.astype(np.float64)
    peak = float(np.max(np.abs(speech64 + room_noise)))
    if peak > _PEAK_CEILING:
        speech64 *= _PEAK_CEILING / peak
        room_noise *= _PEAK_CEILING / peak
    mix = (speech64 + room_noise).astype(np.float32)
    if return_components:
        return mix, speech64.astype(np.float32), room_noise.astype(np.float32)
    return mix


def active_span(x: np.ndarray, fs: int = RATE, *, rel_threshold: float = 0.05) -> tuple[int, int]:
    """[first, last) samples of the 10 ms frames of `x` whose RMS reaches `rel_threshold` of the loudest frame's."""
    arr = _mono(x, "active_span")
    frame = max(1, fs // 100)
    frames = arr.size // frame
    if frames == 0:
        return 0, arr.size
    level = np.sqrt(np.mean(np.square(arr[: frames * frame].reshape(frames, frame), dtype=np.float64), axis=1))
    if float(level.max()) <= 0.0:
        return 0, arr.size
    loud = np.flatnonzero(level >= rel_threshold * float(level.max()))
    return int(loud[0]) * frame, min(arr.size, (int(loud[-1]) + 1) * frame)


def random_boundary_crop(
    rng: np.random.Generator,
    x: np.ndarray,
    max_onset_ms: float = 160,
    max_tail_ms: float = 160,
    fs: int = RATE,
) -> np.ndarray:
    """`x` cut as tightly as a live window or a piece of a long recording is: hard, and near its speech.

    The cut at the front falls uniformly within `max_onset_ms` of where the speech starts (`active_span`), before
    it or in it, and the cut at the back within `max_tail_ms` of where it ends: the clip keeps at most that much
    lead-in and tail, or loses at most that much of its first and last sound. No fade is applied; an encoder
    window that starts on a cold beginning-of-sequence state in the middle of a syllable is the case to cover.
    The cuts never leave less than half of the speech.
    """
    arr = _mono(x, "random_boundary_crop")
    if not (math.isfinite(max_onset_ms) and max_onset_ms >= 0.0 and math.isfinite(max_tail_ms) and max_tail_ms >= 0.0):
        raise ValueError(f"max_onset_ms and max_tail_ms must be finite and >= 0, got {max_onset_ms}, {max_tail_ms}")
    first, last = active_span(arr, fs)
    quarter = (last - first) // 4
    onset = min(int(max_onset_ms * fs / 1000.0), quarter)
    tail = min(int(max_tail_ms * fs / 1000.0), quarter)
    start = first + int(rng.integers(-int(max_onset_ms * fs / 1000.0), onset + 1))
    stop = last + int(rng.integers(-tail, int(max_tail_ms * fs / 1000.0) + 1))
    start = max(0, start)
    stop = min(arr.size, stop)
    return arr[start:stop].copy()


def condition_for_index(idx: int) -> AcousticCondition:
    """The condition of clip `idx` of a corpus: `CONDITION_CYCLE` in order."""
    if idx < 0:
        raise ValueError(f"idx must be >= 0, got {idx}")
    return CONDITION_CYCLE[idx % len(CONDITION_CYCLE)]


def apply_condition_pair(
    rng: np.random.Generator,
    x: np.ndarray,
    condition: AcousticCondition,
    babble_pool: Sequence[np.ndarray] = (),
    fs: int = RATE,
) -> tuple[np.ndarray, np.ndarray]:
    """(`disturbed_student`, `aligned_clean_teacher`) of identical length under `condition`.

    For denoising self-distillation, the student observes `disturbed_student` (cafe babble + dish clinks,
    reverberation, quiet band-limited audio, or tight boundary crops in a cafe), while the teacher observes
    `aligned_clean_teacher` at the exact same sample length and zero direct-path delay so the student learns
    noise-invariant representations rather than mimicking babble-corrupted teacher hidden states.
    """
    clip = _mono(x, "apply_condition")
    clean_ref = clip
    match AcousticCondition(condition):
        case AcousticCondition.CLEAN:
            pad = 0.002 * pink_noise(rng, int(0.25 * fs))
            zeros = np.zeros_like(pad, dtype=np.float32)
            out = np.concatenate([pad, clip, pad])
            clean_ref = np.concatenate([zeros, clip, zeros])
        case AcousticCondition.CAFE_BABBLE:
            out = cafe_babble_mix(rng, clip, babble_pool, snr_db=float(rng.uniform(*CAFE_SNR_DB_RANGE)), fs=fs)
        case AcousticCondition.SHOEBOX_REVERB:
            room = np.array([6.5, 5.2, 3.1]) * rng.uniform(0.7, 1.3, size=3)
            mic = np.array([0.5 * room[0], 0.5 * room[1], 1.2])
            src = _position_at(rng, room, mic, 0.5, min(2.5, 0.5 * float(min(room[0], room[1])) - 0.4))
            rir = shoebox_rir(rng, room, src, mic, float(rng.uniform(*REVERB_RT60_S_RANGE)), fs, position_jitter_m=0.0)
            wet = convolve_reverb(clip, rir)
            wet_rms = _rms(wet)
            if wet_rms <= 0.0:
                raise ValueError("apply_condition: a silent clip has no reverberation to level")
            out = wet * np.float32(_rms(clip) / wet_rms)
        case AcousticCondition.QUIET_BANDLIMITED:
            sos = butter(2, [180.0, 5500.0], btype="bandpass", fs=fs, output="sos")
            out = sosfilt(sos, clip.astype(np.float64)) * 0.35
        case AcousticCondition.BOUNDARY_CROP:
            cropped = random_boundary_crop(rng, clip, fs=fs)
            clean_ref = cropped
            in_cafe = bool(rng.integers(2))
            if in_cafe and len(babble_pool) > 0:
                out = cafe_babble_mix(rng, cropped, babble_pool, snr_db=float(rng.uniform(*CAFE_SNR_DB_RANGE)), fs=fs)
            else:
                out = cropped
    out64 = np.asarray(out, dtype=np.float64)
    ref64 = np.asarray(clean_ref, dtype=np.float64)
    ceiling_f32 = float(np.float32(_PEAK_CEILING))
    peak = max(float(np.max(np.abs(out64))), float(np.max(np.abs(ref64))))
    if peak > ceiling_f32:
        scale = ceiling_f32 / peak
        out64 = out64 * scale
        ref64 = ref64 * scale
    student = out64.astype(np.float32)
    teacher = ref64.astype(np.float32)
    return student, teacher


def apply_condition(
    rng: np.random.Generator,
    x: np.ndarray,
    condition: AcousticCondition,
    babble_pool: Sequence[np.ndarray] = (),
    fs: int = RATE,
) -> np.ndarray:
    """`x` under `condition`, as float32 within [-0.98, 0.98]."""
    student, _ = apply_condition_pair(rng, x, condition, babble_pool, fs)
    return student


def multi_condition_pairs(
    rng: np.random.Generator,
    clips: Sequence[np.ndarray],
    *,
    stride: int = 1,
    fs: int = RATE,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """(`disturbed_student`, `aligned_clean_teacher`) pair for every `stride`-th clip across non-clean conditions."""
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if len(clips) < 2:
        raise ValueError(f"multi-condition copies need at least 2 clips for the babble pool, got {len(clips)}")
    conditions = [c for c in CONDITION_CYCLE if c is not AcousticCondition.CLEAN]
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for k, idx in enumerate(range(0, len(clips), stride)):
        pool = [clip for j, clip in enumerate(clips) if j != idx]
        pairs.append(apply_condition_pair(rng, clips[idx], conditions[k % len(conditions)], pool, fs))
    return pairs


def multi_condition_copies(
    rng: np.random.Generator,
    clips: Sequence[np.ndarray],
    *,
    stride: int = 1,
    fs: int = RATE,
) -> list[np.ndarray]:
    """One copy of every `stride`-th clip under a condition other than CLEAN, the other clips being its cafe."""
    return [student for student, _ in multi_condition_pairs(rng, clips, stride=stride, fs=fs)]


LIVE_LEFT_FADE_MS = 15.0
LIVE_RIGHT_FADE_MS = 25.0
LIVE_PAD_SIL_MS = 240.0


def apply_mems_mic_profile(
    rng: np.random.Generator,
    x: np.ndarray,
    *,
    fs: int = RATE,
) -> np.ndarray:
    """Simulates MacBook / iPhone MEMS microphone frequency response (HPF roll-off + 4.5 kHz presence peak)."""
    from scipy.signal import butter, iirpeak, sosfilt

    arr = _mono(x, "apply_mems_mic_profile")
    if fs <= 0:
        raise ValueError(f"fs must be > 0, got {fs}")
    hp_hz = float(rng.uniform(85.0, 135.0))
    sos_hp = butter(2, hp_hz / (0.5 * fs), btype="highpass", output="sos")
    y = sosfilt(sos_hp, arr).astype(np.float32)
    peak_hz = min(float(rng.uniform(3600.0, 5200.0)), 0.44 * fs)
    b_pk, a_pk = iirpeak(peak_hz / (0.5 * fs), Q=float(rng.uniform(1.8, 3.2)))
    gain = float(rng.uniform(0.18, 0.42))
    from scipy.signal import lfilter

    resonant = lfilter(b_pk, a_pk, y).astype(np.float32)
    mixed = y + gain * resonant
    in_rms = float(np.sqrt(np.mean(arr * arr) + 1e-12))
    out_rms = float(np.sqrt(np.mean(mixed * mixed) + 1e-12))
    if out_rms > 1e-9:
        mixed = mixed * (in_rms / out_rms)
    return np.clip(mixed, -_PEAK_CEILING, _PEAK_CEILING).astype(np.float32)


def conditioned_live_window(
    x: np.ndarray,
    *,
    offset_nonzero: bool = False,
    fs: int = RATE,
) -> np.ndarray:
    """Exact Python replica of C++ LiveStream::conditioned_window (left/right cosine taper + 240 ms zero pad)."""
    arr = _mono(x, "conditioned_live_window").copy()
    if fs <= 0:
        raise ValueError(f"fs must be > 0, got {fs}")
    n = arr.size
    if offset_nonzero:
        n_in = min(n, int(round(LIVE_LEFT_FADE_MS * fs / 1000.0)))
        if n_in > 0:
            idx = np.arange(n_in, dtype=np.float32)
            fade_in = 0.5 * (1.0 - np.cos(np.pi * (idx + 0.5) / float(n_in)))
            arr[:n_in] *= fade_in.astype(np.float32)
    n_out = min(n, int(round(LIVE_RIGHT_FADE_MS * fs / 1000.0)))
    if n_out > 0:
        idx = np.arange(n_out, dtype=np.float32)
        fade_out = 0.5 * (1.0 + np.cos(np.pi * (idx + 0.5) / float(n_out)))
        arr[n - n_out :] *= fade_out.astype(np.float32)
    pad_sil = int(round(LIVE_PAD_SIL_MS * fs / 1000.0))
    return np.concatenate([arr, np.zeros(pad_sil, dtype=np.float32)]).astype(np.float32)


def live_frontier_condition_pair(
    rng: np.random.Generator,
    x: np.ndarray,
    babble_pool: Sequence[np.ndarray] = (),
    *,
    fs: int = RATE,
) -> tuple[np.ndarray, np.ndarray, int]:
    """(student_live_window, full_clean_teacher, valid_prefix_samples) for causal lookahead distillation.

    Truncates `x` at a random active-speech frontier L (at least 0.64 s = 8 FastConformer frames), applies
    optional cafe babble and exact LiveStream::conditioned_window (25 ms cosine fade-out + 240 ms silence pad)
    for the student, while keeping the full un-truncated clean utterance `x` for the teacher so prefix frames
    [0 .. floor(L / 1280)) learn to anticipate missing right-hand future context.
    """
    clip = _mono(x, "live_frontier_condition_pair")
    min_crop = min(clip.size, max(int(0.64 * fs), 1280))
    first, last = active_span(clip, fs)
    lo = max(min_crop, min(clip.size, first + max((last - first) // 3, 1)))
    hi = max(lo, min(clip.size, last))
    crop_len = int(rng.integers(lo, hi + 1)) if hi > lo else lo
    prefix = clip[:crop_len].copy()
    if len(babble_pool) > 0 and bool(rng.integers(2)):
        prefix = cafe_babble_mix(
            rng, prefix, babble_pool, snr_db=float(rng.uniform(*CAFE_SNR_DB_RANGE)), fs=fs
        )
    student = np.clip(conditioned_live_window(prefix, fs=fs), -_PEAK_CEILING, _PEAK_CEILING).astype(np.float32)
    teacher = np.clip(clip, -_PEAK_CEILING, _PEAK_CEILING).astype(np.float32)
    return student, teacher, crop_len


def live_frontier_pairs(
    rng: np.random.Generator,
    clips: Sequence[np.ndarray],
    *,
    stride: int = 2,
    fs: int = RATE,
) -> list[tuple[np.ndarray, np.ndarray, int]]:
    """Generates (student_live_window, full_clean_teacher, valid_samples) for every stride-th clip."""
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if not clips:
        return []
    pairs: list[tuple[np.ndarray, np.ndarray, int]] = []
    for idx in range(0, len(clips), stride):
        pool = [clip for j, clip in enumerate(clips) if j != idx] if len(clips) >= 2 else []
        pairs.append(live_frontier_condition_pair(rng, clips[idx], pool, fs=fs))
    return pairs


__all__ = [
    "CAFE_SNR_DB_RANGE",
    "CONDITION_CYCLE",
    "EYRING_K",
    "REVERB_RT60_S_RANGE",
    "SPEED_OF_SOUND_M_S",
    "AcousticCondition",
    "active_span",
    "apply_condition",
    "apply_condition_pair",
    "apply_mems_mic_profile",
    "cafe_babble_mix",
    "condition_for_index",
    "convolve_reverb",
    "direct_path_sample",
    "dish_clink_burst",
    "LIVE_LEFT_FADE_MS",
    "LIVE_PAD_SIL_MS",
    "LIVE_RIGHT_FADE_MS",
    "conditioned_live_window",
    "eyring_reflection",
    "live_frontier_condition_pair",
    "live_frontier_pairs",
    "make_breath",
    "make_click",
    "make_nasal_murmur",
    "measure_rt60",
    "multi_condition_copies",
    "multi_condition_pairs",
    "random_boundary_crop",
    "shoebox_rir",
    "trim_edges",
]


def trim_edges(x: np.ndarray, thresh: float = 0.005, pad_s: float = 0.08) -> np.ndarray:
    """Trims leading and trailing silence beyond ``pad_s`` around active peaks."""
    idx = np.where(np.abs(x) > thresh)[0]
    if len(idx) == 0:
        return x.copy()
    pad = int(pad_s * RATE)
    lo = max(0, int(idx[0]) - pad)
    hi = min(len(x), int(idx[-1]) + pad)
    return x[lo:hi].copy()


def make_breath(rng: np.random.Generator, dur_s: float = 0.24, rms: float = 0.032) -> np.ndarray:
    """Synthesizes a 140-900 Hz bandpass-filtered inhalation burst."""
    n = max(int(round(dur_s * RATE)), 16)
    p = pink_noise(rng, n)
    sos = butter(3, [140.0, 900.0], btype="bandpass", fs=RATE, output="sos")
    b = sosfilt(sos, p).astype(np.float64)
    env = np.maximum(np.sin(np.pi * np.arange(n, dtype=np.float64) / max(n - 1, 1)), 0.0) ** 1.4
    b *= env
    cur = float(np.sqrt(np.mean(b**2) + 1e-12))
    return (b * (rms / cur)).astype(np.float32)


def make_nasal_murmur(dur_s: float = 0.26, f0: float = 145.0, rms: float = 0.028) -> np.ndarray:
    """Synthesizes a harmonic low-frequency nasal murmur non-speech disturbance."""
    n = max(int(round(dur_s * RATE)), 16)
    t = np.arange(n, dtype=np.float64) / RATE
    sig = sum((1.0 / (k**1.4)) * np.sin(2.0 * math.pi * k * f0 * t) for k in range(1, 7))
    sos = butter(2, [100.0, 500.0], btype="bandpass", fs=RATE, output="sos")
    m = sosfilt(sos, sig)
    m *= np.sin(np.pi * np.arange(n, dtype=np.float64) / max(n - 1, 1))
    cur = float(np.sqrt(np.mean(m**2) + 1e-12))
    return (m * (rms / cur)).astype(np.float32)


def make_click(rng: np.random.Generator, dur_s: float = 0.015, peak: float = 0.06) -> np.ndarray:
    """Synthesizes a brief decaying broadband mouth/microphone click transient."""
    n = max(int(round(dur_s * RATE)), 8)
    t = np.arange(n, dtype=np.float64) / RATE
    c = rng.standard_normal(n) * np.exp(-t / 0.003)
    c *= peak / max(float(np.max(np.abs(c))), 1e-6)
    return c.astype(np.float32)
