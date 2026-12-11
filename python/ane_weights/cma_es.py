"""(mu/mu_w, lambda)-CMA-ES and a derivative-free calibration objective for the Parakeet TDT decoder head.

The optimizer follows Hansen, "The CMA Evolution Strategy: A Tutorial" (2016): weighted recombination,
cumulative step-size adaptation on the isotropic path p_sigma, and rank-one (p_c) plus rank-mu covariance
updates. Greedy decoding makes word agreement a piecewise-constant function of the head parameters, so there
is no gradient to follow; CMA-ES only ranks candidates, which is all such an objective can give.

Per generation the optimizer costs O(lambda * d^2) for sampling and O(d^3) for the eigendecomposition
(d <= 32 here, so it is refreshed every generation) and holds O(d^2) state; the objective dominates.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ane_weights.calibration import (
    CalibrationSet,
    CalibScore,
    TdtHead,
    build_calibration_set,
    load_manifest_clips,
    load_nonspeech_clips,
    score_head_variants,
    strictly_better,
)
from ane_weights.policy import LnGuard
from ane_weights.types import BLANK_ID, DURATIONS, OUTPUTS, VOCAB, StopReason

MAX_HEAD_DIM = 32
# Loss added per token decoded on a non-speech clip: more than any attainable word-error gain.
NONSPEECH_TOKEN_PENALTY = 10.0
_MAX_CONDITION = 1e14
# Default box of the head-refinement offsets on joint_net.2.bias, in logits. An unbounded search moved <blank>
# by +1.27, which delayed streaming commits by 63 ms and dropped number tokens: the head may be nudged, not
# re-biased. <blank> gets the tightest bound: 0.15 logits is at most exp(0.15) = 1.16x in blank-vs-token odds, so
# a refinement cannot buy silence on non-speech with a slower or missed onset on quiet speech (0.40 allowed 1.49x).
DEFAULT_MAX_ABS_BLANK = 0.15
DEFAULT_MAX_ABS_DURATION = 0.35
DEFAULT_MAX_ABS_TOKEN = 0.75


class CmaEs:
    """Ask/tell (mu/mu_w, lambda)-CMA-ES minimizer over R^d with default strategy parameters."""

    def __init__(
        self,
        x0: Sequence[float] | np.ndarray,
        sigma0: float,
        *,
        popsize: int | None = None,
        seed: int = 0,
    ) -> None:
        mean = np.array(x0, dtype=np.float64).reshape(-1)
        d = mean.size
        if d < 1 or not np.all(np.isfinite(mean)):
            raise ValueError("x0 must be a non-empty finite vector")
        if not (math.isfinite(sigma0) and sigma0 > 0.0):
            raise ValueError(f"sigma0 must be finite and > 0, got {sigma0}")
        lam = 4 + int(3.0 * math.log(d)) if popsize is None else int(popsize)
        if lam < 4:
            raise ValueError(f"popsize must be >= 4, got {lam}")
        mu = lam // 2
        raw = math.log((lam + 1) / 2.0) - np.log(np.arange(1, mu + 1, dtype=np.float64))
        self.weights = raw / raw.sum()
        self.mu_eff = 1.0 / float(np.sum(self.weights**2))
        self.dim = d
        self.popsize = lam
        self.mu = mu

        mu_eff = self.mu_eff
        self.c_sigma = (mu_eff + 2.0) / (d + mu_eff + 5.0)
        self.d_sigma = 1.0 + 2.0 * max(0.0, math.sqrt((mu_eff - 1.0) / (d + 1.0)) - 1.0) + self.c_sigma
        self.c_c = (4.0 + mu_eff / d) / (d + 4.0 + 2.0 * mu_eff / d)
        self.c_1 = 2.0 / ((d + 1.3) ** 2 + mu_eff)
        self.c_mu = min(1.0 - self.c_1, 2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((d + 2.0) ** 2 + mu_eff))
        self.chi_d = math.sqrt(d) * (1.0 - 1.0 / (4.0 * d) + 1.0 / (21.0 * d * d))

        self.mean = mean
        self.sigma = float(sigma0)
        self.cov = np.eye(d)
        self.p_sigma = np.zeros(d)
        self.p_c = np.zeros(d)
        self.generation = 0
        self._rng = np.random.default_rng(seed)
        self._eig_basis = np.eye(d)  # B: columns are eigenvectors of C
        self._eig_scale = np.ones(d)  # D: square roots of its eigenvalues
        self._pending: np.ndarray | None = None  # y = B D z of the population handed out by ask()

    @property
    def condition_number(self) -> float:
        return float((self._eig_scale.max() / self._eig_scale.min()) ** 2)

    def ask(self) -> np.ndarray:
        """Samples lambda candidates x_k = m + sigma * B D z_k, z_k ~ N(0, I); returns [lambda, d]."""
        z = self._rng.standard_normal((self.popsize, self.dim))
        self._pending = (z * self._eig_scale) @ self._eig_basis.T
        return self.mean + self.sigma * self._pending

    def tell(self, fitness: Sequence[float] | np.ndarray) -> None:
        """Updates mean, paths, covariance and step size from the fitness of the last `ask` population."""
        if self._pending is None:
            raise RuntimeError("tell() called without a preceding ask()")
        fit = np.asarray(fitness, dtype=np.float64).reshape(-1)
        if fit.shape != (self.popsize,):
            raise ValueError(f"expected {self.popsize} fitness values, got {fit.shape}")
        if np.any(np.isnan(fit)):
            raise ValueError("fitness contains NaN")
        d = self.dim
        # Stable sort: ties keep sampling order, so a plateau cannot bias the search by index arithmetic.
        order = np.argsort(fit, kind="stable")[: self.mu]
        y_sel = self._pending[order]
        self._pending = None
        y_w = self.weights @ y_sel
        self.mean = self.mean + self.sigma * y_w

        # C^{-1/2} y_w = B D^{-1} B^T y_w
        inv_sqrt_y = self._eig_basis @ ((self._eig_basis.T @ y_w) / self._eig_scale)
        self.p_sigma = (1.0 - self.c_sigma) * self.p_sigma + math.sqrt(
            self.c_sigma * (2.0 - self.c_sigma) * self.mu_eff
        ) * inv_sqrt_y
        self.generation += 1
        p_sigma_norm = float(np.linalg.norm(self.p_sigma))
        decay = math.sqrt(1.0 - (1.0 - self.c_sigma) ** (2 * self.generation))
        h_sigma = 1.0 if p_sigma_norm / decay < (1.4 + 2.0 / (d + 1.0)) * self.chi_d else 0.0

        self.p_c = (1.0 - self.c_c) * self.p_c + h_sigma * math.sqrt(self.c_c * (2.0 - self.c_c) * self.mu_eff) * y_w
        rank_one = np.outer(self.p_c, self.p_c) + (1.0 - h_sigma) * self.c_c * (2.0 - self.c_c) * self.cov
        rank_mu = (y_sel.T * self.weights) @ y_sel
        self.cov = (1.0 - self.c_1 - self.c_mu) * self.cov + self.c_1 * rank_one + self.c_mu * rank_mu
        self.sigma *= math.exp((self.c_sigma / self.d_sigma) * (p_sigma_norm / self.chi_d - 1.0))

        # Rounding breaks symmetry and can push tiny eigenvalues negative: symmetrize, then clamp to a
        # positive floor relative to the largest eigenvalue so C stays positive definite.
        self.cov = 0.5 * (self.cov + self.cov.T)
        eigvals, eigvecs = np.linalg.eigh(self.cov)
        floor = max(float(eigvals[-1]), np.finfo(np.float64).tiny) / _MAX_CONDITION
        eigvals = np.maximum(eigvals, floor)
        self.cov = (eigvecs * eigvals) @ eigvecs.T
        self._eig_basis = eigvecs
        self._eig_scale = np.sqrt(eigvals)


@dataclass(frozen=True)
class CmaResult:
    """Best point evaluated by `minimize`, with the reason the run ended."""

    x_best: np.ndarray
    f_best: float
    evaluations: int
    generations: int
    stop_reason: StopReason
    sigma: float
    history: tuple[float, ...]  # best fitness seen so far after each generation


def minimize(
    f_batch: Callable[[np.ndarray], Sequence[float] | np.ndarray],
    x0: Sequence[float] | np.ndarray,
    sigma0: float,
    *,
    max_evals: int,
    lower: Sequence[float] | np.ndarray | None = None,
    upper: Sequence[float] | np.ndarray | None = None,
    popsize: int | None = None,
    seed: int = 0,
    f_target: float | None = None,
    tol_fun: float = 1e-12,
    tol_x: float = 1e-12,
) -> CmaResult:
    """Minimizes `f_batch` ([lambda, d] -> lambda fitness values) with CMA-ES.

    Box bounds are handled by projection: f is evaluated at clip(x, lower, upper) and the squared distance of
    x to the box is added, so the reported `x_best` is always feasible and the search is pushed back inside.
    +Inf fitness marks an infeasible candidate and only costs it its rank. Stops on `f_target`, on a
    best-fitness range below `tol_fun` over the last 10 + ceil(30 d / lambda) generations, on
    sigma * max sqrt(C_ii) < tol_x, on a covariance condition number of 1e14, or at `max_evals`.
    """
    es = CmaEs(x0, sigma0, popsize=popsize, seed=seed)
    d = es.dim
    lo = np.full(d, -np.inf) if lower is None else np.asarray(lower, dtype=np.float64).reshape(-1)
    hi = np.full(d, np.inf) if upper is None else np.asarray(upper, dtype=np.float64).reshape(-1)
    if lo.shape != (d,) or hi.shape != (d,) or np.any(np.isnan(lo)) or np.any(np.isnan(hi)) or np.any(lo > hi):
        raise ValueError("lower/upper must have one non-NaN entry per dimension with lower <= upper")
    if max_evals < es.popsize:
        raise ValueError(f"max_evals must allow one generation of {es.popsize} evaluations, got {max_evals}")

    x_best = np.clip(es.mean, lo, hi)
    f_best = math.inf
    history: list[float] = []
    gen_best: list[float] = []
    window = 10 + math.ceil(30.0 * d / es.popsize)
    evaluations = 0
    stop = StopReason.MAX_EVALS
    while evaluations + es.popsize <= max_evals:
        xs = es.ask()
        feasible = np.clip(xs, lo, hi)
        raw = np.asarray(f_batch(feasible), dtype=np.float64).reshape(-1)
        if raw.shape != (es.popsize,):
            raise ValueError(f"f_batch returned {raw.shape}, expected ({es.popsize},)")
        evaluations += es.popsize
        best_k = int(np.argmin(raw))
        if raw[best_k] < f_best:
            f_best = float(raw[best_k])
            x_best = feasible[best_k].copy()
        es.tell(raw + np.sum((xs - feasible) ** 2, axis=1))
        history.append(f_best)
        gen_best.append(float(raw[best_k]))

        if f_target is not None and f_best <= f_target:
            stop = StopReason.F_TARGET
            break
        if len(gen_best) >= window and max(gen_best[-window:]) - min(gen_best[-window:]) < tol_fun:
            stop = StopReason.TOL_FUN
            break
        if es.sigma * math.sqrt(float(np.max(np.diag(es.cov)))) < tol_x:
            stop = StopReason.TOL_X
            break
        if es.condition_number >= _MAX_CONDITION:
            stop = StopReason.CONDITION
            break
    return CmaResult(
        x_best=x_best,
        f_best=f_best,
        evaluations=evaluations,
        generations=es.generation,
        stop_reason=stop,
        sigma=es.sigma,
        history=tuple(history),
    )


@dataclass(frozen=True)
class HeadParamSpace:
    """Layout of the head-refinement vector x (d = 8 + len(token_ids) <= 32).

    x = [log s_enc, log s_pred, d_blank, d_dur[0..4], d_tok[0..K-1]]: log-scales of joint.enc and joint.pred
    (weight and bias together) and additive offsets on joint_net.2.bias for <blank>, the five duration bins
    and K chosen vocabulary tokens. x = 0 is the unmodified head. Every coordinate lives in the symmetric box
    |x_i| <= `upper`_i: `max_log_scale` for the two log-scales, `max_abs_blank`, `max_abs_duration` and
    `max_abs_token` for the bias offsets. `refine_head` only ever evaluates and returns points of that box.

    Residual-stream layer scales are deliberately not part of the space: under the residual gauge they are
    function-invariant directions, so the objective is flat along them.
    """

    token_ids: tuple[int, ...] = ()
    max_log_scale: float = 0.25
    max_abs_blank: float = DEFAULT_MAX_ABS_BLANK
    max_abs_duration: float = DEFAULT_MAX_ABS_DURATION
    max_abs_token: float = DEFAULT_MAX_ABS_TOKEN

    def __post_init__(self) -> None:
        if len(set(self.token_ids)) != len(self.token_ids):
            raise ValueError("token_ids must be unique")
        if any(not 0 <= t < VOCAB for t in self.token_ids):
            raise ValueError(f"token_ids must be vocabulary ids in [0, {VOCAB})")
        if self.dim > MAX_HEAD_DIM:
            raise ValueError(f"head space has {self.dim} dimensions, limit is {MAX_HEAD_DIM}")
        bounds = (self.max_log_scale, self.max_abs_blank, self.max_abs_duration, self.max_abs_token)
        if not all(math.isfinite(b) and b > 0.0 for b in bounds):
            raise ValueError(f"bounds must be finite and > 0, got {bounds}")

    @property
    def dim(self) -> int:
        return 3 + len(DURATIONS) + len(self.token_ids)

    @property
    def bias_index(self) -> np.ndarray:
        """Indices into joint_net.2.bias moved by x[2:]."""
        dur = [VOCAB + 1 + k for k in range(len(DURATIONS))]
        return np.array([BLANK_ID, *dur, *self.token_ids], dtype=np.int64)

    @property
    def upper(self) -> np.ndarray:
        """Per-coordinate bound of |x|, in the layout of x."""
        return np.concatenate(
            [
                np.full(2, self.max_log_scale),
                np.full(1, self.max_abs_blank),
                np.full(len(DURATIONS), self.max_abs_duration),
                np.full(len(self.token_ids), self.max_abs_token),
            ]
        )

    @property
    def sigma_scale(self) -> np.ndarray:
        """Per-coordinate step: one sigma moves every coordinate by the same fraction of its bound."""
        upper = self.upper
        return upper / upper.max()

    def unpack(self, xs: np.ndarray, base_bias: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """[V, d] candidates -> (enc_scale [V], pred_scale [V], out_bias [V, OUTPUTS]) for `decode_rows`."""
        x = np.asarray(xs, dtype=np.float64).reshape(-1, self.dim)
        out_bias = np.repeat(np.asarray(base_bias, dtype=np.float32).reshape(1, OUTPUTS), x.shape[0], axis=0)
        out_bias[:, self.bias_index] += x[:, 2:].astype(np.float32)
        return np.exp(x[:, 0]).astype(np.float32), np.exp(x[:, 1]).astype(np.float32), out_bias

    def apply(self, weights: dict[str, np.ndarray], x: np.ndarray) -> dict[str, np.ndarray]:
        """Folds x into a checkpoint: a shallow copy of `weights` with the five head tensors replaced."""
        enc_scale, pred_scale, out_bias = self.unpack(x, weights["joint.joint_net.2.bias"])
        out = dict(weights)
        for key, scale in (("joint.enc", enc_scale[0]), ("joint.pred", pred_scale[0])):
            for part in ("weight", "bias"):
                arr = weights[f"{key}.{part}"]
                out[f"{key}.{part}"] = (arr.astype(np.float64) * float(scale)).astype(arr.dtype)
        bias = weights["joint.joint_net.2.bias"]
        out["joint.joint_net.2.bias"] = out_bias[0].astype(bias.dtype)
        return out


def head_objective(
    space: HeadParamSpace,
    head: TdtHead,
    pieces: list[str],
    calib: CalibrationSet,
    *,
    ridge: float = 1e-3,
) -> Callable[[np.ndarray], np.ndarray]:
    """f(x) = selection loss + NONSPEECH_TOKEN_PENALTY * non-speech tokens + ridge * mean((x / upper)^2).

    The selection loss (`CalibScore.selection_loss`) charges a deletion 1.25 word errors, so going quiet is
    never the cheap way out. The ridge term orders candidates inside a plateau of equal transcripts towards
    the unmodified head. x is evaluated as given: keeping it inside `space.upper` is the caller's box
    (`refine_head` projects onto it through `minimize`).
    """

    def f_batch(xs: np.ndarray) -> np.ndarray:
        enc_scale, pred_scale, out_bias = space.unpack(xs, head.out_b)
        scores = score_head_variants(
            head, pieces, calib, enc_scale=enc_scale, pred_scale=pred_scale, out_bias=out_bias
        )
        reg = ridge * np.mean((np.asarray(xs, dtype=np.float64) / space.upper) ** 2, axis=1)
        return np.array([s.selection_loss + NONSPEECH_TOKEN_PENALTY * s.nonspeech_tokens for s in scores]) + reg

    return f_batch


@dataclass(frozen=True)
class HeadRefinement:
    """Outcome of `refine_head`: `x` is all zeros and `committed` False when validation did not improve."""

    x: np.ndarray
    committed: bool
    fit_before: CalibScore
    fit_after: CalibScore
    val_before: CalibScore
    val_after: CalibScore
    cma: CmaResult

    def to_dict(self, space: HeadParamSpace, pieces: list[str]) -> dict[str, Any]:
        names = ["log_s_enc", "log_s_pred", "blank", *(f"duration:{d}" for d in DURATIONS)]
        names += [f"token:{pieces[t]}" for t in space.token_ids]
        return {
            "committed": self.committed,
            "x": {n: round(float(v), 6) for n, v in zip(names, self.x, strict=True)},
            "max_abs_x": {n: float(v) for n, v in zip(names, space.upper, strict=True)},
            "fit_before": self.fit_before.to_dict(),
            "fit_after": self.fit_after.to_dict(),
            "val_before": self.val_before.to_dict(),
            "val_after": self.val_after.to_dict(),
            "cma": {
                "f_best": self.cma.f_best,
                "evaluations": self.cma.evaluations,
                "generations": self.cma.generations,
                "stop_reason": self.cma.stop_reason.value,
                "sigma": self.cma.sigma,
            },
        }


def refine_head(
    space: HeadParamSpace,
    head: TdtHead,
    pieces: list[str],
    fit: CalibrationSet,
    val: CalibrationSet,
    *,
    max_evals: int = 600,
    sigma0: float = 0.3,
    seed: int = 0,
) -> HeadRefinement:
    """CMA-ES on `fit` inside the box of `space`, committed only if the best point holds up on the disjoint `val`.

    Commit rule: `strictly_better` on both `fit` and `val`, and on `val` no non-speech token at all and no
    higher normalized WER (a punctuation gain must not be paid for with words).
    """
    scale = space.sigma_scale
    objective = head_objective(space, head, pieces, fit)
    result = minimize(
        lambda z: objective(z * scale),
        np.zeros(space.dim),
        sigma0,
        max_evals=max_evals,
        lower=-space.upper / scale,
        upper=space.upper / scale,
        seed=seed,
    )
    x_best = result.x_best * scale
    zero = np.zeros((1, space.dim))

    def scores(calib: CalibrationSet) -> tuple[CalibScore, CalibScore]:
        both = np.concatenate([zero, x_best[None, :]], axis=0)
        enc_scale, pred_scale, out_bias = space.unpack(both, head.out_b)
        before, after = score_head_variants(
            head, pieces, calib, enc_scale=enc_scale, pred_scale=pred_scale, out_bias=out_bias
        )
        return before, after

    fit_before, fit_after = scores(fit)
    val_before, val_after = scores(val)
    committed = (
        strictly_better(val_after, val_before)
        and strictly_better(fit_after, fit_before)
        and val_after.nonspeech_tokens == 0
        and val_after.norm_wer_pct <= val_before.norm_wer_pct
    )
    return HeadRefinement(
        x=x_best if committed else np.zeros(space.dim),
        committed=committed,
        fit_before=fit_before,
        fit_after=fit_after,
        val_before=val_before,
        val_after=val_after,
        cma=result,
    )


CLI_DESCRIPTION = "CMA-ES refinement of the Parakeet TDT decoder head"


def add_cma_es_arguments(ap: argparse.ArgumentParser) -> None:
    """Arguments of `ane-weights cma-es`."""
    ap.add_argument("--model", required=True, help="Source checkpoint directory (read-only)")
    ap.add_argument("--out", required=True, help="Output checkpoint directory")
    ap.add_argument("--manifest", required=True, help='Labelled clip manifest {"clips": [{"wav", "text"}]}')
    ap.add_argument("--start", type=int, default=0, help="Index of the first manifest clip to use")
    ap.add_argument("--n-fit", type=int, default=48, help="Clips the objective is evaluated on")
    ap.add_argument("--n-val", type=int, default=48, help="Disjoint clips that decide whether to commit")
    ap.add_argument("--max-evals", type=int, default=600)
    ap.add_argument("--sigma0", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--max-abs-blank",
        type=float,
        default=DEFAULT_MAX_ABS_BLANK,
        help=f"Bound of the <blank> bias offset in logits (default: {DEFAULT_MAX_ABS_BLANK})",
    )
    ap.add_argument(
        "--max-abs-duration",
        type=float,
        default=DEFAULT_MAX_ABS_DURATION,
        help=f"Bound of each duration-bin bias offset in logits (default: {DEFAULT_MAX_ABS_DURATION})",
    )
    ap.add_argument(
        "--max-abs-token",
        type=float,
        default=DEFAULT_MAX_ABS_TOKEN,
        help=f"Bound of each control-token bias offset in logits (default: {DEFAULT_MAX_ABS_TOKEN})",
    )
    ap.add_argument(
        "--interleave",
        action="store_true",
        help="Take fit and validation clips alternately from the manifest instead of as two consecutive blocks",
    )
    ap.add_argument(
        "--nonspeech-manifest",
        default=None,
        help="Manifest of clips that must decode to nothing (default: silence, faint noise and HVAC pink noise)",
    )
    ap.add_argument(
        "--ane-ln",
        default=None,
        choices=tuple(g.value for g in LnGuard),
        help="Encode with the exported graph's LayerNorm (FP16 eps, this guard policy) instead of the FP32 reference",
    )
    ap.add_argument("--json", default=None, help="Optional JSON report path")


def run_cma_es_args(args: argparse.Namespace) -> int:
    """Refines the decoder head as described by parsed `add_cma_es_arguments` arguments; returns the exit code."""
    from ane_weights.raw_weights import DEFAULT_CONTROL_PIECES, resolve_piece_ids
    from ane_weights.safetensors_io import (
        DERIVED_META_KEY,
        STAGE_META_KEY,
        derived_safetensors_metadata,
        link_companion_files,
        load_safetensors_numpy,
        load_vocab,
        read_safetensors_metadata,
        resolve_stock_safetensors_path,
        save_safetensors_numpy,
        sha256_file,
    )

    ane_ln = LnGuard(args.ane_ln) if args.ane_ln is not None else None

    src = Path(args.model).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()
    if out_dir == src:
        raise ValueError("Refusing to overwrite the source checkpoint directory")
    src_st = resolve_stock_safetensors_path(src)
    src_meta = read_safetensors_metadata(src_st)
    if src_meta.get(DERIVED_META_KEY) == "1":
        from ane_weights.pipeline import DirtySourceError

        raise DirtySourceError(
            f"{src_st} was already derived by ane_weights (stage={src_meta.get(STAGE_META_KEY, 'unknown')}); "
            "use `ane-weights pipeline` from the stock checkpoint instead"
        )
    src_sha256 = sha256_file(src_st)
    weights = load_safetensors_numpy(src_st)
    pieces = load_vocab(src)
    token_ids = tuple(resolve_piece_ids(pieces, DEFAULT_CONTROL_PIECES).values())[: MAX_HEAD_DIM - 8]
    space = HeadParamSpace(
        token_ids=token_ids,
        max_abs_blank=args.max_abs_blank,
        max_abs_duration=args.max_abs_duration,
        max_abs_token=args.max_abs_token,
    )
    nonspeech = load_nonspeech_clips(args.nonspeech_manifest)
    step = 2 if args.interleave else 1
    val_start = args.start + (1 if args.interleave else args.n_fit)
    fit = build_calibration_set(
        weights,
        load_manifest_clips(args.manifest, start=args.start, count=args.n_fit, step=step),
        nonspeech,
        ane_ln=ane_ln,
    )
    val = build_calibration_set(
        weights,
        load_manifest_clips(args.manifest, start=val_start, count=args.n_val, step=step),
        nonspeech,
        ane_ln=ane_ln,
    )
    outcome = refine_head(
        space, TdtHead.from_weights(weights), pieces, fit, val,
        max_evals=args.max_evals, sigma0=args.sigma0, seed=args.seed,
    )  # fmt: skip
    report = outcome.to_dict(space, pieces)
    print(
        f"[cma-es] committed={outcome.committed} evals={outcome.cma.evaluations} "
        f"stop={outcome.cma.stop_reason.value} "
        f"fit loss {outcome.fit_before.selection_loss:.5f}->{outcome.fit_after.selection_loss:.5f} "
        f"val loss {outcome.val_before.selection_loss:.5f}->{outcome.val_after.selection_loss:.5f} "
        f"val norm WER {outcome.val_before.norm_wer_pct:.3f}%->{outcome.val_after.norm_wer_pct:.3f}%"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    save_safetensors_numpy(
        out_dir / "model.safetensors",
        space.apply(weights, outcome.x),
        metadata=derived_safetensors_metadata("cma_es_head", src_sha256),
    )
    link_companion_files(src, out_dir)
    if args.json:
        jp = Path(args.json).expanduser().resolve()
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


__all__ = [
    "CLI_DESCRIPTION",
    "DEFAULT_MAX_ABS_BLANK",
    "DEFAULT_MAX_ABS_DURATION",
    "DEFAULT_MAX_ABS_TOKEN",
    "MAX_HEAD_DIM",
    "NONSPEECH_TOKEN_PENALTY",
    "CmaEs",
    "CmaResult",
    "HeadParamSpace",
    "HeadRefinement",
    "add_cma_es_arguments",
    "head_objective",
    "minimize",
    "refine_head",
    "run_cma_es_args",
]
