"""Exhaustive unit and eternal mathematical-law tests for `ane_weights.cohere.weight_edit`."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
from safetensors import safe_open

from ane_weights.cohere.spec import CohereConfig
from ane_weights.cohere.weight_edit import (
    WeightEditEffect,
    WeightEditEvent,
    WeightEditFSM,
    WeightEditIntrospection,
    WeightEditPlan,
    WeightEditSolution,
    WeightEditState,
    _encode_bf16_rne,
    build_head_calming_deltas,
    compute_nullspace_projector,
    export_edited_checkpoint,
    solve_nullspace_weight_edit,
    solve_rank1_concept_erasure,
    validate_psd_covariance,
    weight_edit_step,
)
from ane_weights.safetensors_io import (
    DERIVED_META_KEY,
    SOURCE_SHA_META_KEY,
    STAGE_META_KEY,
    STOCK_SAFETENSORS_NAME,
    LazySafetensorsF32,
    read_safetensors_header,
    read_safetensors_metadata,
    sha256_file,
)


def _write_raw_safetensors(
    path: Path,
    entries: list[tuple[str, str, tuple[int, ...], bytes]],
    metadata: dict[str, str] | None = None,
) -> str:
    """Writes a valid multi-dtype safetensors file (including BF16 and I64) and returns its SHA-256."""
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = {k: metadata[k] for k in sorted(metadata)}
    offset = 0
    for key, dtype, shape, payload in entries:
        header[key] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(payload)],
        }
        offset += len(payload)
    header_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for _, _, _, payload in entries:
            f.write(payload)
    return sha256_file(path)


def test_weight_edit_fsm_exhaustive_transitions_and_deterministic_replay() -> None:
    """Eternal Law 1: all (State, Event) pairs are total, deterministic, and wait-free introspectable."""
    seen_effects: set[WeightEditEffect] = set()
    seen_next_states: set[WeightEditState] = set()
    for state in WeightEditState:
        for event in WeightEditEvent:
            next_state, effect = weight_edit_step(state, event)
            assert isinstance(next_state, WeightEditState)
            assert isinstance(effect, WeightEditEffect)
            seen_next_states.add(next_state)
            seen_effects.add(effect)
            if event is WeightEditEvent.RESET:
                assert (next_state, effect) == (WeightEditState.IDLE, WeightEditEffect.NONE)

    assert seen_next_states == set(WeightEditState)
    assert seen_effects == set(WeightEditEffect)

    # Happy path lifecycle: IDLE -> CALIBRATED -> EDITED -> GATED_PASS -> RESET -> IDLE
    fsm = WeightEditFSM()
    assert fsm.snapshot() == WeightEditIntrospection(
        state=WeightEditState.IDLE,
        transitions=0,
        last_event=None,
    )
    assert fsm.dispatch(WeightEditEvent.LOAD_CALIBRATION) is WeightEditEffect.COMPUTE_DELTA_W
    assert fsm.snapshot() == WeightEditIntrospection(
        state=WeightEditState.CALIBRATED,
        transitions=1,
        last_event=WeightEditEvent.LOAD_CALIBRATION,
    )
    assert fsm.dispatch(WeightEditEvent.SOLVE_EDIT) is WeightEditEffect.VERIFY_HELD_OUT
    assert fsm.snapshot().state is WeightEditState.EDITED
    assert fsm.dispatch(WeightEditEvent.GATE_PASSED) is WeightEditEffect.EXPORT_DERIVED_CHECKPOINT
    assert fsm.snapshot().state is WeightEditState.GATED_PASS
    # Terminal GATED_PASS absorbs non-RESET events with NONE
    assert fsm.dispatch(WeightEditEvent.GATE_REGRESSED) is WeightEditEffect.NONE
    assert fsm.snapshot().state is WeightEditState.GATED_PASS
    assert fsm.dispatch(WeightEditEvent.RESET) is WeightEditEffect.NONE
    assert fsm.snapshot().state is WeightEditState.IDLE

    # Fault & regression rollback paths
    assert fsm.dispatch(WeightEditEvent.LOAD_CALIBRATION) is WeightEditEffect.COMPUTE_DELTA_W
    assert fsm.dispatch(WeightEditEvent.NUMERICAL_FAULT) is WeightEditEffect.DISCARD_EDIT
    assert fsm.snapshot().state is WeightEditState.ROLLED_BACK
    assert fsm.dispatch(WeightEditEvent.GATE_PASSED) is WeightEditEffect.NONE
    assert fsm.snapshot().state is WeightEditState.ROLLED_BACK
    assert fsm.dispatch(WeightEditEvent.RESET) is WeightEditEffect.NONE

    assert fsm.dispatch(WeightEditEvent.LOAD_CALIBRATION) is WeightEditEffect.COMPUTE_DELTA_W
    assert fsm.dispatch(WeightEditEvent.SOLVE_EDIT) is WeightEditEffect.VERIFY_HELD_OUT
    assert fsm.dispatch(WeightEditEvent.GATE_REGRESSED) is WeightEditEffect.DISCARD_EDIT
    assert fsm.snapshot().state is WeightEditState.ROLLED_BACK

    # Deterministic replay law across arbitrary sequences
    rng = np.random.default_rng(20261215)
    all_events = list(WeightEditEvent)
    seq = [all_events[int(i)] for i in rng.integers(0, len(all_events), size=200)]
    fsm_a = WeightEditFSM()
    fsm_b = WeightEditFSM()
    for step_idx, ev in enumerate(seq, start=1):
        eff_a = fsm_a.dispatch(ev)
        eff_b = fsm_b.dispatch(ev)
        assert eff_a is eff_b
        snap_a = fsm_a.snapshot()
        snap_b = fsm_b.snapshot()
        assert snap_a == snap_b
        assert snap_a.transitions == step_idx
        assert snap_a.last_event is ev


def test_validate_psd_covariance_and_nullspace_projector_laws() -> None:
    """Verifies PSD validation, tiny-negative clamping, and orthogonal projector invariants."""
    rng = np.random.default_rng(101)
    d, k = 16, 6
    basis = rng.normal(size=(d, k))
    cov = basis @ basis.T
    # Inject tiny asymmetry and machine-precision negative eigenvalue
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    eigs = np.concatenate([np.array([-1e-13]), np.zeros(d - k - 1), np.linspace(1.0, 5.0, k)])
    cov_noisy = (q * eigs) @ q.T
    cov_noisy[0, 1] += 1e-15

    c_valid = validate_psd_covariance(cov_noisy)
    assert np.allclose(c_valid, c_valid.T, atol=0.0)
    assert float(np.linalg.eigvalsh(c_valid)[0]) >= -1e-14

    p0, null_rank, preserved_ratio = compute_nullspace_projector(cov, rel_tol=1e-6)
    assert null_rank == d - k
    assert preserved_ratio == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(p0, p0.T, atol=1e-14)
    assert np.allclose(p0 @ p0, p0, atol=1e-13)
    assert float(np.trace(p0)) == pytest.approx(float(d - k), abs=1e-12)
    assert float(np.linalg.norm(p0 @ cov, ord="fro")) < 1e-12

    # max_preserved_rank caps preserved subspace to top eigenvalues
    p0_cap, null_rank_cap, ratio_cap = compute_nullspace_projector(cov, rel_tol=1e-6, max_preserved_rank=3)
    assert null_rank_cap == d - 3
    assert 0.0 < ratio_cap < 1.0
    assert np.allclose(p0_cap @ p0_cap, p0_cap, atol=1e-13)

    # Zero covariance has full-dimensional nullspace
    p0_zero, null_zero, ratio_zero = compute_nullspace_projector(np.zeros((8, 8)))
    assert null_zero == 8
    assert ratio_zero == pytest.approx(1.0)
    assert np.allclose(p0_zero, np.eye(8), atol=1e-15)

    # Indefinite, non-square, and non-finite covariances must fail loudly
    indef = np.diag([1.0, 2.0, -0.1, 3.0])
    with pytest.raises(ValueError, match="indefinite"):
        validate_psd_covariance(indef)
    with pytest.raises(ValueError, match="square"):
        validate_psd_covariance(np.ones((3, 4)))
    bad_nan = np.eye(4)
    bad_nan[1, 2] = np.nan
    with pytest.raises(ValueError, match="finite"):
        validate_psd_covariance(bad_nan)


def test_exact_alphaedit_nullspace_law() -> None:
    """Eternal Law 2: exact null-space solver achieves < 1e-11 speech drift while fitting nullspace edits."""
    rng = np.random.default_rng(2026)
    out_c, in_c, k = 12, 24, 9
    w = rng.normal(scale=0.3, size=(out_c, in_c))

    # Rank-k speech subspace
    u_all, _ = np.linalg.qr(rng.normal(size=(in_c, in_c)))
    u_speech = u_all[:, :k]
    u_null_true = u_all[:, k:]
    x_speech = rng.normal(size=(40, k)) @ u_speech.T
    c0 = (x_speech.T @ x_speech) / float(x_speech.shape[0])

    # Ground-truth perturbation purely inside the nullspace of C_0
    delta_w_true = rng.normal(scale=0.1, size=(out_c, in_c - k)) @ u_null_true.T
    x_edit = rng.normal(size=(30, in_c))
    delta_y_edit = (delta_w_true @ x_edit.T).T

    sol = solve_nullspace_weight_edit(
        w,
        x_edit,
        delta_y_edit,
        c0,
        lambda_reg=1e-10,
        use_exact_nullspace=True,
        nullspace_rel_tol=1e-6,
        max_rel_frob_norm=0.0,
    )
    assert sol.nullspace_rank == in_c - k
    assert sol.trust_region_scale == 1.0

    # Zero speech perturbation to machine precision
    speech_drift = float(np.linalg.norm(sol.delta_w @ x_speech.T, ord="fro"))
    assert speech_drift < 1e-12
    # Forming C_0 = X^T X / N introduces O(eps_fp64) null-eigenvalue floor -> O(sqrt(eps_fp64)) RMS drift
    assert sol.preserve_drift_rms < 1e-7
    assert sol.preserve_rel_drift < 1e-7

    # With exact zero null eigenvalues in C_0, PSD-factorized preserve_drift_rms reaches FP64 machine zero
    c0_diag = np.diag(np.concatenate([np.linspace(1.0, 5.0, k), np.zeros(in_c - k)]))
    sol_diag = solve_nullspace_weight_edit(
        w,
        x_edit,
        delta_y_edit,
        c0_diag,
        lambda_reg=1e-10,
        use_exact_nullspace=True,
        nullspace_rel_tol=1e-6,
        max_rel_frob_norm=0.0,
    )
    assert sol_diag.preserve_drift_rms < 1e-14
    assert sol_diag.preserve_rel_drift < 1e-14

    # Edit residual driven toward zero
    unedited_mse = float(np.mean(delta_y_edit**2))
    assert sol.edit_fit_mse < 1e-10 * unedited_mse
    assert np.allclose(sol.delta_w, delta_w_true, atol=1e-6)

    # Full-rank C_0 with rel_tol=0 -> zero nullspace -> exact zero DeltaW
    c_full = np.eye(in_c, dtype=np.float64)
    sol_zero = solve_nullspace_weight_edit(
        w,
        x_edit,
        delta_y_edit,
        c_full,
        use_exact_nullspace=True,
        nullspace_rel_tol=0.0,
    )
    assert sol_zero.nullspace_rank == 0
    assert np.all(sol_zero.delta_w == 0.0)


def test_lambda_preserve_monotonicity_and_kkt_law() -> None:
    """Eternal Law 3: increasing `lambda_preserve` strictly decreases `preserve_drift_rms` and trades off edit MSE."""
    rng = np.random.default_rng(77)
    out_c, in_c = 10, 16
    w = rng.normal(scale=0.4, size=(out_c, in_c))
    x_speech = rng.normal(size=(32, in_c))
    c0 = (x_speech.T @ x_speech) / float(x_speech.shape[0])
    x_edit = rng.normal(size=(20, in_c))
    delta_y_edit = rng.normal(scale=0.2, size=(20, out_c))

    lambdas = (0.0, 0.25, 1.0, 5.0, 25.0, 150.0, 1000.0)
    drifts: list[float] = []
    rel_drifts: list[float] = []
    mses: list[float] = []

    for lam in lambdas:
        sol = solve_nullspace_weight_edit(
            w,
            x_edit,
            delta_y_edit,
            c0,
            lambda_preserve=lam,
            lambda_reg=1e-4,
            use_exact_nullspace=False,
            max_rel_frob_norm=0.0,
        )
        assert sol.nullspace_rank == -1
        assert sol.trust_region_scale == 1.0
        # Verify exact KKT normal equations: DeltaW (X1^T X1 + lam C0 + reg I) == DeltaY1^T X1
        lhs = sol.delta_w @ ((x_edit.T @ x_edit) + lam * c0 + 1e-4 * np.eye(in_c))
        rhs = delta_y_edit.T @ x_edit
        assert float(np.linalg.norm(lhs - rhs, ord="fro")) < 1e-10
        drifts.append(sol.preserve_drift_rms)
        rel_drifts.append(sol.preserve_rel_drift)
        mses.append(sol.edit_fit_mse)

    for i in range(len(lambdas) - 1):
        assert drifts[i + 1] < drifts[i], f"drift did not decrease at step {i}: {drifts}"
        assert rel_drifts[i + 1] < rel_drifts[i], f"rel_drift did not decrease at step {i}: {rel_drifts}"
        assert mses[i + 1] > mses[i], f"edit_fit_mse did not increase at step {i}: {mses}"


def test_exact_rank1_concept_erasure_law() -> None:
    """Eternal Law 4: `u^T ((W + DeltaW) x) == (1 - strength) * u^T (W x)` on nullspace & 0 drift on preserved span."""
    rng = np.random.default_rng(404)
    out_c, in_c, k = 14, 20, 7
    w = rng.normal(scale=0.5, size=(out_c, in_c))
    raw_dir = rng.normal(size=(out_c,)) * 3.7
    u = raw_dir / np.linalg.norm(raw_dir)

    u_all, _ = np.linalg.qr(rng.normal(size=(in_c, in_c)))
    u_speech = u_all[:, :k]
    x_speech = rng.normal(size=(25, k)) @ u_speech.T
    c0 = (x_speech.T @ x_speech) / float(x_speech.shape[0])
    p0, null_rank, _ = compute_nullspace_projector(c0, rel_tol=1e-6)
    x_null = rng.normal(size=(25, in_c)) @ p0

    for strength in (0.4, 1.0):
        sol = solve_rank1_concept_erasure(
            w,
            raw_dir,
            c0,
            strength=strength,
            use_exact_nullspace=True,
            nullspace_rel_tol=1e-6,
            max_rel_frob_norm=0.0,
        )
        assert sol.nullspace_rank == null_rank
        assert sol.edit_fit_mse == 0.0
        assert sol.preserve_drift_rms < 1e-7
        assert sol.preserve_rel_drift < 1e-7

        # Exact erasure along u on nullspace inputs
        orig_proj = u @ (w @ x_null.T)
        new_proj = u @ ((w + sol.delta_w) @ x_null.T)
        assert np.allclose(new_proj, (1.0 - strength) * orig_proj, atol=1e-12)

        # Zero drift on preserved speech subspace
        assert float(np.linalg.norm(sol.delta_w @ x_speech.T, ord="fro")) < 1e-12

        # Output perturbation is strictly rank-1 along u
        orth_proj = (np.eye(out_c) - np.outer(u, u)) @ sol.delta_w
        assert float(np.linalg.norm(orth_proj, ord="fro")) < 1e-13

    # Damped mode reduces speech drift vs unconstrained erasure
    sol_unconstrained = solve_rank1_concept_erasure(w, raw_dir, None, strength=1.0, max_rel_frob_norm=0.0)
    sol_damped = solve_rank1_concept_erasure(
        w,
        raw_dir,
        c0,
        strength=1.0,
        use_exact_nullspace=False,
        max_rel_frob_norm=0.0,
    )
    assert sol_unconstrained.nullspace_rank == -1
    assert sol_damped.nullspace_rank == -1
    unconstrained_drift = float(np.linalg.norm(sol_unconstrained.delta_w @ x_speech.T, ord="fro"))
    damped_drift = float(np.linalg.norm(sol_damped.delta_w @ x_speech.T, ord="fro"))
    assert damped_drift < unconstrained_drift

    # Validation checks
    with pytest.raises(ValueError, match="positive L2 norm"):
        solve_rank1_concept_erasure(w, np.zeros(out_c))
    with pytest.raises(ValueError, match="strength"):
        solve_rank1_concept_erasure(w, raw_dir, strength=-0.1)
    with pytest.raises(ValueError, match="length"):
        solve_rank1_concept_erasure(w, np.ones(out_c + 1))


def test_head_calming_exactness_and_bounds_checking() -> None:
    """Eternal Law 5: head calming scales only targeted head slices exactly and rejects invalid specs."""
    cfg = CohereConfig.cohere_nano()
    rng = np.random.default_rng(505)
    q_dim = cfg.dec_q_heads * cfg.dec_head_dim
    hd = cfg.dec_head_dim

    k_self_0 = "transf_decoder._decoder.layers.0.self_attention.o_proj.weight"
    k_cross_2 = "transf_decoder._decoder.layers.2.cross_attention.o_proj.weight"
    w_self = rng.normal(scale=0.2, size=(cfg.dec_hidden, q_dim)).astype(np.float32)
    w_cross = rng.normal(scale=0.2, size=(cfg.dec_hidden, q_dim)).astype(np.float32)
    weights = {k_self_0: w_self, k_cross_2: w_cross}

    deltas = build_head_calming_deltas(
        weights,
        {
            ("self", 0, 1): 0.5,
            ("self", 0, 5): 0.0,
            ("cross", 2, 3): 1.25,
        },
        cfg,
    )
    assert set(deltas) == {k_self_0, k_cross_2}

    w_self_new = w_self.astype(np.float64) + deltas[k_self_0]
    for h in range(cfg.dec_q_heads):
        c0, c1 = h * hd, (h + 1) * hd
        expected_scale = 0.5 if h == 1 else (0.0 if h == 5 else 1.0)
        assert np.allclose(w_self_new[:, c0:c1], expected_scale * w_self[:, c0:c1], atol=1e-13)
        if h not in (1, 5):
            assert np.all(deltas[k_self_0][:, c0:c1] == 0.0)

    w_cross_new = w_cross.astype(np.float64) + deltas[k_cross_2]
    assert np.allclose(w_cross_new[:, 3 * hd : 4 * hd], 1.25 * w_cross[:, 3 * hd : 4 * hd], atol=1e-13)
    assert np.all(deltas[k_cross_2][:, : 3 * hd] == 0.0)
    assert np.all(deltas[k_cross_2][:, 4 * hd :] == 0.0)

    # Bounds and finiteness rejections
    with pytest.raises(ValueError, match="kind"):
        build_head_calming_deltas(weights, {("encoder", 0, 0): 0.5}, cfg)
    with pytest.raises(ValueError, match="layer_idx"):
        build_head_calming_deltas(weights, {("self", -1, 0): 0.5}, cfg)
    with pytest.raises(ValueError, match="layer_idx"):
        build_head_calming_deltas(weights, {("self", cfg.dec_layers, 0): 0.5}, cfg)
    with pytest.raises(ValueError, match="head_idx"):
        build_head_calming_deltas(weights, {("self", 0, -1): 0.5}, cfg)
    with pytest.raises(ValueError, match="head_idx"):
        build_head_calming_deltas(weights, {("self", 0, cfg.dec_q_heads): 0.5}, cfg)
    with pytest.raises(ValueError, match="gamma"):
        build_head_calming_deltas(weights, {("self", 0, 0): -0.01}, cfg)
    with pytest.raises(ValueError, match="gamma"):
        build_head_calming_deltas(weights, {("self", 0, 0): float("nan")}, cfg)
    with pytest.raises(ValueError, match="gamma"):
        build_head_calming_deltas(weights, {("self", 0, 0): float("inf")}, cfg)
    with pytest.raises(KeyError, match="Missing decoder attention"):
        build_head_calming_deltas(weights, {("self", 1, 0): 0.5}, cfg)


def test_trust_region_norm_bound_law_and_serialization() -> None:
    """Eternal Law 6: trust-region scaling enforces `rel_frob_norm <= max_rel_frob_norm + 1e-12`."""
    rng = np.random.default_rng(606)
    out_c, in_c = 10, 12
    w = rng.normal(scale=0.1, size=(out_c, in_c))
    x_edit = rng.normal(size=(16, in_c))
    delta_y_edit = rng.normal(scale=5.0, size=(16, out_c))
    c0 = np.eye(in_c, dtype=np.float64) * 0.01

    cap = 0.05
    unclipped = solve_nullspace_weight_edit(w, x_edit, delta_y_edit, c0, max_rel_frob_norm=0.0)
    assert unclipped.rel_frob_norm > cap * 5.0
    assert unclipped.trust_region_scale == 1.0

    clipped = solve_nullspace_weight_edit(w, x_edit, delta_y_edit, c0, max_rel_frob_norm=cap)
    assert clipped.rel_frob_norm <= cap + 1e-12
    assert clipped.rel_frob_norm == pytest.approx(cap, abs=1e-12)
    assert 0.0 < clipped.trust_region_scale < 1.0
    assert np.allclose(clipped.delta_w, clipped.trust_region_scale * unclipped.delta_w, atol=1e-13)

    # Also verify trust region on rank-1 concept erasure
    u = rng.normal(size=(out_c,))
    er_unclipped = solve_rank1_concept_erasure(w, u, None, strength=2.0, max_rel_frob_norm=0.0)
    er_clipped = solve_rank1_concept_erasure(w, u, None, strength=2.0, max_rel_frob_norm=cap)
    assert er_unclipped.rel_frob_norm > cap
    assert er_clipped.rel_frob_norm <= cap + 1e-12
    assert 0.0 < er_clipped.trust_region_scale < 1.0
    assert np.allclose(er_clipped.delta_w, er_clipped.trust_region_scale * er_unclipped.delta_w, atol=1e-13)

    # to_dict excludes raw delta_w and serializes cleanly; WeightEditPlan holds typed records
    d = clipped.to_dict()
    assert "delta_w" not in d
    assert json.loads(json.dumps(d))["shape"] == [out_c, in_c]
    plan = WeightEditPlan(
        stage="cohere_test_edit",
        deltas={"w": clipped.delta_w},
        solutions={"w": clipped},
        metadata={"cap": cap},
    )
    assert isinstance(plan.solutions["w"], WeightEditSolution)
    assert plan.stage == "cohere_test_edit"


def test_export_edited_checkpoint_provenance_bf16_and_immutability(tmp_path: Path) -> None:
    """Eternal Law 7: stock checkpoint is byte-immutable, metadata & BF16 RNE roundtrip are exact, overwrite refused."""
    rng = np.random.default_rng(707)
    stock_dir = tmp_path / "stock_model"
    stock_dir.mkdir()

    # Verify IEEE-754 BF16 round-to-nearest-even exact tie-breaking
    # 0x3F808000 (even top half, exact tie -> 0x3F80), 0x3F818000 (odd top half, exact tie -> 0x3F82)
    tie_u32 = np.array([0x3F808000, 0x3F818000, 0xBF808000, 0xBF818000, 0x3F808001], dtype="<u4")
    tie_f32 = tie_u32.view("<f4")
    tie_bf16 = _encode_bf16_rne(tie_f32)
    assert tie_bf16.tolist() == [0x3F80, 0x3F82, 0xBF80, 0xBF82, 0x3F81]

    w_bf16_src = rng.normal(scale=0.5, size=(8, 12)).astype(np.float32)
    w_bf16_u16 = _encode_bf16_rne(w_bf16_src)
    w_bf16_exact = (w_bf16_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)

    w_untouched_bf16_u16 = _encode_bf16_rne(rng.normal(scale=0.2, size=(4, 6)).astype(np.float32))
    w_f16_src = rng.normal(scale=0.3, size=(6, 10)).astype("<f2")
    w_f32_src = rng.normal(scale=0.25, size=(5, 7)).astype("<f4")
    idx_i64_src = np.arange(6, dtype="<i8")

    stock_path = stock_dir / STOCK_SAFETENSORS_NAME
    stock_sha = _write_raw_safetensors(
        stock_path,
        [
            ("a_bf16_edit.weight", "BF16", w_bf16_src.shape, w_bf16_u16.tobytes()),
            ("b_bf16_keep.weight", "BF16", (4, 6), w_untouched_bf16_u16.tobytes()),
            ("c_f16_edit.weight", "F16", w_f16_src.shape, w_f16_src.tobytes()),
            ("d_f32_edit.weight", "F32", w_f32_src.shape, w_f32_src.tobytes()),
            ("e_i64_keep", "I64", idx_i64_src.shape, idx_i64_src.tobytes()),
        ],
        metadata={"residual_stream_scale": "64"},
    )
    stock_bytes_before = stock_path.read_bytes()

    # Companion files + alignment_tokenizer directory
    (stock_dir / "config.json").write_text('{"model_type":"cohere_asr_v2"}\n', encoding="utf-8")
    (stock_dir / "tokenizer.json").write_text('{"version":"1.0"}\n', encoding="utf-8")
    (stock_dir / "processor_config.json").write_text('{"feature_size":128}\n', encoding="utf-8")
    (stock_dir / "alignment_tokenizer").mkdir()
    (stock_dir / "alignment_tokenizer" / "vocab.json").write_text('{"a":0}\n', encoding="utf-8")

    dw_bf16 = rng.normal(scale=0.05, size=w_bf16_src.shape)
    dw_f16 = rng.normal(scale=0.02, size=w_f16_src.shape)
    dw_f32 = rng.normal(scale=0.03, size=w_f32_src.shape)

    out_dir = tmp_path / "edited_model"
    out_path, manifest_path = export_edited_checkpoint(
        stock_dir,
        out_dir,
        {
            "a_bf16_edit.weight": dw_bf16,
            "c_f16_edit.weight": dw_f16,
            "d_f32_edit.weight": dw_f32,
        },
        stage="cohere_nullspace_edit",
        manifest_extra={"lambda_preserve": 10.0, "mode": "exact_nullspace"},
    )

    # Stock file is 100% byte-identical and SHA-256 unchanged
    assert stock_path.read_bytes() == stock_bytes_before
    assert sha256_file(stock_path) == stock_sha

    assert out_path == out_dir / "model.safetensors"
    assert manifest_path == out_dir / "weight_edit_manifest.json"
    assert out_path.is_file() and manifest_path.is_file()

    # Provenance metadata stamped & stock metadata preserved
    out_meta = read_safetensors_metadata(out_path)
    assert out_meta[DERIVED_META_KEY] == "1"
    assert out_meta[STAGE_META_KEY] == "cohere_nullspace_edit"
    assert out_meta[SOURCE_SHA_META_KEY] == stock_sha
    assert out_meta["residual_stream_scale"] == "64"

    # Exact dtypes preserved & container opens cleanly via safetensors + LazySafetensorsF32
    out_header, out_data_offset = read_safetensors_header(out_path)
    assert out_header["a_bf16_edit.weight"]["dtype"] == "BF16"
    assert out_header["b_bf16_keep.weight"]["dtype"] == "BF16"
    assert out_header["c_f16_edit.weight"]["dtype"] == "F16"
    assert out_header["d_f32_edit.weight"]["dtype"] == "F32"
    assert out_header["e_i64_keep"]["dtype"] == "I64"

    with safe_open(out_path, framework="numpy") as f:
        assert np.array_equal(f.get_tensor("e_i64_keep"), idx_i64_src)

    # Untouched BF16 bytes are bit-for-bit identical
    keep_s, keep_e = out_header["b_bf16_keep.weight"]["data_offsets"]
    raw_keep = out_path.read_bytes()[out_data_offset + keep_s : out_data_offset + keep_e]
    assert raw_keep == w_untouched_bf16_u16.tobytes()

    # Edited tensors match expected quantized sums
    view = LazySafetensorsF32(out_path)
    expected_bf16_u16 = _encode_bf16_rne(w_bf16_exact.astype(np.float64) + dw_bf16)
    expected_bf16 = (expected_bf16_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    assert np.array_equal(view["a_bf16_edit.weight"], expected_bf16)
    assert np.allclose(view["a_bf16_edit.weight"], w_bf16_exact + dw_bf16, rtol=4e-3, atol=4e-3)
    assert np.allclose(view["c_f16_edit.weight"], w_f16_src.astype(np.float64) + dw_f16, rtol=2e-3, atol=2e-3)
    assert np.allclose(view["d_f32_edit.weight"], w_f32_src.astype(np.float64) + dw_f32, atol=1e-6)

    # Companion files copied
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "tokenizer.json").is_file()
    assert (out_dir / "processor_config.json").is_file()
    assert (out_dir / "alignment_tokenizer" / "vocab.json").is_file()

    # Manifest verification
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["source_sha256"] == stock_sha
    assert manifest["output_sha256"] == sha256_file(out_path)
    assert manifest["edited_tensor_count"] == 3
    assert manifest["total_tensor_count"] == 5
    assert manifest["extra"] == {"lambda_preserve": 10.0, "mode": "exact_nullspace"}
    assert set(manifest["tensors"]) == {"a_bf16_edit.weight", "c_f16_edit.weight", "d_f32_edit.weight"}

    # Refusal to overwrite model.stock.safetensors or stock model.safetensors
    with pytest.raises(ValueError, match="immutable stock"):
        export_edited_checkpoint(stock_dir, stock_path, {"d_f32_edit.weight": dw_f32})
    with pytest.raises(ValueError, match="immutable stock"):
        export_edited_checkpoint(stock_dir, tmp_path / STOCK_SAFETENSORS_NAME, {"d_f32_edit.weight": dw_f32})

    stock_only_dir = tmp_path / "stock_plain"
    stock_only_dir.mkdir()
    _write_raw_safetensors(
        stock_only_dir / "model.safetensors",
        [("d_f32_edit.weight", "F32", w_f32_src.shape, w_f32_src.tobytes())],
    )
    with pytest.raises(ValueError, match="Refusing to overwrite stock checkpoint"):
        export_edited_checkpoint(stock_only_dir, stock_only_dir, {"d_f32_edit.weight": dw_f32})

    # Validation rejections on bad delta specs
    with pytest.raises(KeyError, match="not found"):
        export_edited_checkpoint(stock_dir, tmp_path / "bad_key", {"missing.weight": dw_f32})
    with pytest.raises(ValueError, match="shape mismatch"):
        export_edited_checkpoint(stock_dir, tmp_path / "bad_shape", {"d_f32_edit.weight": np.zeros((2, 2))})
    with pytest.raises(ValueError, match="non-finite"):
        bad_delta = dw_f32.copy()
        bad_delta[0, 0] = np.nan
        export_edited_checkpoint(stock_dir, tmp_path / "bad_nan", {"d_f32_edit.weight": bad_delta})
    with pytest.raises(ValueError, match="floating-point delta"):
        export_edited_checkpoint(stock_dir, tmp_path / "bad_i64", {"e_i64_keep": np.ones(6)})
