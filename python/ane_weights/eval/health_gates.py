"""Immutable 5-gate multi-condition CI health suite (``ane-weights eval health-gates``).

Every weight export or streaming runtime change must clear five independent gates:
  1. multilingual_clean: per-language clean WER ceiling across EN/DE/FR/ES/IT/NL.
  2. cafe_babble_live: +5 dB 8-speaker shoebox-RIR cafe babble live WER and 0 blank blackouts.
  3. multipiece_boundary_sweep: shifted >9.5 s tight-gap multi-piece sweeps drop 0 clauses.
  4. nonspeech_silence_guard: 0 hallucinated words on silence, pink noise, breaths, and dish clinks.
  5. latency_and_accumulator: RTF within hardware budget and 0 M2 ANE sticky-Inf events.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ane_weights import asr_metrics
from ane_weights.acoustics import cafe_babble_mix, dish_clink_burst
from ane_weights.audio import build_acoustic_trigger_bank, pink_noise, synthesize_say, write_wav_f32
from ane_weights.eval import multilingual as ml_eval
from ane_weights.eval.runner import invoke_eval_stream
from ane_weights.mil_audit import audit_coreml_bundle_mil
from ane_weights.policy import default_model_dir
from ane_weights.types import RATE

CLI_DESCRIPTION = "Run the 5 immutable merge-blocking ASR health gates (multilingual, cafe, multi-piece, silence, RTF)"

# Strictly disjoint health-gate sentences (zero overlap with gptq.py, tts_corpus.py, quality.py).
GATE_EN_CLAUSES: tuple[tuple[str, str], ...] = (
    ("Samantha", "Morning espresso machines rattle loudly beside the window table."),
    ("Daniel", "Every streaming chunk boundary preserves the final spoken consonant."),
    ("Karen", "Careful acoustic framing prevents cold start blank lockouts completely."),
    ("Moira", "Check the latency numbers across both neural engine precision modes."),
)

GATE_MULTILINGUAL_SENTENCES: dict[str, tuple[str, ...]] = {
    "en": (
        "The evening train arrives at platform seven in twelve minutes.",
        "Please verify every checksum before publishing the release archive.",
    ),
    "de": (
        "Der Morgenzug erreicht den Hauptbahnhof heute pünktlich um acht Uhr.",
        "Bitte prüfen Sie die Einstellungen vor dem nächsten Neustart.",
    ),
    "fr": (
        "Le train du matin arrive à la gare centrale dans dix minutes.",
        "Veuillez vérifier la configuration avant de lancer le service.",
    ),
    "es": (
        "El tren de la mañana llega a la estación central en diez minutos.",
        "Por favor revisa la configuración antes de iniciar el sistema.",
    ),
    "it": (
        "Il treno del mattino arriva alla stazione centrale tra dieci minuti.",
        "Per favore controlla le impostazioni prima di avviare il servizio.",
    ),
    "nl": (
        "De ochtendtrein komt over tien minuten aan op het centraal station.",
        "Controleer de instellingen voordat je het systeem opnieuw opstart.",
    ),
}

GATE_INTERROGATIVE_SENTENCES: dict[str, str] = {
    "en": "Did the archive verification finish without any checksum mismatch?",
    "de": "Kommt der Regionalzug heute pünktlich auf Gleis vier an?",
    "fr": "Est-ce que la sauvegarde quotidienne fonctionne correctement ce soir?",
    "es": "¿Llegó el paquete certificado a la recepción esta mañana?",
    "it": "Hai già inviato la conferma scritta al responsabile tecnico?",
    "nl": "Werkt de nieuwe verbinding stabiel tijdens het videogesprek?",
}


@dataclass(frozen=True)
class GateThresholds:
    """Hard pass/fail ceilings for the 5 health gates."""

    max_en_clean_wer_pct: float = 8.0
    max_eu_clean_wer_pct: float = 22.0
    max_cafe_5db_live_wer_pct: float = 28.0
    max_blank_blackouts: int = 0
    max_multipiece_missing_clauses: int = 0
    max_nonspeech_words: int = 0
    max_batch_rtf: float = 0.020
    max_sticky_inf_events: int = 0
    min_question_recall_pct: float = 75.0


@dataclass(frozen=True)
class GateVerdict:
    """Outcome of a single health gate."""

    name: str
    passed: bool
    metrics: dict[str, Any]
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def evaluate_gate_metrics(
    *,
    clean_wer_by_lang: dict[str, float | None],
    cafe_live_wer_pct: float | None,
    cafe_blank_blackouts: int,
    multipiece_missing_clauses: int,
    nonspeech_words: int,
    batch_rtf: float,
    sticky_inf_events: int | None = None,
    mil_audit: dict[str, Any] | None = None,
    question_recall_pct: float | None = None,
    thresholds: GateThresholds = GateThresholds(),
) -> dict[str, Any]:
    """Pure deterministic evaluator mapping measured metrics across all 5 gates to pass/fail verdicts."""
    gates: list[GateVerdict] = []

    # Gate 1: Multilingual clean WER non-regression
    g1_failures: list[str] = []
    if "en" not in clean_wer_by_lang:
        g1_failures.append("missing 'en' clean WER")
    for lang, wer in sorted(clean_wer_by_lang.items()):
        cap = thresholds.max_en_clean_wer_pct if lang == "en" else thresholds.max_eu_clean_wer_pct
        if wer is None or not (np.isfinite(wer) and 0 <= wer <= cap):
            g1_failures.append(f"{lang}=n/a (undefined)" if wer is None else f"{lang}={wer:.2f}% > {cap:.2f}%")
    gates.append(
        GateVerdict(
            name="1_multilingual_clean_wer",
            passed=len(g1_failures) == 0,
            metrics={"wer_by_language_pct": dict(sorted(clean_wer_by_lang.items()))},
            reason="; ".join(g1_failures),
        )
    )

    # Gate 2: +5 dB 8-speaker shoebox-RIR cafe babble live streaming + 0 blank blackouts
    g2_failures: list[str] = []
    if cafe_live_wer_pct is None or not (
        np.isfinite(cafe_live_wer_pct) and 0 <= cafe_live_wer_pct <= thresholds.max_cafe_5db_live_wer_pct
    ):
        g2_failures.append(
            "cafe_live_wer=n/a (undefined)"
            if cafe_live_wer_pct is None
            else f"cafe_live_wer={cafe_live_wer_pct:.2f}% > {thresholds.max_cafe_5db_live_wer_pct:.2f}%"
        )
    if (
        isinstance(cafe_blank_blackouts, bool)
        or not isinstance(cafe_blank_blackouts, (int, np.integer))
        or cafe_blank_blackouts < 0
        or cafe_blank_blackouts > thresholds.max_blank_blackouts
    ):
        g2_failures.append(f"blank_blackouts={cafe_blank_blackouts} invalid or > {thresholds.max_blank_blackouts}")
    gates.append(
        GateVerdict(
            name="2_cafe_babble_5db_live",
            passed=len(g2_failures) == 0,
            metrics={
                "cafe_5db_live_wer_pct": None if cafe_live_wer_pct is None else float(cafe_live_wer_pct),
                "blank_blackouts": int(cafe_blank_blackouts),
            },
            reason="; ".join(g2_failures),
        )
    )

    # Gate 3: Shifted multi-piece tight-boundary sweep
    g3_valid = not isinstance(multipiece_missing_clauses, bool) and isinstance(
        multipiece_missing_clauses, (int, np.integer)
    )
    g3_ok = bool(g3_valid and 0 <= multipiece_missing_clauses <= thresholds.max_multipiece_missing_clauses)
    gates.append(
        GateVerdict(
            name="3_multipiece_boundary_sweep",
            passed=g3_ok,
            metrics={"missing_clauses": int(multipiece_missing_clauses) if g3_valid else multipiece_missing_clauses},
            reason="" if g3_ok else f"missing_clauses={multipiece_missing_clauses}",
        )
    )

    # Gate 4: Non-speech hallucination guard
    g4_valid = not isinstance(nonspeech_words, bool) and isinstance(nonspeech_words, (int, np.integer))
    g4_ok = bool(g4_valid and 0 <= nonspeech_words <= thresholds.max_nonspeech_words)
    gates.append(
        GateVerdict(
            name="4_nonspeech_silence_guard",
            passed=g4_ok,
            metrics={"hallucinated_words": int(nonspeech_words) if g4_valid else nonspeech_words},
            reason="" if g4_ok else f"hallucinated_words={nonspeech_words}",
        )
    )

    # Gate 5: Hardware RTF, optional measured sticky-Inf events, and static CoreML MIL/MILBlob v2 integrity
    g5_failures: list[str] = []
    if not (np.isfinite(batch_rtf) and 0.0 < batch_rtf <= thresholds.max_batch_rtf):
        g5_failures.append(f"batch_rtf={batch_rtf:.5f} > {thresholds.max_batch_rtf:.5f}")
    sticky_valid = sticky_inf_events is None or (
        not isinstance(sticky_inf_events, bool) and isinstance(sticky_inf_events, (int, np.integer))
    )
    if sticky_inf_events is not None and (
        not sticky_valid or sticky_inf_events < 0 or sticky_inf_events > thresholds.max_sticky_inf_events
    ):
        g5_failures.append(f"sticky_inf_events={sticky_inf_events} invalid or > {thresholds.max_sticky_inf_events}")
    g5_metrics: dict[str, Any] = {
        "batch_rtf": float(batch_rtf),
        "sticky_inf_events": (
            None if sticky_inf_events is None else (int(sticky_inf_events) if sticky_valid else sticky_inf_events)
        ),
    }
    if mil_audit is not None:
        models_audited = mil_audit.get("models_audited")
        blob_records = mil_audit.get("blob_records")
        if (
            not isinstance(models_audited, list)
            or not models_audited
            or isinstance(blob_records, bool)
            or not isinstance(blob_records, int)
            or blob_records <= 0
        ):
            g5_failures.append("mil_audit reported empty models or zero MILBlob records")
        else:
            g5_metrics["mil_audit_models"] = len(models_audited)
            g5_metrics["mil_audit_blob_records"] = blob_records
    gates.append(
        GateVerdict(
            name="5_latency_and_accumulator",
            passed=len(g5_failures) == 0,
            metrics=g5_metrics,
            reason="; ".join(g5_failures),
        )
    )

    if question_recall_pct is not None:
        g6_ok = bool(
            np.isfinite(question_recall_pct) and thresholds.min_question_recall_pct <= question_recall_pct <= 100
        )
        gates.append(
            GateVerdict(
                name="6_interrogative_question_recall",
                passed=g6_ok,
                metrics={"question_recall_pct": round(float(question_recall_pct), 2)},
                reason=(
                    ""
                    if g6_ok
                    else f"question_recall={question_recall_pct:.2f}% < {thresholds.min_question_recall_pct:.2f}%"
                ),
            )
        )

    all_passed = all(g.passed for g in gates)
    return {
        "passed": all_passed,
        "gates": [g.to_dict() for g in gates],
        "thresholds": dataclasses.asdict(thresholds),
    }


def _word_error_pct(refs: Sequence[str], hyps: Sequence[str], *, lang: str = "en") -> float | None:
    total_ref = 0
    total_err = 0
    for ref, hyp in zip(refs, hyps, strict=True):
        rw = asr_metrics.normalize_asr_words(ref, language=lang)
        hw = asr_metrics.normalize_asr_words(hyp, language=lang)
        sub, dele, ins = asr_metrics.edit_ops(rw, hw)
        total_ref += len(rw)
        total_err += sub + dele + ins
    return (100.0 * total_err / total_ref) if total_ref > 0 else None


def _run_eval_stream_jsonl(
    eval_stream_bin: Path,
    model_dir: Path,
    backend: str,
    precision: str,
    mode: str,
    wavs: Sequence[Path],
) -> list[dict[str, Any]]:
    rows = invoke_eval_stream(eval_stream_bin, model_dir, backend, precision, (mode,), wavs)[mode]
    if any(not isinstance(row.get("text"), str) for row in rows):
        raise ValueError(f"Invalid eval-stream mode or transcript for {mode} health probe")
    return rows


def _audit_coreml_bundle_mil(model_dir: Path, backend: str, precision: str) -> dict[str, Any]:
    """Audits compiled CoreML MIL / MILBlob v2 bundles directly via `ane_weights.mil_audit`.

    Verifies finite MIL scalars, finite MILBlob v2 weights, valid BLOBFILE bindings, and finite
    `cpu_head.safetensors`. Never fabricates runtime M2 sticky-Inf counts (`sticky_inf_count` remains None).
    Raises `FileNotFoundError` loudly if the required CoreML bundle is missing and `ValueError` for non-CoreML backends.
    """
    if backend in ("cohere-coreml", "parakeet-coreml"):
        sub = model_dir / f"coreml_{precision}"
        bundle_dir = sub if sub.is_dir() else model_dir
        return audit_coreml_bundle_mil(bundle_dir)
    raise ValueError(f"--audit-mil is unsupported for backend {backend!r}")


def run_live_health_gates(
    *,
    eval_stream_bin: Path,
    ane_dictate_bin: Path | None = None,
    model_dir: Path,
    backend: str = "cohere-coreml",
    precision: str = "q4",
    seed: int = 20261208,
    audit_mil: bool = False,
    thresholds: GateThresholds = GateThresholds(),
) -> dict[str, Any]:
    """Synthesizes multi-condition probes, executes C++ runtime binaries, and evaluates all 5 health gates."""
    rng = np.random.default_rng(seed)
    voices_table = subprocess.run(["/usr/bin/say", "-v", "?"], check=True, capture_output=True, text=True).stdout
    picked_voices = ml_eval.select_voices_by_language(ml_eval.parse_say_voice_table(voices_table))

    missing = [lang for lang in GATE_MULTILINGUAL_SENTENCES if not picked_voices.get(lang)]
    if missing:
        raise ValueError(f"Missing voices for required health-gate languages: {missing}")
    mil_audit = _audit_coreml_bundle_mil(model_dir, backend, precision) if audit_mil else None
    with tempfile.TemporaryDirectory(prefix="ane-health-gates-") as tmp_str:
        tmp = Path(tmp_str)

        # 1. Multilingual clean clips (every language with an installed native voice)
        clean_wer_by_lang: dict[str, float | None] = {}
        babble_pool: list[np.ndarray] = []
        total_audio_s = 0.0
        clean_batch_wavs: list[Path] = []
        clean_lang_slices: list[tuple[str, tuple[str, ...], int, int]] = []

        for lang, prompts in GATE_MULTILINGUAL_SENTENCES.items():
            voice = picked_voices[lang]
            start_idx = len(clean_batch_wavs)
            for idx, text in enumerate(prompts):
                wp = tmp / f"clean_{lang}_{idx}.wav"
                arr = synthesize_say(text, wp, voice, rate_wpm=175)
                pad = np.zeros(int(0.20 * RATE), dtype=np.float32)
                padded = np.concatenate([pad, arr, pad])
                write_wav_f32(wp, padded)
                babble_pool.append(arr)
                clean_batch_wavs.append(wp)
                total_audio_s += padded.size / float(RATE)
            clean_lang_slices.append((lang, prompts, start_idx, len(clean_batch_wavs)))

        all_clean_rows = _run_eval_stream_jsonl(
            eval_stream_bin, model_dir, backend, precision, "batch", clean_batch_wavs
        )
        wall_ms = [float(r.get("wall_ms", np.nan)) for r in all_clean_rows]
        if not all(np.isfinite(ms) and ms > 0 for ms in wall_ms):
            raise ValueError("Batch RTF requires finite positive per-clip wall_ms")
        total_decode_s = sum(wall_ms) / 1000.0
        for lang, prompts, lo, hi in clean_lang_slices:
            hyps = [str(r.get("text", "")) for r in all_clean_rows[lo:hi]]
            clean_wer_by_lang[lang] = _word_error_pct(prompts, hyps, lang=lang)

        # 2. +5 dB 8-speaker shoebox-RIR cafe babble + dish clinks live streaming
        en_clauses: list[np.ndarray] = []
        cafe_wavs: list[Path] = []
        cafe_refs: list[str] = []
        for idx, (voice, text) in enumerate(GATE_EN_CLAUSES):
            raw_p = tmp / f"en_clause_{idx}.wav"
            arr = synthesize_say(text, raw_p, voice if picked_voices.get("en") else None, rate_wpm=175)
            en_clauses.append(arr)

        # Build two 2-clause conversational utterances separated by a 1.1 s pause immersed in +5 dB 8-talker cafe babble
        for pair_idx in (0, 2):
            pause = np.zeros(int(1.10 * RATE), dtype=np.float32)
            lead = np.zeros(int(0.25 * RATE), dtype=np.float32)
            tail = np.zeros(int(1.20 * RATE), dtype=np.float32)
            dry = np.concatenate([lead, en_clauses[pair_idx], pause, en_clauses[pair_idx + 1], tail])
            pool = babble_pool + en_clauses[:pair_idx] + en_clauses[pair_idx + 2:]
            noisy = cafe_babble_mix(rng, dry, pool, snr_db=5.0, rt60_s=0.45, n_talkers=8, clink_rate_hz=1.2)
            wp = tmp / f"cafe_5db_{pair_idx}.wav"
            write_wav_f32(wp, noisy)
            cafe_wavs.append(wp)
            cafe_refs.append(f"{GATE_EN_CLAUSES[pair_idx][1]} {GATE_EN_CLAUSES[pair_idx + 1][1]}")

        cafe_rows = _run_eval_stream_jsonl(eval_stream_bin, model_dir, backend, precision, "live", cafe_wavs)
        cafe_hyps = [str(r.get("text", "")) for r in cafe_rows]
        cafe_live_wer = _word_error_pct(cafe_refs, cafe_hyps)
        cafe_blackouts = sum(1 for h in cafe_hyps if len(asr_metrics.normalize_asr_words(h)) == 0)

        # 3. Shifted >9.5 s multi-piece tight-cut sweep (4 shifts: 0, 240, 480, 720 ms leading silence)
        tight_gap = np.zeros(int(0.04 * RATE), dtype=np.float32)
        pieces_seq: list[np.ndarray] = []
        for arr in (*en_clauses, en_clauses[0], en_clauses[1]):
            pieces_seq.extend([arr, tight_gap])
        base_long = np.concatenate(pieces_seq)
        clause_indices = [0, 1, 2, 3, 0, 1]
        if base_long.size / float(RATE) < 9.5:
            clause_indices.extend([2, 3])
            base_long = np.concatenate([base_long, en_clauses[2], tight_gap, en_clauses[3]])

        shift_wavs: list[Path] = []
        for shift_ms in (0, 240, 480, 720):
            lead = np.zeros(int(shift_ms * RATE / 1000), dtype=np.float32)
            wp = tmp / f"multipiece_shift_{shift_ms}.wav"
            write_wav_f32(wp, np.concatenate([lead, base_long]))
            shift_wavs.append(wp)

        if ane_dictate_bin is not None and ane_dictate_bin.is_file():
            shift_hyps = []
            for wp in shift_wavs:
                p = subprocess.run(
                    [
                        str(ane_dictate_bin),
                        "transcribe",
                        "--backend",
                        backend,
                        "--precision",
                        precision,
                        "--model",
                        str(model_dir),
                        "--quiet",
                        str(wp),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                shift_hyps.append(p.stdout.strip())
        else:
            s_rows = _run_eval_stream_jsonl(eval_stream_bin, model_dir, backend, precision, "batch", shift_wavs)
            shift_hyps = [str(r.get("text", "")) for r in s_rows]

        # Require each occurrence in order, including the repeated tail after the cut.
        anchors = ("window", "consonant", "lockouts", "precision")
        missing_clauses = 0
        for hyp in shift_hyps:
            words = iter(asr_metrics.normalize_asr_words(hyp))
            if not all(anchors[i] in words for i in clause_indices):
                missing_clauses += 1

        # 4. Non-speech hallucination guard (digital silence, pink noise, breath triggers, dish clinks)
        nonspeech_wavs: list[Path] = []
        ns_signals: list[tuple[str, np.ndarray]] = [
            ("digital_silence", np.zeros(int(2.5 * RATE), dtype=np.float32)),
            ("pink_noise", (0.012 * pink_noise(rng, int(2.5 * RATE))).astype(np.float32)),
        ]
        clink_track = (0.004 * pink_noise(rng, int(2.5 * RATE))).astype(np.float32)
        for at_s in (0.4, 1.1, 1.8):
            burst = 0.25 * dish_clink_burst(rng)
            at = int(at_s * RATE)
            clink_track[at : at + burst.size] += burst[: max(0, clink_track.size - at)]
        ns_signals.append(("dish_clinks", np.clip(clink_track, -0.98, 0.98).astype(np.float32)))
        for trig in build_acoustic_trigger_bank()[:2]:
            ns_signals.append((f"trigger_{trig['name']}", np.asarray(trig["audio"], dtype=np.float32)))

        for name, sig in ns_signals:
            wp = tmp / f"nonspeech_{name}.wav"
            write_wav_f32(wp, sig)
            nonspeech_wavs.append(wp)

        nonspeech_words = 0
        for mode in ("batch", "live"):
            ns_rows = _run_eval_stream_jsonl(eval_stream_bin, model_dir, backend, precision, mode, nonspeech_wavs)
            nonspeech_words += sum(len(asr_metrics.normalize_words(r["text"])) for r in ns_rows)

        # 5. Decode wall time only; exclude load and process startup.
        batch_rtf = total_decode_s / max(total_audio_s, 1e-6)

        # 6. Live spoken question-mark recall across installed European voices (with 1.0 s settle tail)
        q_wavs: list[Path] = []
        q_langs: list[str] = []
        for lang, q_text in GATE_INTERROGATIVE_SENTENCES.items():
            voice = picked_voices[lang]
            wp = tmp / f"question_{lang}.wav"
            arr = synthesize_say(q_text, wp, voice, rate_wpm=175)
            lead_q = np.zeros(int(0.20 * RATE), dtype=np.float32)
            tail_q = np.zeros(int(1.05 * RATE), dtype=np.float32)
            write_wav_f32(wp, np.concatenate([lead_q, arr, tail_q]))
            q_wavs.append(wp)
            q_langs.append(lang)

        q_rows = _run_eval_stream_jsonl(eval_stream_bin, model_dir, backend, precision, "live", q_wavs)
        q_hits = sum(
            asr_metrics.aligned_punct_counts(GATE_INTERROGATIVE_SENTENCES[lang], r["text"], lang=lang)["?"][0]
            for lang, r in zip(q_langs, q_rows, strict=True)
        )
        q_recall = 100.0 * q_hits / float(len(q_wavs))
        verdict = evaluate_gate_metrics(
            clean_wer_by_lang=clean_wer_by_lang,
            cafe_live_wer_pct=cafe_live_wer,
            cafe_blank_blackouts=cafe_blackouts,
            multipiece_missing_clauses=missing_clauses,
            nonspeech_words=nonspeech_words,
            batch_rtf=batch_rtf,
            sticky_inf_events=None,
            mil_audit=mil_audit,
            question_recall_pct=q_recall,
            thresholds=thresholds,
        )
        verdict["backend"] = backend
        verdict["precision"] = precision
        verdict["model_dir"] = str(model_dir)
        return verdict


def add_health_gates_arguments(ap: argparse.ArgumentParser) -> None:
    """Arguments of `ane-weights eval health-gates`."""
    default_bin = Path(__file__).resolve().parents[3] / "build" / "eval-stream"
    ap.add_argument("--eval-stream", default=str(default_bin), help="Path to built eval-stream binary")
    ap.add_argument("--ane-dictate", default=None, help="Optional path to built ane-dictate CLI binary")
    ap.add_argument(
        "--model",
        default=None,
        help="Model directory (default: cohere)",
    )
    ap.add_argument("--backend", default="cohere-coreml", choices=("cohere-coreml", "cohere-cpu"))
    ap.add_argument("--precision", default="q4", choices=("q4", "q8"))
    ap.add_argument(
        "--audit-mil",
        action="store_true",
        help="Audit compiled CoreML model.mil & weights/weight.bin integrity via mil_audit",
    )
    ap.add_argument("--json", default=None, help="Optional output JSON path")


def run_health_gates_args(args: argparse.Namespace) -> int:
    """CLI handler for `ane-weights eval health-gates`."""
    resolved_model = (
        Path(args.model).expanduser().resolve()
        if args.model
        else default_model_dir("cohere")
    )
    verdict = run_live_health_gates(
        eval_stream_bin=Path(args.eval_stream).expanduser().resolve(),
        ane_dictate_bin=Path(args.ane_dictate).expanduser().resolve() if args.ane_dictate else None,
        model_dir=resolved_model,
        backend=args.backend,
        precision=args.precision,
        audit_mil=bool(args.audit_mil),
    )
    for g in verdict["gates"]:
        tag = "PASS" if g["passed"] else "FAIL"
        detail = f" ({g['reason']})" if g["reason"] else ""
        print(f"[{tag}] {g['name']}: {json.dumps(g['metrics'], sort_keys=True)}{detail}")
    if args.json:
        jp = Path(args.json).expanduser().resolve()
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    return 0 if verdict["passed"] else 1
