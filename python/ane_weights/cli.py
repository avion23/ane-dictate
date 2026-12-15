"""Command-line interface for Cohere Transcribe 2.0 CoreML ANE export, corpus auditing, vocab, and evaluation."""

from __future__ import annotations

import argparse
import functools
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

from ane_weights import corpus_audit, tts_corpus, vocab_learn
from ane_weights.cohere import pipeline as cohere_pipeline
from ane_weights.cohere import trace_cli as cohere_trace_cli
from ane_weights.eval import closed_loop, compare, corpus, health_gates, multilingual, quality
from ane_weights.types import Command, EvalCommand

# The daemon latency benchmark is a standard-library script that also runs without this package
# (`python3 bench/latency.py`); `ane-weights bench` loads it from the source or installed share tree.
BENCH_LATENCY_SCRIPT = Path(__file__).resolve().parents[2] / "bench" / "latency.py"


@functools.cache
def _bench_latency() -> ModuleType:
    spec = importlib.util.spec_from_file_location("ane_dictate_bench_latency", BENCH_LATENCY_SCRIPT)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {BENCH_LATENCY_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_parser() -> argparse.ArgumentParser:
    """Builds the CLI argument parser for all live `ane-weights` subcommands."""
    parser = argparse.ArgumentParser(
        description="CoreML ANE export pipeline, corpus auditing, vocab learning, and ASR evaluation for Cohere 2.0."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    cohere_pipeline.add_cohere_pipeline_arguments(
        sub.add_parser(Command.COHERE_PIPELINE.value, help=cohere_pipeline.CLI_DESCRIPTION)
    )
    cohere_trace_cli.add_cohere_trace_arguments(
        sub.add_parser(Command.COHERE_TRACE.value, help=cohere_trace_cli.CLI_DESCRIPTION)
    )
    vocab_learn.add_vocab_arguments(
        sub.add_parser(Command.VOCAB.value, help="Learn custom hotwords and replacements from correction logs.")
    )
    tts_corpus.add_tts_corpus_arguments(sub.add_parser(Command.TTS_CORPUS.value, help=tts_corpus.CLI_DESCRIPTION))
    corpus_audit.add_corpus_audit_arguments(
        sub.add_parser(Command.CORPUS_AUDIT.value, help=corpus_audit.CLI_DESCRIPTION)
    )

    p_eval = sub.add_parser(
        Command.EVAL.value, help="Score eval-stream transcripts on a synthesized suite or a public corpus."
    )
    eval_sub = p_eval.add_subparsers(dest="eval_command", required=True)
    quality.add_quality_arguments(eval_sub.add_parser(EvalCommand.QUALITY.value, help=quality.CLI_DESCRIPTION))
    closed_loop.add_closed_loop_arguments(
        eval_sub.add_parser(EvalCommand.CLOSED_LOOP.value, help=closed_loop.CLI_DESCRIPTION)
    )
    multilingual.add_multilingual_arguments(
        eval_sub.add_parser(
            EvalCommand.MULTILINGUAL.value,
            help="Multilingual, DE/EN code-switching and custom-vocabulary jargon suite via eval-stream.",
        )
    )
    corpus.add_corpus_arguments(eval_sub.add_parser(EvalCommand.CORPUS.value, help=corpus.CLI_DESCRIPTION))
    health_gates.add_health_gates_arguments(
        eval_sub.add_parser(EvalCommand.HEALTH_GATES.value, help=health_gates.CLI_DESCRIPTION)
    )
    compare.add_compare_arguments(eval_sub.add_parser(EvalCommand.COMPARE.value, help=compare.CLI_DESCRIPTION))

    p_bench = sub.add_parser(
        Command.BENCH.value, help="End-to-end daemon latency benchmark with an optional regression gate."
    )
    if BENCH_LATENCY_SCRIPT.is_file():
        _bench_latency().add_bench_arguments(p_bench)
    else:
        p_bench.description = f"Unavailable: {BENCH_LATENCY_SCRIPT} not found (run from a source checkout)."
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint dispatching across cohere-pipeline, vocab, tts-corpus, corpus-audit, eval, and bench."""
    args = build_parser().parse_args(argv)
    cmd = Command(args.command)

    match cmd:
        case Command.COHERE_PIPELINE:
            return cohere_pipeline.run_cohere_pipeline_args(args)
        case Command.COHERE_TRACE:
            return cohere_trace_cli.run_cohere_trace_args(args)
        case Command.VOCAB:
            return vocab_learn.run_vocab_command(args)
        case Command.TTS_CORPUS:
            return tts_corpus.run_tts_corpus_args(args)
        case Command.CORPUS_AUDIT:
            return corpus_audit.run_corpus_audit_args(args)
        case Command.EVAL:
            match EvalCommand(args.eval_command):
                case EvalCommand.QUALITY:
                    return quality.run_quality_args(args)
                case EvalCommand.CLOSED_LOOP:
                    return closed_loop.run_closed_loop_args(args)
                case EvalCommand.MULTILINGUAL:
                    return multilingual.run_multilingual(args)
                case EvalCommand.CORPUS:
                    return corpus.run_corpus_args(args)
                case EvalCommand.HEALTH_GATES:
                    return health_gates.run_health_gates_args(args)
                case EvalCommand.COMPARE:
                    return compare.run_compare_args(args)
        case Command.BENCH:
            if not BENCH_LATENCY_SCRIPT.is_file():
                print(f"[bench] {BENCH_LATENCY_SCRIPT} not found: run from a source checkout", file=sys.stderr)
                return 2
            return _bench_latency().run_bench_args(args)


if __name__ == "__main__":
    raise SystemExit(main())
