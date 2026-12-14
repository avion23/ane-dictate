"""Evaluation suites scored against ``eval-stream``: ``quality``, ``closed_loop``, ``multilingual`` and ``corpus``.

The names of the multilingual, code-switching and custom-vocabulary suite are re-exported here; the public-corpus
evaluator (``ane-weights eval corpus``) is the module ``ane_weights.eval.corpus``.
"""

from __future__ import annotations

from ane_weights.eval.multilingual import (
    CLEAN_CONTROL_PROMPTS,
    CODESWITCH_PROMPTS,
    JARGON_PROMPTS,
    JARGON_TERMS,
    LANGUAGE_PROMPTS,
    TARGET_LANGUAGES,
    SayVoice,
    add_multilingual_arguments,
    build_default_jargon_vocab,
    build_multilingual_manifest,
    compute_jargon_recall,
    compute_token_retention,
    count_clean_jargon_false_insertions,
    count_false_insertions_on_silence,
    evaluate_multilingual,
    parse_say_voice_table,
    probe_say_voices,
    run_multilingual,
    select_voices_by_language,
)
from ane_weights.eval.runner import invoke_eval_stream

__all__ = [
    "CLEAN_CONTROL_PROMPTS",
    "CODESWITCH_PROMPTS",
    "JARGON_PROMPTS",
    "JARGON_TERMS",
    "LANGUAGE_PROMPTS",
    "TARGET_LANGUAGES",
    "SayVoice",
    "add_multilingual_arguments",
    "build_default_jargon_vocab",
    "build_multilingual_manifest",
    "compute_jargon_recall",
    "compute_token_retention",
    "count_clean_jargon_false_insertions",
    "count_false_insertions_on_silence",
    "evaluate_multilingual",
    "invoke_eval_stream",
    "parse_say_voice_table",
    "probe_say_voices",
    "run_multilingual",
    "select_voices_by_language",
]
