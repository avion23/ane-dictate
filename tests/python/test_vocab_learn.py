"""Unit tests for offline vocabulary & replacement learning (ane_weights.vocab_learn)."""

from __future__ import annotations

import argparse
import http.server
import json
import threading
from pathlib import Path
from typing import Any

import pytest

from ane_weights import vocab_learn as vl


def test_parse_correction_records_txt_and_jsonl(tmp_path: Path) -> None:
    txt_file = tmp_path / "corrections.txt"
    txt_file.write_text(
        "# comment line\n"
        "\n"
        "Parakeet uses CoreML and LayerNorm.\n"
        "paracade => Parakeet\n"
        "cast relics => Kestrelix\n",
        encoding="utf-8",
    )
    txt_recs = vl.parse_correction_records(txt_file)
    assert txt_recs == [
        {"text": "Parakeet uses CoreML and LayerNorm."},
        {"raw": "paracade", "corrected": "Parakeet"},
        {"raw": "cast relics", "corrected": "Kestrelix"},
    ]

    jsonl_file = tmp_path / "corrections.jsonl"
    jsonl_file.write_text(
        json.dumps({"text": "Run ane-dictate with GPTQ."}) + "\n"
        + "\n"
        + json.dumps({"raw": "ane dictate is fast", "corrected": "ane-dictate is fast"}) + "\n",
        encoding="utf-8",
    )
    jsonl_recs = vl.parse_correction_records(jsonl_file)
    assert jsonl_recs == [
        {"text": "Run ane-dictate with GPTQ."},
        {"raw": "ane dictate is fast", "corrected": "ane-dictate is fast"},
    ]


def test_parse_correction_records_errors_on_missing_and_malformed(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not found"):
        vl.parse_correction_records(tmp_path / "does_not_exist.jsonl")

    bad_jsonl = tmp_path / "bad.jsonl"
    bad_jsonl.write_text('{"text": "ok"}\n{not valid json\n', encoding="utf-8")
    with pytest.raises(ValueError, match="bad.jsonl:2: malformed JSONL"):
        vl.parse_correction_records(bad_jsonl)

    bad_keys = tmp_path / "bad_keys.jsonl"
    bad_keys.write_text('{"foo": "bar"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="expected 'text' or 'raw'"):
        vl.parse_correction_records(bad_keys)

    bad_txt = tmp_path / "bad.txt"
    bad_txt.write_text("a => b => c\n", encoding="utf-8")
    with pytest.raises(ValueError, match="multiple '=>'"):
        vl.parse_correction_records(bad_txt)


def test_heuristic_extract_vocab_domain_tokens_and_diffs() -> None:
    records = [
        {"text": "Parakeet and CoreML accelerate LayerNorm with GPTQ in ane-dictate."},
        {"raw": "a paracade model on the cast relics server", "corrected": "the Parakeet model in a Kestrelix server"},
        {"raw": "run ane dictate in core ml", "corrected": "run ane-dictate on CoreML"},
    ]
    learned = vl.heuristic_extract_vocab(records, min_count=1, default_boost=3.0)
    assert learned["boost"] == 3.0

    hw_set = set(learned["hotwords"])
    for expected in ("Parakeet", "CoreML", "ane-dictate", "Kestrelix", "LayerNorm", "GPTQ"):
        assert expected in hw_set

    reps = learned["replacements"]
    assert reps["paracade"] == "Parakeet"
    assert reps["cast relics"] == "Kestrelix"
    assert reps["ane dictate"] == "ane-dictate"
    assert reps["core ml"] == "CoreML"
    # Trivial lowercase stopword diffs must not appear in replacements.
    assert "a" not in reps
    assert "the" not in reps
    assert "in" not in reps
    assert "on" not in reps

    # min_count=2 drops singletons while keeping repeated terms/rules.
    repeated = vl.heuristic_extract_vocab(
        [
            {"raw": "paracade", "corrected": "Parakeet"},
            {"raw": "paracade", "corrected": "Parakeet"},
            {"text": "SingletonTerm"},
        ],
        min_count=2,
    )
    assert "Parakeet" in repeated["hotwords"]
    assert "SingletonTerm" not in repeated["hotwords"]
    assert repeated["replacements"] == {"paracade": "Parakeet"}


def test_llm_extract_vocab_backends_and_auto_fallback(tmp_path: Path) -> None:
    records = [{"raw": "cast relics uses paracade", "corrected": "Kestrelix uses Parakeet"}]

    # 1. Explicit heuristic backend
    heur = vl.llm_extract_vocab(records, backend="heuristic", default_boost=2.5)
    assert heur["replacements"]["cast relics"] == "Kestrelix"
    assert "Parakeet" in heur["hotwords"]

    # 2. Explicit claude backend via executable script verifying flags and stdin prompt delivery
    args_log = tmp_path / "claude_args.json"
    stdin_log = tmp_path / "claude_stdin.txt"
    fake_claude = tmp_path / "claude"
    fake_claude.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        f"open({str(args_log)!r}, 'w').write(json.dumps(sys.argv[1:]))\n"
        f"open({str(stdin_log)!r}, 'w').write(sys.stdin.read())\n"
        "print('```json\\n{\"hotwords\": [\"Parakeet\", \"Kestrelix\"], "
        "\"replacements\": {\"cast relics\": \"Kestrelix\"}}\\n```')\n",
        encoding="utf-8",
    )
    fake_claude.chmod(0o755)

    res_claude = vl.llm_extract_vocab(records, backend="claude", claude_bin=str(fake_claude))
    invoked_args = json.loads(args_log.read_text(encoding="utf-8"))
    assert invoked_args == ["-p", "--settings", '{"env":{"CLAUDE_CODE_EXPERIMENTAL_CODE_MODE":"1"}}']
    assert "Kestrelix uses Parakeet" in stdin_log.read_text(encoding="utf-8")
    assert res_claude["backend_used"] == "claude"
    assert res_claude["hotwords"] == ["Parakeet", "Kestrelix"]
    assert res_claude["replacements"] == {"cast relics": "Kestrelix"}

    # Bad JSON from explicit claude must raise, whereas auto falls back cleanly.
    bad_claude = tmp_path / "bad_claude"
    bad_claude.write_text("#!/bin/sh\necho 'not-json'\n", encoding="utf-8")
    bad_claude.chmod(0o755)
    with pytest.raises(ValueError, match="not valid JSON"):
        vl.llm_extract_vocab(records, backend="claude", claude_bin=str(bad_claude))

    # 3. Ollama backend via real local HTTP server
    received: list[dict[str, Any]] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            received.append(json.loads(self.rfile.read(length).decode("utf-8")))
            resp_body = json.dumps(
                {
                    "response": json.dumps(
                        {"hotwords": ["CoreML"], "replacements": {"core ml": "CoreML"}}
                    )
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_body)))
            self.end_headers()
            self.wfile.write(resp_body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        res_ollama = vl.llm_extract_vocab(
            records,
            backend="ollama",
            ollama_url=f"http://127.0.0.1:{port}/api/generate",
            ollama_model="test-model",
        )
    finally:
        server.shutdown()
        server.server_close()

    assert received[0]["format"] == "json"
    assert received[0]["model"] == "test-model"
    assert res_ollama["hotwords"] == ["CoreML"]
    assert res_ollama["replacements"] == {"core ml": "CoreML"}

    # Unreachable Ollama: explicit raises, auto falls back to heuristic.
    unreachable = f"http://127.0.0.1:{port}/api/generate"
    with pytest.raises(RuntimeError, match="Ollama request failed"):
        vl.llm_extract_vocab(records, backend="ollama", ollama_url=unreachable)

    auto_fallback = vl.llm_extract_vocab(
        records,
        backend="auto",
        claude_bin=str(tmp_path / "missing_claude"),
        ollama_url=unreachable,
    )
    assert auto_fallback["backend_used"] == "heuristic"
    assert auto_fallback["replacements"]["cast relics"] == "Kestrelix"
    assert "Parakeet" in auto_fallback["hotwords"]


def test_merge_vocab_json_preserves_custom_boosts_and_dedups() -> None:
    existing = {
        "boost": 3.25,
        "hotwords": [
            {"phrase": "CoreML", "boost": 4.5},
            "Parakeet",
        ],
        "replacements": {
            "paracade": "Parakeet",
        },
    }
    learned = {
        "boost": 2.5,
        "hotwords": ["coreml", "Parakeet", "Kestrelix", "GPTQ"],
        "replacements": {
            "PARACADE": "ParakeetOverrideShouldLose",
            "cast relics": "Kestrelix",
            "ane dictate": "ane-dictate",
        },
    }

    merged = vl.merge_vocab_json(existing, learned)
    assert set(merged) == {"boost", "hotwords", "replacements"}
    assert merged["boost"] == 3.25
    assert merged["hotwords"] == [
        {"phrase": "CoreML", "boost": 4.5},
        "Parakeet",
        "Kestrelix",
        "GPTQ",
        "ane-dictate",
    ]
    assert merged["replacements"] == {
        "paracade": "Parakeet",
        "cast relics": "Kestrelix",
        "ane dictate": "ane-dictate",
    }


def test_atomic_write_and_cli_roundtrip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    inp = tmp_path / "notes.txt"
    inp.write_text("ane dictate => ane-dictate\nUse LayerNorm with GPTQ.\n", encoding="utf-8")
    vocab_p = tmp_path / "nested" / "vocab.json"

    ap = argparse.ArgumentParser()
    vl.add_vocab_arguments(ap)

    # 1. --dry-run does not create vocab.json
    dry_args = ap.parse_args(
        ["learn", "--input", str(inp), "--vocab", str(vocab_p), "--backend", "heuristic", "--dry-run", "--json"]
    )
    assert vl.run_vocab_command(dry_args) == 0
    assert not vocab_p.exists()
    dry_out = json.loads(capsys.readouterr().out)
    assert dry_out["applied"] is False
    assert "ane-dictate" in dry_out["merged_vocab"]["hotwords"]

    # 2. --apply writes atomically and leaves no temp files
    apply_args = ap.parse_args(
        ["learn", "--input", str(inp), "--vocab", str(vocab_p), "--backend", "heuristic", "--apply"]
    )
    assert vl.run_vocab_command(apply_args) == 0
    assert vocab_p.is_file()
    leftovers = [p for p in vocab_p.parent.iterdir() if p.name != "vocab.json"]
    assert leftovers == []

    loaded = json.loads(vocab_p.read_text(encoding="utf-8"))
    assert set(loaded) == {"boost", "hotwords", "replacements"}
    assert loaded["replacements"] == {"ane dictate": "ane-dictate"}
    assert {"ane-dictate", "LayerNorm", "GPTQ"} <= set(loaded["hotwords"])
