"""Offline custom vocabulary, hotword, and replacement rule learner for Cohere Transcribe 2.0 ASR.

Pure core extraction/merging logic paired with edge I/O (JSONL/TXT parsing, optional headless
Claude or local Ollama extraction, and atomic JSON persistence) matching the exact schema of
``src/asr/cohere/cohere_vocab.cpp`` (``load_vocab_config``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import Any

DEFAULT_BOOST: float = 2.5
DEFAULT_OLLAMA_URL: str = "http://127.0.0.1:11434/api/generate"
DEFAULT_OLLAMA_MODEL: str = "llama3.2"
_CLAUDE_SETTINGS_JSON: str = '{"env":{"CLAUDE_CODE_EXPERIMENTAL_CODE_MODE":"1"}}'

_EDGE_PUNCT: str = ".,;:!?\"'()[]{}"
def _is_ascii_alnum(ch: str) -> bool:
    return ch.isascii() and ch.isalnum()


def _is_ascii_lower(ch: str) -> bool:
    return "a" <= ch <= "z"


def _is_ascii_upper(ch: str) -> bool:
    return "A" <= ch <= "Z"


def _has_camel_or_multi_cap(token: str) -> bool:
    for a, b in zip(token, token[1:], strict=False):
        if _is_ascii_lower(a) and _is_ascii_upper(b):
            return True
    return False


def _is_acronym_token(token: str) -> bool:
    return (
        len(token) >= 2
        and _is_ascii_upper(token[0])
        and _is_ascii_upper(token[1])
        and all(_is_ascii_upper(ch) or ("0" <= ch <= "9") for ch in token[2:])
    )


def _split_hyphen_or_underscore(token: str) -> list[str] | None:
    if "-" not in token and "_" not in token:
        return None
    parts: list[str] = []
    start = 0
    for i, ch in enumerate(token):
        if ch in "-_":
            seg = token[start:i]
            if not seg or not all(_is_ascii_alnum(c) for c in seg):
                return None
            parts.append(seg)
            start = i + 1
    tail = token[start:]
    if not tail or not all(_is_ascii_alnum(c) for c in tail):
        return None
    parts.append(tail)
    return parts if len(parts) >= 2 else None


def _is_alnum_id(token: str) -> bool:
    has_alpha = False
    has_digit = False
    for ch in token:
        if ch.isascii() and ch.isalpha():
            has_alpha = True
        elif "0" <= ch <= "9":
            has_digit = True
        elif ch not in "._+-":
            return False
    return has_alpha and has_digit


def _is_ordinal_token(token: str) -> bool:
    low = token.lower()
    return len(low) >= 3 and low[-2:] in ("st", "nd", "rd", "th") and low[:-2].isascii() and low[:-2].isdigit()


def _is_numeric_range_token(token: str) -> bool:
    parts = _split_hyphen_or_underscore(token)
    return parts is not None and all(p.isascii() and p.isdigit() for p in parts)


def _ends_sentence(raw: str) -> bool:
    trimmed = raw.rstrip("\"')]")
    return bool(trimmed) and trimmed[-1] in ".!?"

_STOPWORDS: frozenset[str] = frozenset(
    """
    a an the and or but nor so yet for of in on at to from by with as into onto upon over under
    above below between among through during before after around about against without within
    i me my mine myself we us our ours ourselves you your yours yourself yourselves
    he him his himself she her hers herself it its itself they them their theirs themselves
    this that these those who whom whose which what where when why how
    am is are was were be been being have has had having do does did doing
    can could will would shall should may might must ought
    not no yes oh well ok okay hi hello hey please thanks thank
    there here now then today tomorrow yesterday
    if else while because since although though unless until
    all any both each few more most other some such own same than too very just also
    """.split()
)

_COMMON_SENTENCE_STARTERS: frozenset[str] = _STOPWORDS | frozenset(
    """
    check compare configure ensure keep make run test use verify
    """.split()
)


class LearnBackend(StrEnum):
    """Supported extraction backends for ``vocab learn``."""

    AUTO = "auto"
    CLAUDE = "claude"
    OLLAMA = "ollama"
    HEURISTIC = "heuristic"


def default_vocab_path() -> Path:
    """Default vocabulary JSON path matching ``src/cli/main.cpp`` (~/.config/ane-dictate/vocab.json)."""
    env = os.environ.get("ANE_DICTATE_VOCAB", "").strip()
    return Path(env) if env else Path.home() / ".config/ane-dictate/vocab.json"


def _validate_boost(value: Any, *, field: str = "boost") -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a non-negative finite number, got {value!r}")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{field} must be a non-negative finite number, got {value!r}")
    return val


def _strip_edge_token(raw: str) -> str:
    tok = raw.strip(_EDGE_PUNCT)
    if tok.endswith(("'s", "\u2019s")) and len(tok) > 2:
        tok = tok[:-2]
    return tok.strip(_EDGE_PUNCT)


def _tokenize_surface(text: str) -> list[tuple[str, bool]]:
    """Returns ``(clean_token, is_sentence_start)`` pairs preserving original casing and inner hyphens."""
    out: list[tuple[str, bool]] = []
    at_start = True
    for raw in text.split():
        clean = _strip_edge_token(raw)
        if clean:
            out.append((clean, at_start))
        at_start = _ends_sentence(raw)
    return out


def _is_domain_token(token: str, *, at_sentence_start: bool = False, text_is_all_caps: bool = False) -> bool:
    """True when ``token`` is a domain term, proper noun, acronym, camelCase, or hyphenated identifier."""
    if len(token) < 2 or _is_ordinal_token(token) or _is_numeric_range_token(token):
        return False
    if _has_camel_or_multi_cap(token):
        return True
    parts = _split_hyphen_or_underscore(token)
    if parts is not None:
        return not all(part.lower() in _STOPWORDS for part in parts)
    if _is_alnum_id(token):
        return True
    if not text_is_all_caps and _is_acronym_token(token):
        return True
    if token[0].isupper() and any(ch.islower() for ch in token[1:]):
        low = token.lower()
        if at_sentence_start:
            return low not in _COMMON_SENTENCE_STARTERS
        return low not in _STOPWORDS
    return False


def _align_word_hunks(raw_words: Sequence[str], corr_words: Sequence[str]) -> list[tuple[list[str], list[str]]]:
    """Finds maximal non-matching ``(raw_span, corr_span)`` hunks via weighted Levenshtein alignment.

    Uses integer costs so stopword-to-stopword substitutions (e.g. ``in`` -> ``on``) align cleanly and
    split adjacent domain hunks, while shared initial letters break ties for ``core ml -> CoreML``.
    """
    n, m = len(raw_words), len(corr_words)
    raw_low = [w.lower() for w in raw_words]
    corr_low = [w.lower() for w in corr_words]

    def sub_cost(ri: int, ci: int) -> tuple[int, int]:
        rl, cl = raw_low[ri], corr_low[ci]
        if rl == cl:
            return (0, 0)
        if raw_words[ri].islower() and rl in _STOPWORDS and corr_words[ci].islower() and cl in _STOPWORDS:
            return (50, 1)
        return (80 if rl and cl and rl[0] == cl[0] else 100, 1)

    dp: list[list[tuple[int, int]]] = [[(0, 0) for _ in range(m + 1)] for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = (100 * i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (100 * j, 0)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sc, ss = sub_cost(i - 1, j - 1)
            c_sub, s_sub = dp[i - 1][j - 1]
            c_del, s_del = dp[i - 1][j]
            c_ins, s_ins = dp[i][j - 1]
            dp[i][j] = min((c_sub + sc, s_sub + ss), (c_del + 100, s_del), (c_ins + 100, s_ins))

    ops: list[tuple[str, int, int]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            sc, ss = sub_cost(i - 1, j - 1)
            prev_diag = dp[i - 1][j - 1]
            if dp[i][j] == (prev_diag[0] + sc, prev_diag[1] + ss):
                if sc == 0:
                    kind = "match"
                elif sc == 50:
                    kind = "stop_sub"
                else:
                    kind = "sub"
                ops.append((kind, i - 1, j - 1))
                i -= 1
                j -= 1
                continue
        if i > 0 and dp[i][j] == (dp[i - 1][j][0] + 100, dp[i - 1][j][1]):
            ops.append(("del", i - 1, -1))
            i -= 1
        else:
            ops.append(("ins", -1, j - 1))
            j -= 1
    ops.reverse()

    hunks: list[tuple[list[str], list[str]]] = []
    cur_raw: list[str] = []
    cur_corr: list[str] = []
    for kind, ri, ci in ops:
        if kind in ("match", "stop_sub"):
            if cur_raw or cur_corr:
                hunks.append((cur_raw, cur_corr))
                cur_raw, cur_corr = [], []
        else:
            if ri >= 0:
                cur_raw.append(raw_words[ri])
            if ci >= 0:
                cur_corr.append(corr_words[ci])
    if cur_raw or cur_corr:
        hunks.append((cur_raw, cur_corr))
    return hunks


def _trim_stopword_edges(wrong: list[str], right: list[str]) -> tuple[list[str], list[str]]:
    """Strips paired leading/trailing lowercase stopwords from multi-word hunks."""
    w = list(wrong)
    r = list(right)
    while len(w) > 1 and len(r) > 1 and w[0].islower() and w[0] in _STOPWORDS and r[0].lower() in _STOPWORDS:
        w.pop(0)
        r.pop(0)
    while len(w) > 1 and len(r) > 1 and w[-1].islower() and w[-1] in _STOPWORDS and r[-1].lower() in _STOPWORDS:
        w.pop()
        r.pop()
    return w, r


def _is_trivial_stopword_diff(wrong: Sequence[str], right: Sequence[str]) -> bool:
    return all(tok.islower() and tok in _STOPWORDS for tok in wrong) and all(
        tok.islower() and tok in _STOPWORDS for tok in right
    )


def parse_correction_records(path: Path | str) -> list[dict[str, str]]:
    """Parses correction records from ``.txt`` or ``.jsonl`` into normalized dicts.

    Accepted formats:
      - ``.jsonl`` / ``.ndjson``: non-blank lines of JSON objects containing either
        ``{"text": "..."}`` or ``{"raw": "...", "corrected": "..."}``.
      - ``.txt`` (default): non-blank, non-``#`` lines containing either ``raw => corrected``
        or plain transcript text.

    Raises ``ValueError`` with file and line context on missing files or malformed entries.
    """
    src = Path(path)
    if not src.is_file():
        raise ValueError(f"Correction input file not found: {src}")

    content = src.read_text(encoding="utf-8")
    is_jsonl = src.suffix.lower() in {".jsonl", ".ndjson"}
    records: list[dict[str, str]] = []

    for lineno, raw_line in enumerate(content.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue

        if is_jsonl:
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{src}:{lineno}: malformed JSONL line: {exc.msg}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{src}:{lineno}: JSONL line must be a JSON object")

            has_pair = "raw" in obj or "corrected" in obj
            has_text = "text" in obj
            if has_pair and not ("raw" in obj and "corrected" in obj):
                raise ValueError(f"{src}:{lineno}: JSONL pair must contain both 'raw' and 'corrected'")
            if has_pair:
                raw_val = obj["raw"]
                corr_val = obj["corrected"]
                if not isinstance(raw_val, str) or not isinstance(corr_val, str):
                    raise ValueError(f"{src}:{lineno}: 'raw' and 'corrected' must be strings")
                raw_s, corr_s = raw_val.strip(), corr_val.strip()
                if not raw_s or not corr_s:
                    raise ValueError(f"{src}:{lineno}: 'raw' and 'corrected' must be non-empty")
                records.append({"raw": raw_s, "corrected": corr_s})
            elif has_text:
                text_val = obj["text"]
                if not isinstance(text_val, str) or not text_val.strip():
                    raise ValueError(f"{src}:{lineno}: 'text' must be a non-empty string")
                records.append({"text": text_val.strip()})
            else:
                raise ValueError(f"{src}:{lineno}: expected 'text' or 'raw'+'corrected' keys")
            continue

        if stripped.startswith("#"):
            continue
        if "=>" in stripped:
            if stripped.count("=>") > 1:
                raise ValueError(f"{src}:{lineno}: multiple '=>' separators in line")
            wrong, right = (part.strip() for part in stripped.split("=>", 1))
            if not wrong or not right:
                raise ValueError(f"{src}:{lineno}: expected 'raw => corrected'")
            records.append({"raw": wrong, "corrected": right})
        else:
            records.append({"text": stripped})

    return records


def heuristic_extract_vocab(
    records: Sequence[dict[str, str]],
    *,
    min_count: int = 1,
    default_boost: float = DEFAULT_BOOST,
) -> dict[str, Any]:
    """Extracts domain hotwords and replacement rules deterministically from correction records."""
    if min_count < 1:
        raise ValueError(f"min_count must be >= 1, got {min_count}")
    boost = _validate_boost(default_boost, field="default_boost")

    hotword_counts: Counter[str] = Counter()
    hotword_surface: dict[str, str] = {}
    rep_counts: Counter[tuple[str, str]] = Counter()

    def register_hotword(token: str) -> None:
        key = token.casefold()
        hotword_counts[key] += 1
        prev = hotword_surface.get(key)
        # Prefer cased/mixed-case representation over plain lowercase.
        if prev is None or (prev.islower() and not token.islower()):
            hotword_surface[key] = token

    for rec in records:
        if "corrected" in rec and "raw" in rec:
            raw_text = rec["raw"]
            corr_text = rec["corrected"]
            corr_tokens_tagged = _tokenize_surface(corr_text)
            raw_tokens = [tok for tok, _ in _tokenize_surface(raw_text)]
            corr_tokens = [tok for tok, _ in corr_tokens_tagged]
            all_caps = bool(corr_text) and not any(ch.islower() for ch in corr_text)

            for tok, at_start in corr_tokens_tagged:
                if _is_domain_token(tok, at_sentence_start=at_start, text_is_all_caps=all_caps):
                    register_hotword(tok)

            for wrong_span, right_span in _align_word_hunks(raw_tokens, corr_tokens):
                wrong_span, right_span = _trim_stopword_edges(wrong_span, right_span)
                if not wrong_span or not right_span:
                    continue
                if len(wrong_span) > 4 or len(right_span) > 4:
                    continue
                if _is_trivial_stopword_diff(wrong_span, right_span):
                    continue
                wrong_phrase = " ".join(w.lower() for w in wrong_span)
                right_phrase = " ".join(right_span)
                if wrong_phrase == right_phrase:
                    continue
                # Skip plain lowercase-to-titlecase diff on common stopwords (e.g. "the" -> "The").
                if wrong_phrase == right_phrase.lower() and all(w.lower() in _STOPWORDS for w in right_span):
                    continue
                rep_counts[(wrong_phrase, right_phrase)] += 1
                register_hotword(right_phrase)

        elif "text" in rec:
            text = rec["text"]
            all_caps = bool(text) and not any(ch.islower() for ch in text)
            for tok, at_start in _tokenize_surface(text):
                if _is_domain_token(tok, at_sentence_start=at_start, text_is_all_caps=all_caps):
                    register_hotword(tok)

    hotwords: list[str] = [
        hotword_surface[key]
        for key, count in hotword_counts.items()
        if count >= min_count
    ]

    hotwords_cf = {h.casefold() for h in hotwords}
    replacements: dict[str, str] = {}
    for (wrong_phrase, right_phrase), count in rep_counts.items():
        if count >= min_count and wrong_phrase not in replacements:
            replacements[wrong_phrase] = right_phrase
            cf = right_phrase.casefold()
            if cf not in hotwords_cf:
                hotwords_cf.add(cf)
                hotwords.append(right_phrase)

    return {
        "boost": boost,
        "hotwords": hotwords,
        "replacements": replacements,
    }


def _strip_code_fences(raw: str) -> str:
    stripped = raw.strip()
    if stripped.startswith("```"):
        nl = stripped.find("\n")
        if nl != -1:
            lang_tag = stripped[3:nl].strip().lower()
            if lang_tag in ("", "json"):
                end_fence = stripped.rfind("\n```")
                if end_fence >= nl and stripped[end_fence + 4 :].strip() == "":
                    return stripped[nl + 1 : end_fence].strip()
    return stripped


def _validate_llm_vocab_payload(raw_text: str, default_boost: float) -> dict[str, Any]:
    """Parses and validates strict ``{"hotwords": [...], "replacements": {...}}`` JSON from an LLM."""
    cleaned = _strip_code_fences(raw_text)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM output is not valid JSON: {exc.msg}") from exc
    if not isinstance(data, dict):
        raise ValueError("LLM output must be a JSON object")

    raw_hotwords = data.get("hotwords", [])
    raw_replacements = data.get("replacements", {})
    if not isinstance(raw_hotwords, list) or not isinstance(raw_replacements, dict):
        raise ValueError("LLM JSON must contain 'hotwords' list and 'replacements' object")

    boost = _validate_boost(data.get("boost", default_boost), field="boost")
    hotwords: list[str | dict[str, Any]] = []
    seen_hw: set[str] = set()

    for entry in raw_hotwords:
        if isinstance(entry, str):
            phrase = entry.strip()
            if phrase and phrase.casefold() not in seen_hw:
                seen_hw.add(phrase.casefold())
                hotwords.append(phrase)
        elif isinstance(entry, dict):
            phrase_raw = entry.get("phrase")
            if not isinstance(phrase_raw, str) or not phrase_raw.strip():
                raise ValueError(f"Invalid hotword object from LLM: {entry!r}")
            phrase = phrase_raw.strip()
            if phrase.casefold() not in seen_hw:
                seen_hw.add(phrase.casefold())
                if "boost" in entry and entry["boost"] is not None:
                    eb = _validate_boost(entry["boost"], field="hotword.boost")
                    hotwords.append({"phrase": phrase, "boost": eb})
                else:
                    hotwords.append(phrase)
        else:
            raise ValueError(f"Invalid hotword element from LLM: {entry!r}")

    replacements: dict[str, str] = {}
    seen_rep_lower: set[str] = set()
    for k, v in raw_replacements.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise ValueError(f"Replacement keys and values must be strings: {k!r}: {v!r}")
        wrong = k.strip().lower()
        right = v.strip()
        if not wrong or not right or wrong == right:
            continue
        if wrong not in seen_rep_lower:
            seen_rep_lower.add(wrong)
            replacements[wrong] = right
            if right.casefold() not in seen_hw:
                seen_hw.add(right.casefold())
                hotwords.append(right)

    return {
        "boost": boost,
        "hotwords": hotwords,
        "replacements": replacements,
    }


def _build_llm_prompt(records: Sequence[dict[str, str]]) -> str:
    serialized = json.dumps(list(records), ensure_ascii=False)
    return (
        "Extract domain-specific ASR hotwords (proper nouns, acronyms, camelCase, hyphenated terms) "
        "and misrecognition replacement rules from these correction records.\n"
        "Ignore trivial lowercase stopword differences.\n"
        'Return ONLY valid JSON with exact schema: {"hotwords": ["Term"], "replacements": {"wrong phrase": "Right"}}.\n'
        f"Records:\n{serialized}\n"
    )


def _invoke_claude(prompt: str, *, claude_bin: str, default_boost: float) -> dict[str, Any]:
    resolved = shutil.which(claude_bin) if Path(claude_bin).name == claude_bin else claude_bin
    if not resolved or not Path(resolved).is_file():
        raise RuntimeError(f"Claude CLI not found: {claude_bin}")
    proc = subprocess.run(
        [resolved, "-p", "--settings", _CLAUDE_SETTINGS_JSON],
        input=prompt,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"claude failed ({proc.returncode}): {proc.stderr.strip()}")
    return _validate_llm_vocab_payload(proc.stdout, default_boost)


def _invoke_ollama(prompt: str, *, ollama_url: str, ollama_model: str, default_boost: float) -> dict[str, Any]:
    body = json.dumps(
        {
            "model": ollama_model,
            "prompt": prompt,
            "stream": False,
            "format": "json",
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        ollama_url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            if getattr(resp, "status", 200) >= 400:
                raise RuntimeError(f"Ollama HTTP {resp.status}")
            payload = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Ollama request failed ({ollama_url}): {exc}") from exc

    response_text = payload.get("response")
    if not isinstance(response_text, str):
        raise ValueError("Ollama JSON response missing 'response' string")
    return _validate_llm_vocab_payload(response_text, default_boost)


def llm_extract_vocab(
    records: Sequence[dict[str, str]],
    *,
    backend: str = "auto",
    default_boost: float = DEFAULT_BOOST,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    claude_bin: str = "claude",
) -> dict[str, Any]:
    """Extracts hotwords and replacements via ``heuristic``, ``claude``, ``ollama``, or ``auto`` fallback."""
    mode = LearnBackend(backend)
    boost = _validate_boost(default_boost, field="default_boost")
    if not records:
        return {"boost": boost, "hotwords": [], "replacements": {}, "backend_used": mode.value}
    if mode is LearnBackend.HEURISTIC:
        return {**heuristic_extract_vocab(records, default_boost=boost), "backend_used": LearnBackend.HEURISTIC.value}

    prompt = _build_llm_prompt(records)
    if mode is LearnBackend.CLAUDE:
        return {
            **_invoke_claude(prompt, claude_bin=claude_bin, default_boost=boost),
            "backend_used": LearnBackend.CLAUDE.value,
        }
    if mode is LearnBackend.OLLAMA:
        return {
            **_invoke_ollama(prompt, ollama_url=ollama_url, ollama_model=ollama_model, default_boost=boost),
            "backend_used": LearnBackend.OLLAMA.value,
        }

    # AUTO: prefer Claude CLI if available, then local Ollama, falling back explicitly to heuristic.
    for cand_name, attempt in (
        (LearnBackend.CLAUDE.value, lambda: _invoke_claude(prompt, claude_bin=claude_bin, default_boost=boost)),
        (
            LearnBackend.OLLAMA.value,
            lambda: _invoke_ollama(prompt, ollama_url=ollama_url, ollama_model=ollama_model, default_boost=boost),
        ),
    ):
        try:
            return {**attempt(), "backend_used": cand_name}
        except (RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            print(f"[vocab-learn] auto: {cand_name} unavailable ({exc}); trying next backend", file=sys.stderr)
            continue
    return {**heuristic_extract_vocab(records, default_boost=boost), "backend_used": LearnBackend.HEURISTIC.value}


def _normalize_hotword_entry(entry: Any) -> tuple[str, float | None]:
    if isinstance(entry, str):
        phrase = entry.strip()
        if not phrase:
            raise ValueError("Hotword phrase cannot be empty")
        return phrase, None
    if isinstance(entry, dict):
        unknown = set(entry) - {"phrase", "boost"}
        if unknown:
            raise ValueError(f"Unknown hotword keys: {sorted(unknown)}")
        phrase_raw = entry.get("phrase")
        if not isinstance(phrase_raw, str) or not phrase_raw.strip():
            raise ValueError(f"Invalid hotword object: {entry!r}")
        phrase = phrase_raw.strip()
        boost = _validate_boost(entry["boost"], field="hotword.boost") if "boost" in entry else None
        return phrase, boost
    raise ValueError(f"Hotword entry must be string or object, got {entry!r}")


def _format_hotword_entry(phrase: str, boost: float | None, default_boost: float) -> str | dict[str, Any]:
    if boost is not None and not math.isclose(boost, default_boost, rel_tol=0.0, abs_tol=1e-9):
        return {"phrase": phrase, "boost": boost}
    return phrase


def merge_vocab_json(existing: dict[str, Any] | None, learned: dict[str, Any]) -> dict[str, Any]:
    """Merges ``learned`` hotwords & replacements onto ``existing`` vocab JSON without duplicates.

    Output strictly matches ``src/asr/cohere/cohere_vocab.cpp`` ``load_vocab_config`` JSON schema:
    ``{"boost": float, "hotwords": [...], "replacements": {...}}``.
    User-customized root/per-phrase boosts and existing replacements are preserved.
    """
    if existing is not None:
        if not isinstance(existing, dict):
            raise ValueError("Existing vocab JSON must be an object")
        unknown = set(existing) - {"boost", "hotwords", "replacements"}
        if unknown:
            raise ValueError(f"Unknown keys in existing vocab JSON: {sorted(unknown)}")

    base_boost = _validate_boost(
        existing["boost"] if existing is not None and "boost" in existing else learned.get("boost", DEFAULT_BOOST),
        field="boost",
    )

    ordered_keys: list[str] = []
    entries: dict[str, tuple[str, float | None]] = {}

    def add_hotword(phrase: str, boost: float | None, *, from_existing: bool) -> None:
        key = phrase.casefold()
        if key not in entries:
            ordered_keys.append(key)
            entries[key] = (phrase, boost)
            return
        if not from_existing:
            return
        # Existing entry takes precedence for both surface and boost.
        entries[key] = (phrase, boost)

    if existing is not None and "hotwords" in existing:
        hw_list = existing["hotwords"]
        if not isinstance(hw_list, list):
            raise ValueError("Existing vocab 'hotwords' must be a list")
        for item in hw_list:
            phrase, boost = _normalize_hotword_entry(item)
            add_hotword(phrase, boost, from_existing=True)

    for item in learned.get("hotwords", ()):
        phrase, boost = _normalize_hotword_entry(item)
        add_hotword(phrase, boost, from_existing=False)

    replacements: dict[str, str] = {}
    seen_rep_lower: set[str] = set()

    if existing is not None and "replacements" in existing:
        rep_map = existing["replacements"]
        if not isinstance(rep_map, dict):
            raise ValueError("Existing vocab 'replacements' must be an object")
        for k, v in rep_map.items():
            if not isinstance(k, str) or not isinstance(v, str):
                raise ValueError("Existing replacement keys and values must be strings")
            wrong, right = k.strip(), v.strip()
            if not wrong or not right:
                raise ValueError("Existing replacement key/value cannot be empty")
            low = wrong.lower()
            if low not in seen_rep_lower:
                seen_rep_lower.add(low)
                replacements[wrong] = right
                add_hotword(right, None, from_existing=True)

    for k, v in learned.get("replacements", {}).items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise ValueError("Learned replacement keys and values must be strings")
        wrong, right = k.strip(), v.strip()
        if not wrong or not right or wrong == right:
            continue
        low = wrong.lower()
        if low not in seen_rep_lower:
            seen_rep_lower.add(low)
            replacements[wrong] = right
            add_hotword(right, None, from_existing=False)

    hotwords_out = [_format_hotword_entry(*entries[key], base_boost) for key in ordered_keys]
    return {
        "boost": base_boost,
        "hotwords": hotwords_out,
        "replacements": replacements,
    }


def atomic_write_vocab_json(path: Path | str, payload: dict[str, Any]) -> None:
    """Writes ``payload`` atomically to ``path`` via temporary file + ``os.replace``."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=dst.parent,
            prefix=f".{dst.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, dst)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _load_existing_vocab(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: malformed existing vocab JSON: {exc.msg}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: existing vocab JSON must be an object")
    return data


def add_vocab_arguments(parser: argparse.ArgumentParser) -> None:
    """Registers ``vocab`` subcommands (``learn``) on ``parser``."""
    sub = parser.add_subparsers(dest="vocab_command", required=True)
    p_learn = sub.add_parser("learn", help="Learn custom hotwords and replacements from correction logs.")
    p_learn.add_argument("--input", required=True, help="Input .txt or .jsonl correction records file.")
    p_learn.add_argument(
        "--vocab",
        default=str(default_vocab_path()),
        help="Target vocab.json path to merge into (default: $ANE_DICTATE_VOCAB or ~/.config/ane-dictate/vocab.json).",
    )
    p_learn.add_argument(
        "--backend",
        default=LearnBackend.AUTO.value,
        choices=tuple(b.value for b in LearnBackend),
        help="Extraction backend: auto (claude -> ollama -> heuristic), claude, ollama, or heuristic.",
    )
    p_learn.add_argument("--min-count", type=int, default=1, help="Minimum occurrence count for heuristic extraction.")
    p_learn.add_argument("--boost", type=float, default=DEFAULT_BOOST, help="Default hotword boost (default: 2.5).")
    p_learn.add_argument("--ollama-model", default=DEFAULT_OLLAMA_MODEL, help="Ollama model name when using ollama.")
    p_learn.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL, help="Ollama generate endpoint URL.")
    mode_group = p_learn.add_mutually_exclusive_group()
    mode_group.add_argument("--dry-run", action="store_true", help="Preview merged vocab without writing --vocab.")
    mode_group.add_argument("--apply", action="store_true", help="Persist merged vocab atomically to --vocab.")
    p_learn.add_argument(
        "--json",
        nargs="?",
        const="-",
        default=None,
        help="Emit JSON output (to stdout with bare --json, or to PATH when provided).",
    )


def run_vocab_command(args: argparse.Namespace) -> int:
    """Executes ``vocab`` CLI subcommands."""
    subcmd = getattr(args, "vocab_command", "learn")
    if subcmd != "learn":
        raise ValueError(f"Unsupported vocab subcommand: {subcmd!r}")

    records = parse_correction_records(Path(args.input))
    backend = LearnBackend(getattr(args, "backend", LearnBackend.AUTO.value))
    boost = float(getattr(args, "boost", DEFAULT_BOOST))
    min_count = int(getattr(args, "min_count", 1))

    if backend is LearnBackend.HEURISTIC:
        learned = {
            **heuristic_extract_vocab(records, min_count=min_count, default_boost=boost),
            "backend_used": LearnBackend.HEURISTIC.value,
        }
    else:
        learned = llm_extract_vocab(
            records,
            backend=backend.value,
            default_boost=boost,
            ollama_model=getattr(args, "ollama_model", DEFAULT_OLLAMA_MODEL),
            ollama_url=getattr(args, "ollama_url", DEFAULT_OLLAMA_URL),
        )
    backend_used = str(learned.get("backend_used", backend.value))

    vocab_path = Path(args.vocab)
    existing = _load_existing_vocab(vocab_path)
    merged = merge_vocab_json(existing, learned)

    dry_run = bool(getattr(args, "dry_run", False))
    should_apply = bool(getattr(args, "apply", False)) or not dry_run
    if should_apply:
        atomic_write_vocab_json(vocab_path, merged)

    report = {
        "input": str(args.input),
        "vocab": str(vocab_path),
        "backend": backend.value,
        "backend_used": backend_used,
        "applied": should_apply,
        "records_count": len(records),
        "learned_hotwords": len(learned["hotwords"]),
        "learned_replacements": len(learned["replacements"]),
        "merged_vocab": merged,
    }

    json_arg = getattr(args, "json", None)
    if json_arg == "-":
        print(json.dumps(report, indent=2, ensure_ascii=False))
    elif json_arg:
        out_p = Path(json_arg)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[vocab-learn] Wrote JSON -> {out_p}")
    else:
        action = "wrote" if should_apply else "dry-run"
        via = backend_used if backend_used == backend.value else f"{backend.value}->{backend_used}"
        print(
            f"[vocab-learn] {action} {vocab_path}: "
            f"{len(merged['hotwords'])} hotwords, {len(merged['replacements'])} replacements "
            f"(from {len(records)} records via {via})"
        )
    return 0


__all__ = [
    "DEFAULT_BOOST",
    "DEFAULT_OLLAMA_MODEL",
    "DEFAULT_OLLAMA_URL",
    "LearnBackend",
    "add_vocab_arguments",
    "atomic_write_vocab_json",
    "default_vocab_path",
    "heuristic_extract_vocab",
    "llm_extract_vocab",
    "merge_vocab_json",
    "parse_correction_records",
    "run_vocab_command",
]
