#!/usr/bin/env python3
"""Mechanical enforcement of CODING_RULES.md invariants across C++, Python, shell scripts, and git hooks."""

from __future__ import annotations

import ast
import os
import posixpath
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
EXPORT_ROOT = REPO_ROOT / "export"
PYTHON_ROOT = REPO_ROOT / "python"
TOOLS_ROOT = REPO_ROOT / "tools"
TESTS_ROOT = REPO_ROOT / "tests"
SCRIPTS_ROOT = REPO_ROOT / "scripts"
GITHOOKS_ROOT = REPO_ROOT / ".githooks"
BENCH_ROOT = REPO_ROOT / "bench"

CPP_EXTENSIONS = frozenset({".hpp", ".h", ".cpp", ".mm", ".c", ".m"})

# Tier 1: Always forbidden across src/, tools/, and tests/ (unscoped locks, CVs, semaphores, rwlocks, spins, flock).
FORBIDDEN_SYNC_ALWAYS_PATTERN = re.compile(
    r"\b(?:"
    r"std::(?:(?:recursive_|shared_)(?:timed_)?mutex|timed_mutex|"
    r"unique_lock|shared_lock|"
    r"condition_variable(?:_any)?|"
    r"(?:counting|binary)_semaphore|latch|barrier)|"
    r"pthread_(?:mutex|rwlock|cond|spin)\w*|"
    r"os_unfair_(?:recursive_)?lock\w*|OSAllocatedUnfairLock|OSSpinLock\w*|"
    r"NSLock|NSRecursiveLock|NSCondition(?:Lock)?|"
    r"DispatchSemaphore|dispatch_semaphore_\w+|"
    r"sem_(?:wait|open|init)"
    r")\b|@synchronized\b|\bflock\s*\("
)
# Tier 2: Also forbidden on real-time/hot paths in src/ (cold paths src/daemon/, src/cli/, tools/, tests/ may use
# scoped std::mutex + std::scoped_lock/std::lock_guard only).
FORBIDDEN_RT_LOCK_PATTERN = re.compile(r"\bstd::(?:mutex|scoped_lock|lock_guard)\b")
HOT_LOCK_FREE_PREFIXES = ("src/core/", "src/ane/", "src/ffi/", "src/asr/", "src/platform/")
MANUAL_LOCK_METHOD_PATTERN = re.compile(r"(?:\.|->)(?:try_)?(?:un)?lock\s*\(")
# Tier 3: Busy-spin yield loops forbidden in src/ and tools/.
FORBIDDEN_YIELD_PATTERN = re.compile(r"\b(?:std::this_thread::yield|sched_yield|pthread_yield)\s*\(")
# Production regex ban in src/.
FORBIDDEN_REGEX_PATTERN = re.compile(
    r"#\s*include\s*<regex>|"
    r"\b(?:std::(?:w?regex|s?match|c?match|regex_(?:match|search|replace))|NSRegularExpression)\b|"
    r"\bregcomp\s*\("
)

INCLUDE_DIRECTIVE_PATTERN = re.compile(r'^\s*#\s*(?:include|import)\s*([<"])([^">]+)[">]', re.MULTILINE)
ANE_BANNED_APPLE_FRAMEWORK_PREFIXES = (
    "CoreML/",
    "Metal/",
    "AudioToolbox/",
    "CoreAudio/",
    "AVFoundation/",
    "Foundation/",
    "CoreFoundation/",
    "AppKit/",
    "ApplicationServices/",
    "CoreGraphics/",
    "Carbon/",
    "Security/",
    "QuartzCore/",
    "IOSurface/",
    "Network/",
    "Accelerate/",
    "dispatch/",
    "objc/",
)
CORE_BANNED_SYSTEM_PREFIXES = (
    *ANE_BANNED_APPLE_FRAMEWORK_PREFIXES,
    "os/",
    "mach/",
    "sys/event.h",
    "pthread.h",
    "pthread/",
)
FORBIDDEN_DAG_BY_LAYER: dict[str, set[str]] = {
    "core": {"ane", "asr", "ffi", "platform", "daemon", "cli"},
    "ane": {"asr", "ffi", "platform", "daemon", "cli"},
    "asr": {"ffi", "platform", "daemon", "cli"},
    "ffi": {"platform", "daemon", "cli"},
    "platform": {"ane", "asr", "ffi", "daemon", "cli"},
    "daemon": {"ffi", "cli"},
    "cli": {"ffi"},
}
FSM_DEFAULT_PATTERN = re.compile(r"\bdefault\s*:")
WALL_CLOCK_PATTERN = re.compile(
    r"\b(?:system_clock|gettimeofday|CFAbsoluteTimeGetCurrent|NSDate|CLOCK_REALTIME|timespec_get)\b"
    r"|(?<!\.)(?<!->)\btime\s*\("
)
FFI_BANNED_CPP_HEADER_PATTERN = re.compile(
    r"^\s*#\s*include\s*<(?:"
    r"c(?:stdint|stddef|stdbool|stdio|stdlib|string|math|errno|limits|float|inttypes|ctype|time|assert)|"
    r"atomic|memory|optional|vector|string|string_view|array|functional|thread|chrono|utility|"
    r"algorithm|type_traits|stdexcept|iostream|fstream|sstream|span|variant|tuple|map|unordered_map|"
    r"set|unordered_set|system_error|limits|new|numeric|iterator|filesystem|ranges|format"
    r")>",
    re.MULTILINE,
)
FFI_BANNED_HPP_INCLUDE_PATTERN = re.compile(r'^\s*#\s*include\s*[<"][^>"]+\.hpp[>"]', re.MULTILINE)
FFI_BANNED_CPP_TOKENS = ("namespace ", "std::", "class ", "template<", "template <", "<vector>", "<string>")
SILENT_FALLBACK_SHELL_PATTERN = re.compile(r"\|\|\s*(?:true\b|:)|;\s*true\b")
STRICT_SHELL_HEADER_PATTERN = re.compile(r"^\s*set\s+-euo\s+pipefail\b", re.MULTILINE)
_SHELL_TOKEN_RE = re.compile(r"""'(?:\\.|[^'])*'|"(?:\\.|[^"\\])*"|(?:^|(?<=[\s;|&()]))#[^\n]*""")
SIGPIPE_GREP_Q_SHELL_PATTERN = re.compile(
    r"(?<!\|)\|(?:&|(?!\|))\s*(?:command\s+)?grep\b[^|;&]*?(?:\s-[A-Za-z]*q[A-Za-z]*\b|\s--(?:quiet|silent)\b)"
)
SIGPIPE_HEAD_SHELL_PATTERN = re.compile(r"(?<!\|)\|(?:&|(?!\|))\s*(?:command\s+)?head\b")
STATIC_TMP_PATH_PATTERN = re.compile(r"(?<![A-Za-z0-9_./-])(?:/private)?/tmp/([^\s\"'`;|&<>()}]+)")

# Rule 1 violation-identity baseline for file/namespace-scope mutable globals in src/:
#   {(repo_relpath, symbol): "justification"}
# Enforcement law: V_candidate <= set(MUTABLE_GLOBAL_BASELINE) (zero new mutable globals allowed).
# Currently empty because src/ has zero file/namespace-scope mutable globals.
MUTABLE_GLOBAL_BASELINE: dict[tuple[str, str], str] = {}

# Rule 2 repo-wide catch-all `default:` ratchet across all production C/C++/ObjC++ files in src/:
#   {repo_relpath: max_allowed_default_labels}
# Only non-enum byte/integer parsers and open Apple C enums (CGEventType) may appear here; every internal
# `enum class` switch across src/ must remain exhaustive with 0 `default:` catch-alls.
DEFAULT_LABEL_BASELINE: dict[str, int] = {
    "src/platform/macos.cpp": 1,        # Open Apple C enum CGEventType switch
}

# Rule 5 sleep-polling baseline in src/:
#   {(repo_relpath, sleep_fn): "justification"}
# Prevents LLMs from replacing banned mutexes/condition_variables with sleep_for() polling loops.
SLEEP_CALL_PATTERN = re.compile(r"\b(sleep_for|sleep_until|nanosleep|usleep|sleep)\s*\(")
SLEEP_CALL_BASELINE: dict[tuple[str, str], str] = {}

FORBIDDEN_LOW_QOS_PATTERN = re.compile(
    r"\b(?:"
    r"QOS_CLASS_(?:BACKGROUND|UTILITY|DEFAULT|UNSPECIFIED)|"
    r"DISPATCH_QUEUE_PRIORITY_(?:LOW|BACKGROUND|DEFAULT)|"
    r"PRIO_DARWIN_BG"
    r")\b"
)
_NS_OBSERVER_ADD_RE = re.compile(r"\baddObserverForName\s*:")
_NS_OBSERVER_REM_RE = re.compile(r"\bremoveObserver\s*:")
_CF_OBSERVER_ADD_RE = re.compile(r"\bCFNotificationCenterAddObserver\s*\(")
_CF_OBSERVER_REM_RE = re.compile(r"\bCFNotificationCenterRemoveObserver\s*\(")

# Canonical single-source-of-truth C++ DRY rules: map regex of banned duplicate helper definitions to
# (allowed_relpaths_frozenset, guidance_message).
CPP_DRY_SINGLE_SOURCE_RULES: tuple[tuple[re.Pattern[str], frozenset[str], str], ...] = (
    (
        re.compile(r"\b(?:prec_tag|precision_tag|precision_str)\s*\("),
        frozenset(),
        "use dictate::precision_name / dictate::coreml_subdir_name from src/core/types.hpp",
    ),
    (
        re.compile(r"\b(?:utf8_seq_len|append_utf8_codepoint|format_json_string)\s*\("),
        frozenset({"src/core/utf8.hpp"}),
        "keep UTF-8 / JSON-string primitives centralized in src/core/utf8.hpp",
    ),
    (
        re.compile(r"\bclass\s+JsonReader\b"),
        frozenset({"src/core/json.hpp"}),
        "use dictate::JsonReader from src/core/json.hpp",
    ),
    (
        re.compile(r"\bvoiced_cell_var\s*\("),
        frozenset(),
        "use dictate::cell_variance_10ms from src/core/audio_io.hpp",
    ),
    (
        re.compile(
            r"(?<!::)\b(?:is_finite_f32|sanitize_unit_f32|rms_unit_f32)\s*\([^();{}]*\)\s*"
            r"(?:noexcept\s*)?(?:DICTATE_NONBLOCKING\s*)?\{"
        ),
        frozenset({"src/core/realtime.hpp"}),
        "keep RT float/RMS primitives centralized in src/core/realtime.hpp",
    ),
    (
        re.compile(r"\bkAXTrustedCheckOptionPrompt\b"),
        frozenset({"src/platform/macos.cpp"}),
        "keep kAXTrustedCheckOptionPrompt inside prompt_accessibility() in src/platform/macos.cpp",
    ),
    (
        re.compile(r"(?<!bool\s)\bprompt_accessibility\s*\("),
        frozenset({"src/daemon/ports.hpp"}),
        "call prompt_accessibility() only lazily via LiveOutputPort::prompt_trust() on user dictation intent",
    ),
    (
        re.compile(
            r"#\s*include\s*<(?:cctype|ctype\.h)>"
            r"|\bstd::(?:to(?:lower|upper)|is(?:alpha|alnum|digit|xdigit|space|blank|lower|upper|print|cntrl|punct))\s*\("
        ),
        frozenset(),
        "use constexpr ASCII/UTF-8 helpers in src/core/types.hpp and src/core/utf8.hpp (zero <cctype>)",
    ),
    (
        re.compile(r"\.rfind\s*\([^;()]*,\s*0u?\s*\)"),
        frozenset(),
        "use dictate::starts_with from src/core/types.hpp instead of .rfind(..., 0)",
    ),
    (
        re.compile(
            r"(?<!::)\b(?:fold_ascii_lower|starts_ascii_upper|equals_ascii_ci|byte_to_hex)\s*\([^();{}]*\)\s*"
            r"(?:noexcept\s*)?\{"
        ),
        frozenset({"src/core/types.hpp"}),
        "keep ASCII/hex constexpr primitives centralized in src/core/types.hpp",
    ),
)

REQUIRED_NONBLOCKING_SIGNATURES: dict[str, tuple[str, ...]] = {
    "core/realtime.hpp": ("is_finite_f32", "sanitize_unit_f32", "rms_unit_f32"),
    "core/utf8.hpp": ("utf8_seq_len", "decode_utf8", "decode_utf8_advance", "decode_utf8_last"),
    "core/audio_io.hpp": ("process", "reset"),
    "core/spsc_queue.hpp": (
        "bounded_cursor_distance",
        "empty",
        "size",
        "push",
        "push_sanitized",
        "drain_raw",
        "discard_all",
        "discard_up_to",
    ),
    "core/diag_trace.hpp": (
        "diag_kind_name",
        "is_diag_milestone",
        "record",
        "clear",
        "total_recorded",
        "overwritten_count",
    ),
    "platform/hud.hpp": ("set_level", "set_decidedness"),
    "platform/recorder.hpp": (
        "ingest_samples",
        "set_level_callback",
        "clear_level_callback",
        "dispatch_level",
        "peak",
        "dropped_samples",
        "recovery_count",
        "capture_state",
        "ingest_f32",
        "ingest_pcm16",
    ),
    "ffi/dictate_ffi.h": (
        "dictate_sample_rate",
        "dictate_speech_gate_rms",
        "dictate_level_emit_interval_ms",
        "dictate_live_tick_samples",
        "dictate_window_cap_samples",
        "dictate_next_tick_sample",
        "dictate_hpf_reset",
        "dictate_hpf_process_block",
        "dictate_hpf_process_pcm16le_block",
        "dictate_poll_gate_is_open",
        "dictate_poll_gate_audio_arrived",
        "dictate_poll_gate_telemetry",
        "dictate_consume_pending_samples",
        "dictate_poll_gate_closed_discarded",
        "dictate_poll_gate_poll_finished",
        "dictate_poll_gate_close",
        "dictate_speech_ring_push",
        "dictate_speech_ring_drain",
        "dictate_speech_ring_dropped",
        "dictate_speech_ring_reset",
        "dictate_engine_is_model_loaded",
        "dictate_engine_is_streaming",
        "dictate_engine_stream_id",
        "dictate_engine_available_samples",
        "dictate_engine_write_cursor",
        "dictate_engine_dropped_samples",
        "dictate_engine_stream_dropped_samples",
        "dictate_engine_current_segment_epoch",
        "dictate_engine_push_audio",
        "dictate_engine_push_for_stream",
        "dictate_engine_reset_segment",
        "dictate_diag_trace_record",
        "dictate_diag_trace_clear",
        "dictate_diag_trace_total_recorded",
    ),
}

# Single-pass C/C++/ObjC comment stripper: matches raw string literals, double/single-quoted literals,
# and // or /* ... */ comments in one regex pass so comment tokens inside strings are preserved and
# stripped comments keep exact newline counts for line-accurate diagnostics.
_CPP_TOKEN_RE = re.compile(
    r'(?P<str>(?:u8|u|U|L)?R"([^\s()\\]{0,16})\([\s\S]*?\)\2"'
    r'|"(?:\\[\s\S]|[^"\\])*"'
    r"|'(?:\\[\s\S]|[^'\\])*')"
    r"|(?P<comment>//[^\n]*|/\*[\s\S]*?\*/)"
)
_CPP_MASK_WITH_INC_RE = re.compile(
    r'(?P<inc>#[ \t]*(?:include|import)[ \t]*"[^"\n]*")'
    r'|(?P<str>(?:u8|u|U|L)?R"([^\s()\\]{0,16})\([\s\S]*?\)\3"'
    r'|"(?:\\[\s\S]|[^"\\])*"'
    r"|'(?:\\[\s\S]|[^'\\])*')"
    r"|(?P<comment>//[^\n]*|/\*[\s\S]*?\*/)"
)
_PP_DIRECTIVE_RE = re.compile(r"^[ \t]*#(?:[^\n\\]|\\(?:\r?\n|.))*", re.MULTILINE)


def _strip_cpp_comments(source: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        comment = match.group("comment")
        if comment is not None:
            return "\n" * comment.count("\n")
        return match.group(0)

    return _CPP_TOKEN_RE.sub(_repl, source)


def _strip_cpp_comments_and_strings(source: str, *, preserve_include_quotes: bool = False) -> str:
    """Strip comments and blank string/char literal contents while preserving exact newline counts."""
    pattern = _CPP_MASK_WITH_INC_RE if preserve_include_quotes else _CPP_TOKEN_RE

    def _repl(match: re.Match[str]) -> str:
        if preserve_include_quotes and match.group("inc") is not None:
            return match.group(0)
        comment = match.group("comment")
        if comment is not None:
            return "\n" * comment.count("\n")
        lit = match.group("str")
        nl = "\n" * lit.count("\n")
        return ("''" if lit.startswith("'") else '""') + nl

    return pattern.sub(_repl, source)


class SourceCache:
    """Reads and strips each source file at most once per test run."""

    def __init__(self) -> None:
        self._raw: dict[Path, str] = {}
        self._stripped: dict[Path, str] = {}
        self._masked: dict[Path, str] = {}
        self._masked_inc: dict[Path, str] = {}
        self._cpp_files: dict[Path, list[Path]] = {}
        self._py_files: dict[Path, list[Path]] = {}

    def raw(self, path: Path) -> str:
        text = self._raw.get(path)
        if text is None:
            text = path.read_text(encoding="utf-8")
            self._raw[path] = text
        return text

    def stripped(self, path: Path) -> str:
        code = self._stripped.get(path)
        if code is None:
            code = _strip_cpp_comments(self.raw(path))
            self._stripped[path] = code
        return code

    def masked(self, path: Path, *, preserve_include_quotes: bool = False) -> str:
        cache = self._masked_inc if preserve_include_quotes else self._masked
        code = cache.get(path)
        if code is None:
            code = _strip_cpp_comments_and_strings(self.raw(path), preserve_include_quotes=preserve_include_quotes)
            cache[path] = code
        return code

    def cpp_files(self, root: Path) -> list[Path]:
        files = self._cpp_files.get(root)
        if files is None:
            if not root.is_dir():
                files = []
            else:
                files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in CPP_EXTENSIONS)
            self._cpp_files[root] = files
        return files

    def py_files(self, root: Path) -> list[Path]:
        files = self._py_files.get(root)
        if files is None:
            if not root.is_dir():
                files = []
            else:
                files = sorted(
                    p
                    for p in root.rglob("*.py")
                    if p.is_file()
                    and "__pycache__" not in p.parts
                    and not any(part.startswith(".") for part in p.parts)
                )
            self._py_files[root] = files
        return files


_CACHE = SourceCache()


def _iter_cpp_files(root: Path) -> list[Path]:
    return _CACHE.cpp_files(root)


def _iter_py_files(root: Path) -> list[Path]:
    return _CACHE.py_files(root)


def _git_tracked_files(repo_root: Path, prefix: str, suffixes: frozenset[str]) -> set[Path]:
    """Return tracked files under `prefix` matching `suffixes` via git ls-files (falls back when no .git)."""
    if (repo_root / ".git").exists():
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "ls-files", "-z", "--", prefix],
            capture_output=True,
            check=False,
        )
        assert proc.returncode == 0, f"git ls-files failed for {prefix}: {proc.stderr.decode('utf-8', 'replace')}"
        paths: set[Path] = set()
        for raw_rel in proc.stdout.decode("utf-8").split("\0"):
            if not raw_rel:
                continue
            path = (repo_root / raw_rel).resolve()
            if path.suffix in suffixes and path.is_file():
                paths.add(path)
        return paths
    root = repo_root / prefix
    if not root.is_dir():
        return set()
    return {p.resolve() for p in root.rglob("*") if p.is_file() and p.suffix in suffixes}


def _check_scan_completeness(required: set[Path], scanned: set[Path], label: str) -> list[str]:
    """Enforce ∅ != F_required <= F_scanned so empty globs or skipped files fail loudly."""
    violations: list[str] = []
    if not required:
        violations.append(f"{label}: required file set is empty (empty glob or missing directory)")
    if not scanned:
        violations.append(f"{label}: scanned file set is empty")
    missing = sorted(required - scanned)
    for path in missing:
        violations.append(f"{label}: required file was not scanned: {path}")
    return violations


_EXPLICIT_FSM_FILENAMES = frozenset({
    "stream.cpp",
    "stream.hpp",
    "stream_agreement.cpp",
    "stream_audio.cpp",
    "stream_internal.hpp",
    "hotkey_mailbox.hpp",
})


def _is_fsm_filename(filename: str) -> bool:
    return "fsm" in filename.lower() or filename in _EXPLICIT_FSM_FILENAMES


def _discover_fsm_files(src_root: Path) -> list[Path]:
    """Discover all FSM source/header files in src_root: any `*fsm*` file plus stream.{hpp,cpp} & hotkey_mailbox.hpp."""
    if not src_root.is_dir():
        return []
    return [
        path
        for path in sorted(src_root.rglob("*"))
        if path.is_file() and path.suffix in CPP_EXTENSIONS and _is_fsm_filename(path.name)
    ]


def _find_forbidden_sync(source: str, relpath: str) -> list[str]:
    code = _strip_cpp_comments_and_strings(source)
    violations: list[str] = []
    for match in FORBIDDEN_SYNC_ALWAYS_PATTERN.finditer(code):
        line = code.count("\n", 0, match.start()) + 1
        violations.append(f"{relpath}:{line}: forbidden lock/blocking primitive '{match.group(0)}'")
    if relpath.startswith(HOT_LOCK_FREE_PREFIXES):
        for match in FORBIDDEN_RT_LOCK_PATTERN.finditer(code):
            line = code.count("\n", 0, match.start()) + 1
            violations.append(f"{relpath}:{line}: forbidden lock on RT/hot path '{match.group(0)}'")
    elif "std::mutex" in code:
        for match in MANUAL_LOCK_METHOD_PATTERN.finditer(code):
            line = code.count("\n", 0, match.start()) + 1
            violations.append(
                f"{relpath}:{line}: forbidden manual lock method '{match.group(0)}' "
                "(use std::scoped_lock/std::lock_guard)"
            )
    return violations


def _find_forbidden_yields(source: str, relpath: str) -> list[str]:
    code = _strip_cpp_comments_and_strings(source)
    violations: list[str] = []
    for match in FORBIDDEN_YIELD_PATTERN.finditer(code):
        line = code.count("\n", 0, match.start()) + 1
        violations.append(f"{relpath}:{line}: forbidden busy-spin yield '{match.group(0)}'")
    return violations


def _find_forbidden_regex(source: str, relpath: str) -> list[str]:
    code = _strip_cpp_comments_and_strings(source)
    violations: list[str] = []
    for match in FORBIDDEN_REGEX_PATTERN.finditer(code):
        line = code.count("\n", 0, match.start()) + 1
        violations.append(f"{relpath}:{line}: forbidden regex usage '{match.group(0)}'")
    return violations


def _find_python_regex_imports(source: str, relpath: str) -> list[str]:
    tree = ast.parse(source, filename=relpath)
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in ("re", "regex"):
                    violations.append(f"{relpath}:{node.lineno}: forbidden regex import '{alias.name}'")
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".", 1)[0]
            if root in ("re", "regex"):
                violations.append(f"{relpath}:{node.lineno}: forbidden regex import 'from {node.module}'")
    return violations


def _find_sleep_calls(
    source: str,
    relpath: str,
    baseline: dict[tuple[str, str], str],
) -> list[str]:
    code = _strip_cpp_comments_and_strings(source)
    allowed = set(baseline.keys())
    violations: list[str] = []
    for match in SLEEP_CALL_PATTERN.finditer(code):
        fn_name = match.group(1)
        if (relpath, fn_name) not in allowed:
            line = code.count("\n", 0, match.start()) + 1
            violations.append(
                f"{relpath}:{line}: forbidden sleep/polling call '{fn_name}(...)' in production src/"
            )
    return violations


def _find_low_qos_tiers(source: str, relpath: str) -> list[str]:
    """Forbid low/default GCD or pthread QoS tiers that cause priority inversion against LaneTeam workers."""
    code = _strip_cpp_comments_and_strings(source)
    violations: list[str] = []
    for match in FORBIDDEN_LOW_QOS_PATTERN.finditer(code):
        line = code.count("\n", 0, match.start()) + 1
        violations.append(
            f"{relpath}:{line}: forbidden low/default QoS tier '{match.group(0)}' "
            "(causes XNU priority inversion against QOS_CLASS_USER_INTERACTIVE paths)"
        )
    return violations


def _find_cpp_dry_regressions(source: str, relpath: str) -> list[str]:
    """Forbid re-introducing duplicated helpers outside their canonical single-source header."""
    code = _strip_cpp_comments_and_strings(source)
    violations: list[str] = []
    for pattern, allowed_files, msg in CPP_DRY_SINGLE_SOURCE_RULES:
        if relpath in allowed_files:
            continue
        if relpath not in ("src/core/utf8.hpp",) and pattern.pattern.startswith(r"\b(?:utf8_seq_len"):
            # Only flag function definitions (followed by `{`), not call sites.
            def_re = re.compile(
                r"(?<!::)\b(?:utf8_seq_len|append_utf8_codepoint|format_json_string)\s*\([^();{}]*\)\s*(?:noexcept\s*)?\{"
            )
            for m in def_re.finditer(code):
                line = code.count("\n", 0, m.start()) + 1
                violations.append(f"{relpath}:{line}: duplicate UTF-8/JSON helper definition ({msg})")
            continue
        for m in pattern.finditer(code):
            line = code.count("\n", 0, m.start()) + 1
            violations.append(f"{relpath}:{line}: DRY violation '{m.group(0).strip()}' ({msg})")
    return violations


_THREAD_SPAWN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bstd::thread\s+[A-Za-z_]\w*\s*(?:\(\s*[^)\s]|\{\s*[^}\s])"),
    re.compile(r"(?<![<\w])\bstd::thread\s*(?:\(\s*[^)\s]|\{\s*[^}\s])"),
    re.compile(r"\bthread_\s*(?:\(\s*[^)\s]|\{\s*[^}\s])"),
    re.compile(r"\bpthread_create\s*\("),
    re.compile(r"\bdetachNewThreadSelector\b|\bNSThread\b"),
)
_QOS_PROMOTE_RE = re.compile(r"\bpthread_set_qos_class_self_np\s*\(\s*QOS_CLASS_USER_INTERACTIVE\b")
_GCD_QUEUE_CREATE_RE = re.compile(r"\bdispatch_queue_create\s*\(")
_GCD_QUEUE_QOS_ATTR_RE = re.compile(
    r"\bdispatch_queue_attr_make_with_qos_class\s*\([^;]*\bQOS_CLASS_USER_INTERACTIVE\b"
)


def _find_unpromoted_std_threads(source: str, relpath: str) -> list[str]:
    """Ensure every thread spawn and custom GCD queue in src/ promotes to QOS_CLASS_USER_INTERACTIVE."""
    code = _strip_cpp_comments_and_strings(source)
    violations: list[str] = []
    if relpath.endswith((".cpp", ".mm", ".hpp", ".h")):
        spawns = sum(len(pat.findall(code)) for pat in _THREAD_SPAWN_PATTERNS)
        promotions = len(_QOS_PROMOTE_RE.findall(code))
        if spawns > promotions:
            violations.append(
                f"{relpath}: spawns {spawns} thread(s) with only {promotions} "
                "pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, ...) promotion(s)"
            )
        q_creates = len(_GCD_QUEUE_CREATE_RE.findall(code))
        q_attrs = len(_GCD_QUEUE_QOS_ATTR_RE.findall(code))
        if q_creates > q_attrs:
            violations.append(
                f"{relpath}: calls dispatch_queue_create ({q_creates}) without matching "
                f"dispatch_queue_attr_make_with_qos_class(..., QOS_CLASS_USER_INTERACTIVE, ...) ({q_attrs})"
            )
    return violations


def _find_unbalanced_notification_observers(source: str, relpath: str) -> list[str]:
    """Ensure every NSNotificationCenter/CFNotificationCenter observer registration in src/ has matching teardown."""
    code = _strip_cpp_comments_and_strings(source)
    violations: list[str] = []
    ns_adds = len(_NS_OBSERVER_ADD_RE.findall(code))
    ns_rems = len(_NS_OBSERVER_REM_RE.findall(code))
    if ns_adds != ns_rems:
        violations.append(
            f"{relpath}: unbalanced NSNotificationCenter observers "
            f"(addObserverForName:={ns_adds} != removeObserver:={ns_rems})"
        )
    cf_adds = len(_CF_OBSERVER_ADD_RE.findall(code))
    cf_rems = len(_CF_OBSERVER_REM_RE.findall(code))
    if cf_adds != cf_rems:
        violations.append(
            f"{relpath}: unbalanced CFNotificationCenter observers "
            f"(CFNotificationCenterAddObserver={cf_adds} != CFNotificationCenterRemoveObserver={cf_rems})"
        )
    return violations


def _find_missing_nonblocking_signatures(source: str, relpath: str, required_fns: tuple[str, ...]) -> list[str]:
    code = _strip_cpp_comments_and_strings(source)
    violations: list[str] = []
    qual_re = re.compile(r"^\s*(?:const\s*)?(?:noexcept\s*)?DICTATE_NONBLOCKING\b")
    for fn in required_fns:
        found = False
        for m in re.finditer(rf"\b{re.escape(fn)}\s*\(", code):
            rp = _strip_balanced(code, "(", ")", m.end() - 1)
            if qual_re.match(code[rp:]):
                found = True
                break
        if not found:
            violations.append(f"{relpath}: RT entry point '{fn}(...)' is missing DICTATE_NONBLOCKING")
    return violations


def _find_dag_violations(source: str, rel_to_src: Path) -> list[str]:
    layer = rel_to_src.parts[0]
    banned = FORBIDDEN_DAG_BY_LAYER.get(layer, set())
    code = _strip_cpp_comments_and_strings(source, preserve_include_quotes=True)
    parent_posix = rel_to_src.parent.as_posix()
    violations: list[str] = []
    for delim, inc in INCLUDE_DIRECTIVE_PATTERN.findall(code):
        if layer == "core" and (inc in CORE_BANNED_SYSTEM_PREFIXES or inc.startswith(CORE_BANNED_SYSTEM_PREFIXES)):
            violations.append(
                f"src/{rel_to_src.as_posix()} includes forbidden Apple/XNU/pthread/GPU header '{delim}{inc}'"
            )
            continue
        if layer == "ane" and inc.startswith(ANE_BANNED_APPLE_FRAMEWORK_PREFIXES):
            violations.append(
                f"src/{rel_to_src.as_posix()} includes forbidden Apple framework header '{delim}{inc}'"
            )
            continue
        if not banned:
            continue
        if delim == '"' and inc.startswith("."):
            normalized = posixpath.normpath(posixpath.join(parent_posix, inc))
        else:
            normalized = posixpath.normpath(inc)
        target_layer = normalized.split("/", 1)[0]
        if target_layer in banned:
            violations.append(
                f"src/{rel_to_src.as_posix()} includes '{inc}' -> '{normalized}' "
                f"(forbidden upward dependency {layer} -> {target_layer})"
            )
    return violations


def _find_default_label_ratchet_violations(
    source: str,
    relpath: str,
    baseline: dict[str, int],
) -> list[str]:
    code = _strip_cpp_comments_and_strings(source)
    matches = list(FSM_DEFAULT_PATTERN.finditer(code))
    allowed = baseline.get(relpath, 0)
    if len(matches) <= allowed:
        return []
    lines = ", ".join(str(code.count("\n", 0, m.start()) + 1) for m in matches)
    return [
        f"{relpath}: found {len(matches)} 'default:' switch label(s) at line(s) [{lines}] "
        f"(max allowed in DEFAULT_LABEL_BASELINE is {allowed})"
    ]


def _find_wall_clock_calls(source: str, relpath: str) -> list[str]:
    code = _strip_cpp_comments_and_strings(source)
    violations: list[str] = []
    for match in WALL_CLOCK_PATTERN.finditer(code):
        line = code.count("\n", 0, match.start()) + 1
        violations.append(f"{relpath}:{line}: forbidden non-monotonic wall clock '{match.group(0).strip()}'")
    return violations


def _find_fsm_violations(source: str, relpath: str) -> list[str]:
    code = _strip_cpp_comments_and_strings(source)
    violations: list[str] = []
    for match in FSM_DEFAULT_PATTERN.finditer(code):
        line = code.count("\n", 0, match.start()) + 1
        violations.append(f"{relpath}:{line}: forbidden catch-all 'default:' in exhaustive FSM")
    violations.extend(_find_wall_clock_calls(source, relpath))
    return violations


def _find_ffi_header_violations(source: str, relpath: str = "src/ffi/dictate_ffi.h") -> list[str]:
    code_with_inc = _strip_cpp_comments_and_strings(source, preserve_include_quotes=True)
    code_masked = _strip_cpp_comments_and_strings(source)
    violations: list[str] = []
    for banned_cpp in FFI_BANNED_CPP_TOKENS:
        if banned_cpp in code_masked:
            violations.append(f"{relpath} must remain pure C99/C11; found '{banned_cpp}'")
    for match in FFI_BANNED_CPP_HEADER_PATTERN.finditer(code_with_inc):
        line = code_with_inc.count("\n", 0, match.start()) + 1
        violations.append(f"{relpath}:{line}: must not include C++ stdlib header '{match.group(0).strip()}'")
    for match in FFI_BANNED_HPP_INCLUDE_PATTERN.finditer(code_with_inc):
        line = code_with_inc.count("\n", 0, match.start()) + 1
        inc = match.group(0).strip()
        violations.append(f"{relpath}:{line}: pure C99/C11 header must not include C++ header '{inc}'")
    if "DICTATE_NONBLOCKING" not in code_masked:
        violations.append(f"{relpath} must annotate RT functions with DICTATE_NONBLOCKING")
    return violations


def _strip_shell_strings_and_comment(line: str) -> str:
    """Replace single/double-quoted strings with empty quotes and strip unquoted # comments."""
    out: list[str] = []
    pos = 0
    for match in _SHELL_TOKEN_RE.finditer(line):
        tok = match.group(0)
        out.append(line[pos : match.start()])
        if tok.startswith("#"):
            pos = len(line)
            break
        out.append("''" if tok.startswith("'") else '""')
        pos = match.end()
    out.append(line[pos:])
    return "".join(out)


def _iter_shell_scripts() -> list[Path]:
    """Return all tracked/present shell scripts under scripts/*.sh and .githooks/*."""
    paths: list[Path] = []
    if SCRIPTS_ROOT.is_dir():
        paths.extend(sorted(SCRIPTS_ROOT.rglob("*.sh")))
    if GITHOOKS_ROOT.is_dir():
        paths.extend(
            p
            for p in sorted(GITHOOKS_ROOT.iterdir())
            if p.is_file() and not p.name.startswith(".") and p.suffix in ("", ".sh")
        )
    return paths


def _find_shellcheck_bin() -> Path:
    found = shutil.which("shellcheck")
    if found:
        return Path(found)
    brew_path = Path("/opt/homebrew/bin/shellcheck")
    if brew_path.is_file():
        return brew_path
    raise AssertionError(
        "shellcheck binary is required to enforce shell static gate (install via 'brew install shellcheck')"
    )


def _check_shell_syntax_and_lint(paths: list[Path], *, shellcheck_bin: Path | None = None) -> list[str]:
    """Run `bash -n` and `shellcheck -s bash -S warning` on every provided shell script."""
    if not paths:
        return ["shell static gate: no shell scripts provided"]
    sc_bin = shellcheck_bin or _find_shellcheck_bin()
    violations: list[str] = []
    for path in paths:
        rel = path.relative_to(REPO_ROOT).as_posix() if path.is_relative_to(REPO_ROOT) else str(path)
        proc_bash = subprocess.run(
            ["bash", "-n", str(path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc_bash.returncode != 0:
            detail = (proc_bash.stderr or proc_bash.stdout).strip()
            violations.append(f"{rel}: bash -n syntax check failed:\n{detail}")
    proc_sc = subprocess.run(
        [str(sc_bin), "-s", "bash", "-S", "warning", *(str(p) for p in paths)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc_sc.returncode != 0:
        detail = (proc_sc.stdout or proc_sc.stderr).strip()
        violations.append(f"shellcheck -s bash -S warning failed:\n{detail}")
    return violations


def _find_static_tmp_paths(raw: str) -> list[str]:
    """Return unisolated static /tmp/<name> literals on a single shell line (ignoring comments, mktemp, and vars)."""
    segments: list[tuple[str, bool]] = []
    pos = 0
    for match in _SHELL_TOKEN_RE.finditer(raw):
        tok = match.group(0)
        if match.start() > pos:
            segments.append((raw[pos : match.start()], True))
        if tok.startswith("#"):
            pos = len(raw)
            break
        segments.append((tok, not tok.startswith("'")))
        pos = match.end()
    if pos < len(raw):
        segments.append((raw[pos:], True))

    non_comment = "".join(seg for seg, _ in segments)
    has_mktemp = bool(re.search(r"\bmktemp\b", non_comment))
    hits: list[str] = []
    for seg, expands_vars in segments:
        for m in STATIC_TMP_PATH_PATTERN.finditer(seg):
            suffix = m.group(1)
            if "XXXXXX" in suffix or (has_mktemp and "XXX" in suffix):
                continue
            if expands_vars and "$" in suffix:
                continue
            hits.append(m.group(0))
    return hits


def _find_shell_violations(text: str, relpath: str) -> list[str]:
    violations: list[str] = []
    has_strict = bool(STRICT_SHELL_HEADER_PATTERN.search(text))
    if not has_strict:
        violations.append(f"{relpath}: missing required 'set -euo pipefail'")
    for lineno, raw in enumerate(text.splitlines(), start=1):
        cleaned = _strip_shell_strings_and_comment(raw)
        match = SILENT_FALLBACK_SHELL_PATTERN.search(cleaned)
        if match:
            violations.append(f"{relpath}:{lineno}: forbidden silent fallback '{match.group(0).strip()}'")
        m_grep = SIGPIPE_GREP_Q_SHELL_PATTERN.search(cleaned)
        if m_grep:
            violations.append(
                f"{relpath}:{lineno}: forbidden SIGPIPE-prone pipeline '{m_grep.group(0).strip()}' "
                "under 'set -euo pipefail' (capture output to a variable and use <<<\"${VAR}\")"
            )
        m_head = SIGPIPE_HEAD_SHELL_PATTERN.search(cleaned)
        if m_head:
            violations.append(
                f"{relpath}:{lineno}: forbidden SIGPIPE-prone pipeline '{m_head.group(0).strip()}' "
                "under 'set -euo pipefail' (use awk 'NR <= N' or capture output first)"
            )
        for bad_tmp in _find_static_tmp_paths(raw):
            violations.append(
                f"{relpath}:{lineno}: forbidden unisolated static temp path '{bad_tmp}' "
                "(use mktemp, \"${TMPDIR:-/tmp}\", or a worktree-hashed/PID-scoped path)"
            )
    return violations


# --- Rule 1: Scope-aware file/namespace-scope mutable global detector ---


def _strip_balanced(text: str, open_ch: str, close_ch: str, start: int) -> int:
    depth = 0
    i = start
    n = len(text)
    while i < n:
        if text[i] == open_ch:
            depth += 1
        elif text[i] == close_ch:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return n


def _strip_leading_prefixes(s: str) -> str:
    s = s.lstrip()
    while True:
        changed = False
        m = re.match(r"^template\s*<", s)
        if m:
            end = _strip_balanced(s, "<", ">", m.end() - 1)
            s = s[end:].lstrip()
            changed = True
        m = re.match(r"^\[\[", s)
        if m:
            idx = s.find("]]", 2)
            if idx != -1:
                s = s[idx + 2 :].lstrip()
                changed = True
        m = re.match(r"^(?:__attribute__|alignas)\s*\(", s)
        if m:
            end = _strip_balanced(s, "(", ")", m.end() - 1)
            s = s[end:].lstrip()
            changed = True
        if not changed:
            break
    return s


def _top_level_find(s: str, chars: str) -> int:
    """Find first occurrence of any char in `chars` outside (), <>, []."""
    p = a = b = 0
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if p == 0 and a == 0 and b == 0 and ch in chars:
            if ch == "=":
                prev = s[i - 1] if i > 0 else ""
                nxt = s[i + 1] if i + 1 < n else ""
                if prev in "!=<>+-*/%&|^" or nxt == "=" or re.search(r"\boperator\s*$", s[:i]):
                    i += 1
                    continue
            return i
        if ch == "(":
            p += 1
        elif ch == ")" and p > 0:
            p -= 1
        elif ch == "[":
            b += 1
        elif ch == "]" and b > 0:
            b -= 1
        elif ch == "<" and p == 0 and b == 0:
            if not re.search(r"\boperator\s*$", s[:i]):
                a += 1
        elif ch == ">" and a > 0 and p == 0 and b == 0:
            if not (i > 0 and s[i - 1] == "-"):
                a -= 1
        i += 1
    return -1


def _split_top_level_commas(s: str) -> list[str]:
    parts: list[str] = []
    p = a = b = brace = 0
    start = 0
    for i, ch in enumerate(s):
        if ch == "(":
            p += 1
        elif ch == ")" and p > 0:
            p -= 1
        elif ch == "[":
            b += 1
        elif ch == "]" and b > 0:
            b -= 1
        elif ch == "{":
            brace += 1
        elif ch == "}" and brace > 0:
            brace -= 1
        elif ch == "<" and p == 0 and b == 0 and brace == 0:
            a += 1
        elif ch == ">" and a > 0 and p == 0 and b == 0 and brace == 0:
            if not (i > 0 and s[i - 1] == "-"):
                a -= 1
        elif ch == "," and p == 0 and a == 0 and b == 0 and brace == 0:
            parts.append(s[start:i].strip())
            start = i + 1
    tail = s[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _classify_brace(prefix: str, objc_expect_ivar: bool) -> str:
    clean = _strip_leading_prefixes(prefix).strip()
    if objc_expect_ivar and not clean:
        return "type"
    if re.match(r"^(?:inline\s+)?namespace(?:\s+[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*)?$", clean):
        return "ns"
    if re.match(r'^extern\s+""$', clean):
        return "ns"
    if clean.startswith(("-", "+")):
        return "fn"
    if re.match(r"^static_assert\b", clean) or clean.count("(") > clean.count(")"):
        return "init"
    if _top_level_find(clean, "=") != -1:
        return "init"
    m_type = re.match(
        r"^(?P<mods>(?:(?:typedef|static|inline|const|constexpr|volatile)\s+)*)"
        r"(?:struct|class|union|enum(?:\s+(?:class|struct))?)\b(?P<rest>.*)$",
        clean,
        re.DOTALL,
    )
    if m_type:
        mods = m_type.group("mods")
        rest = _strip_leading_prefixes(m_type.group("rest")).strip()
        is_type_header = (
            not rest
            or rest.startswith(":")
            or bool(re.match(r"^[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*(?:\s+final)?(?:\s*:\s*[\s\S]+)?$", rest))
        )
        if is_type_header:
            if re.search(r"\btypedef\b", mods):
                return "typedef_type"
            if re.search(r"\b(?:const|constexpr)\b", mods):
                return "const_type"
            return "type"
    lp = _top_level_find(clean, "(")
    if lp != -1:
        rp = _strip_balanced(clean, "(", ")", lp)
        inner = clean[lp + 1 : rp - 1].strip()
        if inner.startswith("*") and re.match(r"^\*\s*(?:const\s+)?[A-Za-z_]\w*$", inner):
            return "init"
        return "fn"
    return "init"


def _extract_symbol_and_constness(
    decl_head: str, base_has_constexpr: bool, base_has_const: bool
) -> tuple[str | None, bool]:
    m_fp = re.search(r"\(\s*\*(\s*const\b)?\s*([A-Za-z_]\w*)\s*\)", decl_head)
    if m_fp:
        sym = m_fp.group(2)
        is_const = base_has_constexpr or bool(m_fp.group(1))
        return sym, is_const
    trimmed = re.sub(r"(\s*\[[^\]]*\])+\s*$", "", decl_head).strip()
    m_sym = re.search(r"([A-Za-z_]\w*)\s*$", trimmed)
    if not m_sym:
        return None, True
    sym = m_sym.group(1)
    before_sym = trimmed[: m_sym.start()]
    p = a = 0
    last_star = -1
    for idx, ch in enumerate(before_sym):
        if ch == "(":
            p += 1
        elif ch == ")" and p > 0:
            p -= 1
        elif ch == "<" and p == 0:
            a += 1
        elif ch == ">" and a > 0 and p == 0:
            a -= 1
        elif ch == "*" and p == 0 and a == 0:
            last_star = idx
    if last_star != -1:
        after_star = before_sym[last_star + 1 :]
        is_const = base_has_constexpr or bool(re.search(r"\bconst\b", after_star))
    else:
        is_const = base_has_constexpr or base_has_const or bool(re.search(r"\bconst\b", before_sym))
    return sym, is_const


def _is_direct_init_var(args_str: str) -> bool:
    """True when `Type name(args);` is clearly a direct-initialized variable rather than a function prototype."""
    args = args_str.strip()
    if not args:
        return False
    return any(
        re.match(r'^(?:""|\'\'|[+-]?\d|true\b|false\b|nullptr\b|[A-Za-z_]\w*\s*\{)', item)
        for item in _split_top_level_commas(args)
    )


def _find_mutable_globals(source: str, relpath: str) -> list[tuple[str, str, int, str]]:
    """Detect file-scope and namespace-scope mutable global variables (excluding extern declarations)."""
    masked = _strip_cpp_comments_and_strings(source)
    code = _PP_DIRECTIVE_RE.sub(lambda m: "\n" * m.group(0).count("\n"), masked)
    n = len(code)
    i = 0
    scope: list[str] = []
    in_objc_skip = False
    objc_expect_ivar = False
    buf: list[str] = []
    buf_start = 0
    just_closed_type: str | None = None
    findings: list[tuple[str, str, int, str]] = []

    def at_global() -> bool:
        return all(s == "ns" for s in scope) and not in_objc_skip

    def record_stmt(raw_stmt: str, start_off: int, closed_type: str | None) -> None:
        stmt = " ".join(raw_stmt.split()).strip()
        if not stmt or closed_type == "typedef_type":
            return
        clean = _strip_leading_prefixes(stmt)
        if not clean:
            return
        if re.match(
            r"^(?:using|typedef|static_assert|friend|namespace|@class|@protocol|@property|@synthesize|@dynamic)\b",
            clean,
        ):
            return
        is_extern = False
        if re.match(r'^extern\s+""\s+', clean):
            clean = re.sub(r'^extern\s+""\s+', "", clean).strip()
            is_extern = True
        elif re.match(r"^extern\b", clean):
            is_extern = True
        if re.search(r"=\s*(?:default|delete)\s*$", clean):
            return
        if re.match(r"^(?:struct|class|union|enum(?:\s+(?:class|struct))?)\s+[A-Za-z_]\w*(?:\s*:\s*[^{=;]+)?$", clean):
            return
        eq_pos = _top_level_find(clean, "=")
        brace_pos = _top_level_find(clean, "{")
        has_init = (eq_pos != -1) or (brace_pos != -1)
        if is_extern and not has_init:
            return
        if not has_init:
            lp = _top_level_find(clean, "(")
            if lp != -1:
                rp = _strip_balanced(clean, "(", ")", lp)
                inner = clean[lp + 1 : rp - 1].strip()
                if not (inner.startswith("*") and re.match(r"^\*\s*(?:const\s+)?[A-Za-z_]\w*$", inner)):
                    if not _is_direct_init_var(inner):
                        return
        declarators = _split_top_level_commas(clean)
        if not declarators:
            return
        first = declarators[0]
        first_cut = _top_level_find(first, "={")
        first_head = first[:first_cut].strip() if first_cut != -1 else first
        base_has_constexpr = bool(re.search(r"\bconstexpr\b", first_head))
        base_has_const = (closed_type == "const_type") or bool(
            re.search(r"\bconst\b", re.sub(r"\*[\s\S]*$", "", first_head))
        )
        line = code.count("\n", 0, start_off) + 1
        for decl in declarators:
            cut = _top_level_find(decl, "={")
            head = decl[:cut].strip() if cut != -1 else decl
            lp = _top_level_find(head, "(")
            if lp != -1:
                rp = _strip_balanced(head, "(", ")", lp)
                inner = head[lp + 1 : rp - 1].strip()
                if not (inner.startswith("*") and re.match(r"^\*\s*(?:const\s+)?[A-Za-z_]\w*$", inner)):
                    head = head[:lp].strip()
            sym, is_const = _extract_symbol_and_constness(head, base_has_constexpr, base_has_const)
            if sym and not is_const:
                findings.append((relpath, sym, line, stmt[:120]))

    while i < n:
        ch = code[i]
        if not scope and ch == "@":
            m = re.match(r"@(interface|protocol|implementation|end)\b", code[i:])
            if m:
                kw = m.group(1)
                if kw in ("interface", "protocol"):
                    in_objc_skip = True
                    objc_expect_ivar = False
                    buf.clear()
                    i += len(m.group(0))
                    continue
                if kw == "implementation":
                    m_hdr = re.match(r"@implementation\s+[A-Za-z_]\w*(?:\s*\([^)]*\))?", code[i:])
                    i += len(m_hdr.group(0)) if m_hdr else len(m.group(0))
                    objc_expect_ivar = True
                    buf.clear()
                    buf_start = i
                    continue
                if kw == "end":
                    in_objc_skip = False
                    objc_expect_ivar = False
                    buf.clear()
                    i += len(m.group(0))
                    buf_start = i
                    continue
        if ch == "{":
            if at_global():
                prefix = "".join(buf).strip()
                kind = _classify_brace(prefix, objc_expect_ivar)
                objc_expect_ivar = False
                if kind == "init":
                    scope.append("init")
                    buf.append(ch)
                else:
                    scope.append(kind)
                    buf.clear()
                    buf_start = i + 1
                    just_closed_type = None
            else:
                if scope and scope[-1] == "init":
                    scope.append("init")
                    buf.append(ch)
                else:
                    scope.append("other")
            i += 1
            continue
        if ch == "}":
            if scope:
                popped = scope.pop()
                if popped == "init":
                    buf.append(ch)
                elif at_global():
                    just_closed_type = popped if popped in ("type", "typedef_type", "const_type") else None
                    buf.clear()
                    buf_start = i + 1
            i += 1
            continue
        if ch == ";" and at_global():
            if buf:
                record_stmt("".join(buf), buf_start, just_closed_type)
            buf.clear()
            buf_start = i + 1
            just_closed_type = None
            objc_expect_ivar = False
            i += 1
            continue
        if at_global() or (scope and scope[-1] == "init"):
            if not buf and ch.isspace():
                buf_start = i + 1
            else:
                if not buf:
                    buf_start = i
                if not ch.isspace():
                    objc_expect_ivar = False
                buf.append(ch)
        i += 1
    return findings


def _check_mutable_global_ratchet(
    findings: list[tuple[str, str, int, str]],
    baseline: dict[tuple[str, str], str],
) -> list[str]:
    """Enforce violation-identity set ratchet V_candidate <= V_baseline (zero new mutable globals)."""
    allowed = set(baseline.keys())
    violations: list[str] = []
    for relpath, symbol, line, snippet in findings:
        if (relpath, symbol) not in allowed:
            violations.append(
                f"{relpath}:{line}: new mutable global '{symbol}' (identity ({relpath!r}, {symbol!r}) "
                f"not in MUTABLE_GLOBAL_BASELINE): {snippet}"
            )
    return violations


def _is_constexpr_static(code: str, static_start: int, static_end: int) -> bool:
    if re.match(r"^\s+constexpr\b", code[static_end:]):
        return True
    prefix = code[max(0, static_start - 64) : static_start]
    return bool(re.search(r"\bconstexpr(?:\s+inline)?\s+$", prefix))


def _is_static_member_function_decl(code: str, static_end: int) -> bool:
    """True when `static ...` inside a class/struct declares a static member function rather than data."""
    end = static_end
    n = len(code)
    p = a = b = 0
    while end < n:
        ch = code[end]
        if p == 0 and a == 0 and b == 0 and ch in ";={":
            break
        if ch == "(":
            p += 1
        elif ch == ")" and p > 0:
            p -= 1
        elif ch == "[":
            b += 1
        elif ch == "]" and b > 0:
            b -= 1
        elif ch == "<" and p == 0 and b == 0:
            if not re.search(r"\boperator\s*$", code[static_end:end]):
                a += 1
        elif ch == ">" and a > 0 and p == 0 and b == 0:
            if not (end > 0 and code[end - 1] == "-"):
                a -= 1
        end += 1
    head = code[static_end:end].strip()
    lp = _top_level_find(head, "(")
    if lp == -1:
        return False
    rp = _strip_balanced(head, "(", ")", lp)
    inner = head[lp + 1 : rp - 1].strip()
    if inner.startswith("*") and re.match(r"^\*\s*(?:const\s+)?[A-Za-z_]\w*$", inner):
        return False
    return not _is_direct_init_var(inner)


def _find_non_constexpr_local_or_member_statics(source: str, relpath: str) -> list[str]:
    """Forbid non-constexpr function-local statics (mutable state / __cxa_guard_acquire locks) and static class data."""
    masked = _strip_cpp_comments_and_strings(source)
    code = _PP_DIRECTIVE_RE.sub(lambda m: "\n" * m.group(0).count("\n"), masked)
    n = len(code)
    i = 0
    scope: list[str] = []
    in_objc_skip = False
    objc_expect_ivar = False
    buf: list[str] = []
    scope_at: list[str] = ["global"] * n

    while i < n:
        cur_kind = "global"
        if scope:
            top = scope[-1]
            if top in ("type", "typedef_type", "const_type"):
                cur_kind = "type"
            elif top in ("fn", "other"):
                cur_kind = "fn"
            elif top == "init":
                non_init = [s for s in scope if s != "init"]
                if non_init and non_init[-1] in ("fn", "other"):
                    cur_kind = "fn"
                elif non_init and non_init[-1] in ("type", "typedef_type", "const_type"):
                    cur_kind = "type"
        scope_at[i] = cur_kind
        ch = code[i]
        if not scope and ch == "@":
            m = re.match(r"@(interface|protocol|implementation|end)\b", code[i:])
            if m:
                kw = m.group(1)
                step = len(m.group(0))
                if kw in ("interface", "protocol"):
                    in_objc_skip = True
                    objc_expect_ivar = False
                elif kw == "implementation":
                    m_hdr = re.match(r"@implementation\s+[A-Za-z_]\w*(?:\s*\([^)]*\))?", code[i:])
                    step = len(m_hdr.group(0)) if m_hdr else step
                    objc_expect_ivar = True
                elif kw == "end":
                    in_objc_skip = False
                    objc_expect_ivar = False
                buf.clear()
                i += step
                continue
        if ch == "{":
            prefix = "".join(buf).strip()
            if not in_objc_skip and (not scope or scope[-1] in ("ns", "type", "typedef_type", "const_type")):
                kind = _classify_brace(prefix, objc_expect_ivar if not scope else False)
                objc_expect_ivar = False
                if kind == "init":
                    scope.append("init")
                    buf.append(ch)
                else:
                    scope.append(kind)
                    buf.clear()
            else:
                if scope and scope[-1] == "init":
                    scope.append("init")
                    buf.append(ch)
                else:
                    # Also detect nested local struct/class definitions inside functions so static methods work cleanly.
                    if re.search(r"\b(?:struct|class|union)\s+[A-Za-z_]\w*(?:\s+final)?\s*$", prefix):
                        scope.append("type")
                    else:
                        scope.append("other")
                    buf.clear()
            i += 1
            continue
        if ch == "}":
            if scope:
                popped = scope.pop()
                if popped == "init":
                    buf.append(ch)
                else:
                    buf.clear()
            i += 1
            continue
        if ch == ";" and (not scope or scope[-1] != "init"):
            buf.clear()
            objc_expect_ivar = False
            i += 1
            continue
        if not ch.isspace():
            objc_expect_ivar = False
        buf.append(ch)
        i += 1

    violations: list[str] = []
    for m in re.finditer(r"\bstatic\b", code):
        kind = scope_at[m.start()]
        if kind == "fn":
            if not _is_constexpr_static(code, m.start(), m.end()):
                line = code.count("\n", 0, m.start()) + 1
                violations.append(
                    f"{relpath}:{line}: forbidden non-constexpr function-local static "
                    "(emits mutable state or __cxa_guard_acquire hidden mutex; use RAII member or static constexpr)"
                )
        elif kind == "type":
            if not _is_constexpr_static(code, m.start(), m.end()) and not _is_static_member_function_decl(
                code, m.end()
            ):
                line = code.count("\n", 0, m.start()) + 1
                violations.append(
                    f"{relpath}:{line}: forbidden non-constexpr class/struct static data member "
                    "(use instance state or static constexpr)"
                )
    return violations


_TOKEN_ID_NAMES = frozenset({"eos_id", "nospeech_id", "bos_id", "pad_id", "unk_id", "sot_id", "pnc_id"})
_CPP_MAGIC_TOKEN_ID_RE = re.compile(
    r"\b(eos_id|nospeech_id|bos_id|pad_id|unk_id|sot_id|pnc_id)\s*(?:=\s*([+-]?\d+)\b|\{\s*([+-]?\d+)\s*\})"
)
_CPP_SILENT_GPU_UNIT_RE = re.compile(r"\b(?:MLComputeUnitsAll|MLComputeUnitsCPUAndGPU)\b")
_STOCK_MUTATING_METHODS = frozenset(
    {
        "save_file",
        "save_safetensors_numpy",
        "write_bytes",
        "write_text",
        "unlink",
        "remove",
        "rmtree",
        "replace",
        "rename",
        "move",
        "copy",
        "copy2",
        "copyfile",
        "truncate",
    }
)


def _py_const_int(node: ast.AST | None) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.USub, ast.UAdd))
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, int)
        and not isinstance(node.operand.value, bool)
    ):
        val = int(node.operand.value)
        return -val if isinstance(node.op, ast.USub) else val
    return None


def _find_magic_cohere_token_ids(source: str, relpath: str, *, is_python: bool) -> list[str]:
    """Forbid hardcoded non-negative token ID literals in Cohere runtime/export/pipeline sources."""
    violations: list[str] = []
    if not is_python:
        code = _strip_cpp_comments_and_strings(source)
        for m in _CPP_MAGIC_TOKEN_ID_RE.finditer(code):
            raw_num = m.group(2) if m.group(2) is not None else m.group(3)
            if raw_num is not None and int(raw_num) >= 0:
                line = code.count("\n", 0, m.start()) + 1
                violations.append(
                    f"{relpath}:{line}: magic non-negative token ID literal '{m.group(1)} = {raw_num}' "
                    "(must resolve dynamically from vocabulary or use -1 sentinel)"
                )
        return violations

    tree = ast.parse(source, filename=relpath)
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            val = _py_const_int(node.value)
            if val is not None and val >= 0:
                for tgt in node.targets:
                    tname = (
                        tgt.id if isinstance(tgt, ast.Name) else (tgt.attr if isinstance(tgt, ast.Attribute) else "")
                    )
                    if tname in _TOKEN_ID_NAMES:
                        violations.append(f"{relpath}:{node.lineno}: magic token ID '{tname} = {val}'")
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            val = _py_const_int(node.value)
            tgt = node.target
            tname = tgt.id if isinstance(tgt, ast.Name) else (tgt.attr if isinstance(tgt, ast.Attribute) else "")
            if val is not None and val >= 0 and tname in _TOKEN_ID_NAMES:
                violations.append(f"{relpath}:{node.lineno}: magic token ID '{tname} = {val}'")
        elif isinstance(node, ast.Dict):
            for k_node, v_node in zip(node.keys, node.values, strict=True):
                if isinstance(k_node, ast.Constant) and k_node.value in _TOKEN_ID_NAMES:
                    val = _py_const_int(v_node)
                    if val is not None and val >= 0:
                        violations.append(f"{relpath}:{k_node.lineno}: magic dict token ID '{k_node.value}: {val}'")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.args.defaults:
                pos_args = node.args.posonlyargs + node.args.args
                for arg, d_node in zip(pos_args[-len(node.args.defaults) :], node.args.defaults, strict=True):
                    val = _py_const_int(d_node)
                    if arg.arg in _TOKEN_ID_NAMES and val is not None and val >= 0:
                        violations.append(f"{relpath}:{arg.lineno}: magic default token ID '{arg.arg}={val}'")
            for arg, d_node in zip(node.args.kwonlyargs, node.args.kw_defaults, strict=True):
                val = _py_const_int(d_node) if d_node is not None else None
                if arg.arg in _TOKEN_ID_NAMES and val is not None and val >= 0:
                    violations.append(f"{relpath}:{arg.lineno}: magic kwonly default token ID '{arg.arg}={val}'")
    return violations


def _find_silent_gpu_compute_units(source: str, relpath: str, *, is_python: bool) -> list[str]:
    """Forbid CoreML GPU compute-unit fallbacks (MLComputeUnitsAll / ComputeUnit.ALL / CPU_AND_GPU)."""
    violations: list[str] = []
    if not is_python:
        code = _strip_cpp_comments_and_strings(source)
        for m in _CPP_SILENT_GPU_UNIT_RE.finditer(code):
            line = code.count("\n", 0, m.start()) + 1
            violations.append(f"{relpath}:{line}: forbidden CoreML GPU compute unit '{m.group(0)}'")
        return violations

    tree = ast.parse(source, filename=relpath)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in ("ALL", "CPU_AND_GPU"):
            owner = node.value
            is_cu = (isinstance(owner, ast.Name) and owner.id == "ComputeUnit") or (
                isinstance(owner, ast.Attribute) and owner.attr == "ComputeUnit"
            )
            if is_cu:
                violations.append(
                    f"{relpath}:{node.lineno}: forbidden CoreML GPU compute unit 'ComputeUnit.{node.attr}'"
                )
    return violations


def _ast_mentions_stock_safetensors(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and "model.stock.safetensors" in sub.value:
            return True
        if isinstance(sub, ast.Name) and sub.id == "STOCK_SAFETENSORS_NAME":
            return True
        if isinstance(sub, ast.Attribute) and sub.attr == "STOCK_SAFETENSORS_NAME":
            return True
    return False


def _find_stock_safetensors_mutations(source: str, relpath: str) -> list[str]:
    """Forbid mutating, overwriting, or deleting immutable model.stock.safetensors in export/ and python/."""
    tree = ast.parse(source, filename=relpath)
    violations: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        fn_name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
        if fn_name == "open":
            targets: list[ast.AST] = []
            if isinstance(fn, ast.Attribute):
                targets.append(fn.value)
            if node.args:
                targets.append(node.args[0])
            mode_node: ast.AST | None = None
            if isinstance(fn, ast.Attribute) and node.args:
                mode_node = node.args[0]
            elif len(node.args) >= 2:
                mode_node = node.args[1]
            for kw in node.keywords:
                if kw.arg == "file":
                    targets.append(kw.value)
                elif kw.arg == "mode":
                    mode_node = kw.value
            is_str_mode = isinstance(mode_node, ast.Constant) and isinstance(mode_node.value, str)
            mode_str = mode_node.value if is_str_mode else "r"
            if any(c in mode_str for c in "wax+") and any(_ast_mentions_stock_safetensors(t) for t in targets):
                violations.append(
                    f"{relpath}:{node.lineno}: forbidden write-mode open({mode_str!r}) on model.stock.safetensors"
                )
        elif fn_name in _STOCK_MUTATING_METHODS:
            check_nodes: list[ast.AST] = []
            if isinstance(fn, ast.Attribute) and not (
                isinstance(fn.value, ast.Name) and fn.value.id in ("os", "shutil")
            ):
                check_nodes.append(fn.value)
            if fn_name in ("replace", "rename", "move"):
                check_nodes.extend(node.args)
            elif fn_name in ("save_safetensors_numpy", "unlink", "remove", "rmtree", "truncate") and node.args:
                check_nodes.append(node.args[0])
            elif fn_name in ("save_file", "copy", "copy2", "copyfile"):
                if len(node.args) >= 2:
                    check_nodes.append(node.args[1])
                elif len(node.args) == 1 and isinstance(fn, ast.Attribute):
                    check_nodes.append(node.args[0])
            for kw in node.keywords:
                if kw.arg in ("filename", "path", "dst", "target", "src"):
                    check_nodes.append(kw.value)
            if any(_ast_mentions_stock_safetensors(t) for t in check_nodes):
                violations.append(
                    f"{relpath}:{node.lineno}: forbidden '{fn_name}' mutation on immutable model.stock.safetensors"
                )
    return violations


def _handler_catches_broad_exception(exc_type: ast.AST | None) -> str | None:
    if exc_type is None:
        return "bare 'except:'"
    if isinstance(exc_type, ast.Name) and exc_type.id in ("Exception", "BaseException"):
        return f"'except {exc_type.id}:'"
    if isinstance(exc_type, ast.Tuple):
        for elt in exc_type.elts:
            if isinstance(elt, ast.Name) and elt.id in ("Exception", "BaseException"):
                return f"'except (..., {elt.id}):'"
    return None


def _block_contains_reraise(stmts: list[ast.stmt]) -> bool:
    stack: list[ast.AST] = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Raise):
            return True
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        stack.extend(ast.iter_child_nodes(node))
    return False


def _find_silent_broad_excepts(source: str, relpath: str) -> list[str]:
    """Forbid bare `except:` and `except (Exception|BaseException):` blocks that swallow errors without re-raising."""
    tree = ast.parse(source, filename=relpath)
    violations: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ExceptHandler):
            continue
        label = _handler_catches_broad_exception(node.type)
        if label is None:
            continue
        if node.type is None or not _block_contains_reraise(node.body):
            violations.append(
                f"{relpath}:{node.lineno}: forbidden silent {label} handler without re-raising "
                "(catch narrow expected exception types or re-raise after rollback)"
            )
    return violations


# --- Repository enforcement tests ---


def test_coding_rules_doc_exists() -> None:
    rules = REPO_ROOT / "CODING_RULES.md"
    assert rules.is_file() and rules.stat().st_size > 500


def test_scan_completeness_of_production_sources_and_fsms() -> None:
    """Enforces ∅ != F_required <= F_scanned across src/, tools/, tests/, export/, python/, bench/, scripts/, & FSMs."""
    violations: list[str] = []

    req_src = _git_tracked_files(REPO_ROOT, "src", CPP_EXTENSIONS)
    scanned_src = {p.resolve() for p in _iter_cpp_files(SRC_ROOT)}
    violations.extend(_check_scan_completeness(req_src, scanned_src, "src/ C++/ObjC++"))

    req_tools = _git_tracked_files(REPO_ROOT, "tools", CPP_EXTENSIONS)
    scanned_tools = {p.resolve() for p in _iter_cpp_files(TOOLS_ROOT)}
    violations.extend(_check_scan_completeness(req_tools, scanned_tools, "tools/ C++/ObjC++"))

    req_tests_cpp = _git_tracked_files(REPO_ROOT, "tests", CPP_EXTENSIONS)
    scanned_tests_cpp = {p.resolve() for p in _iter_cpp_files(TESTS_ROOT)}
    violations.extend(_check_scan_completeness(req_tests_cpp, scanned_tests_cpp, "tests/ C/C++/ObjC++"))

    req_export = _git_tracked_files(REPO_ROOT, "export", frozenset({".py"}))
    scanned_export = {p.resolve() for p in _iter_py_files(EXPORT_ROOT)}
    violations.extend(_check_scan_completeness(req_export, scanned_export, "export/ Python"))

    req_python = _git_tracked_files(REPO_ROOT, "python/ane_weights", frozenset({".py"}))
    scanned_python = {p.resolve() for p in _iter_py_files(PYTHON_ROOT / "ane_weights")}
    violations.extend(_check_scan_completeness(req_python, scanned_python, "python/ane_weights/ Python"))

    req_tests_py = _git_tracked_files(REPO_ROOT, "tests", frozenset({".py"}))
    scanned_tests_py = {p.resolve() for p in _iter_py_files(TESTS_ROOT)}
    violations.extend(_check_scan_completeness(req_tests_py, scanned_tests_py, "tests/ Python"))

    req_bench_py = _git_tracked_files(REPO_ROOT, "bench", frozenset({".py"}))
    scanned_bench_py = {p.resolve() for p in _iter_py_files(BENCH_ROOT)}
    violations.extend(_check_scan_completeness(req_bench_py, scanned_bench_py, "bench/ Python"))

    req_scripts_py = _git_tracked_files(REPO_ROOT, "scripts", frozenset({".py"}))
    scanned_scripts_py = {p.resolve() for p in _iter_py_files(SCRIPTS_ROOT)}
    violations.extend(_check_scan_completeness(req_scripts_py, scanned_scripts_py, "scripts/ Python"))

    req_scripts = _git_tracked_files(REPO_ROOT, "scripts", frozenset({".sh"}))
    scanned_scripts = {p.resolve() for p in sorted(SCRIPTS_ROOT.rglob("*.sh"))} if SCRIPTS_ROOT.is_dir() else set()
    violations.extend(_check_scan_completeness(req_scripts, scanned_scripts, "scripts/ shell"))

    req_githooks = _git_tracked_files(REPO_ROOT, ".githooks", frozenset({"", ".sh"}))
    scanned_githooks = (
        {
            p.resolve()
            for p in sorted(GITHOOKS_ROOT.iterdir())
            if p.is_file() and not p.name.startswith(".") and p.suffix in ("", ".sh")
        }
        if GITHOOKS_ROOT.is_dir()
        else set()
    )
    violations.extend(_check_scan_completeness(req_githooks, scanned_githooks, ".githooks/ shell"))

    req_fsms = {p for p in req_src if _is_fsm_filename(p.name)}
    scanned_fsms = {p.resolve() for p in _discover_fsm_files(SRC_ROOT)}
    violations.extend(
        _check_scan_completeness(req_fsms, scanned_fsms, "src/ FSMs (*fsm* + stream.{hpp,cpp} + hotkey_mailbox.hpp)")
    )

    assert not violations, "Scan completeness violated:\n" + "\n".join(violations)


def test_zero_new_mutable_globals_in_src() -> None:
    """Enforces Rule 1: zero mutable globals, zero static class data, and zero non-constexpr local statics in src/."""
    files = _iter_cpp_files(SRC_ROOT)
    assert files, "src/ C++/ObjC++ file list is empty"
    findings: list[tuple[str, str, int, str]] = []
    local_static_violations: list[str] = []
    for path in files:
        rel = path.relative_to(REPO_ROOT).as_posix()
        raw = _CACHE.raw(path)
        findings.extend(_find_mutable_globals(raw, rel))
        local_static_violations.extend(_find_non_constexpr_local_or_member_statics(raw, rel))
    violations = _check_mutable_global_ratchet(findings, MUTABLE_GLOBAL_BASELINE) + local_static_violations
    assert not violations, "Rule 1 mutable-global / Magic-Static gate violated:\n" + "\n".join(violations)


def test_coding_rules_detectors() -> None:
    """Positive & negative self-tests for every detector (nested constructs, comments, strings, raw strings)."""
    # 1. Comment stripper preserves strings & exact line counts
    sample = (
        'const char *url = "https://example.com/*not_comment*/";\n'
        'const char *raw = R"tag(// std::mutex\n/* pthread_mutex_t */)tag";\n'
        "// std::mutex line comment\n"
        "/* block\nstd::mutex\ncomment */\n"
        "int ok = 1;\n"
    )
    stripped = _strip_cpp_comments(sample)
    assert stripped.count("\n") == sample.count("\n")
    assert "https://example.com/*not_comment*/" in stripped
    assert 'R"tag(// std::mutex\n/* pthread_mutex_t */)tag"' in stripped
    assert "int ok = 1;" in stripped
    lines = stripped.splitlines()
    assert lines[3] == "" and lines[4] == "" and lines[5] == "" and lines[6] == "", lines

    # 2. Tiered lock/blocking primitive, RT-path lock-free, yield-spin, and regex detectors
    for banned in (
        "std::shared_lock",
        "std::unique_lock",
        "std::condition_variable_any",
        "std::recursive_timed_mutex",
        "std::shared_timed_mutex",
        "std::counting_semaphore",
        "std::binary_semaphore",
        "std::latch",
        "std::barrier",
        "os_unfair_lock_lock",
        "os_unfair_recursive_lock_t",
        "pthread_rwlock_rdlock",
        "pthread_spin_lock",
        "dispatch_semaphore_signal",
        "NSConditionLock",
        "OSSpinLockLock",
        "sem_wait",
        "sem_open",
        "sem_init",
        "@synchronized",
    ):
        nested_bad = f"namespace a {{ struct S {{ void f() {{ if (true) {{ {banned} x; }} }} }}; }}\n"
        assert _find_forbidden_sync(nested_bad, "src/daemon/x.cpp"), f"FORBIDDEN_SYNC_ALWAYS_PATTERN missed '{banned}'"
    assert _find_forbidden_sync("std::mutex m; std::scoped_lock lk(m);\n", "src/core/x.cpp")
    assert _find_forbidden_sync("std::mutex m; std::lock_guard<std::mutex> lk(m);\n", "src/ffi/x.cpp")
    assert _find_forbidden_sync("std::mutex m; std::scoped_lock lk(m);\n", "src/asr/x.cpp")
    assert not _find_forbidden_sync("std::mutex m; std::scoped_lock lk(m);\n", "src/daemon/ok.cpp")
    assert not _find_forbidden_sync("std::mutex m; std::scoped_lock lk(m);\n", "tests/ok.cpp")
    assert _find_forbidden_sync("std::mutex m; void f() { m.lock(); m.unlock(); }\n", "src/daemon/bad.cpp")
    assert _find_forbidden_yields("void f() { std::this_thread::yield(); }\n", "src/core/bad.cpp")
    assert _find_forbidden_yields("void f() { sched_yield(); }\n", "tools/bad.cpp")
    assert _find_forbidden_regex("#include <regex>\n", "src/core/bad.cpp")
    assert _find_forbidden_regex("void f() { std::regex r(\"a\"); }\n", "src/daemon/bad.cpp")
    assert _find_forbidden_regex("void f() { regcomp(&r, \"a\", 0); }\n", "src/cli/bad.cpp")
    assert _find_forbidden_regex("id r = [NSRegularExpression class];\n", "src/platform/bad.mm")
    assert _find_python_regex_imports("import re\n", "python/ane_weights/bad.py")
    assert _find_python_regex_imports("from re import compile\n", "python/ane_weights/bad.py")
    assert _find_python_regex_imports("import regex as r\n", "python/ane_weights/bad.py")
    assert not _find_python_regex_imports("import resource\nfrom pathlib import Path\n", "python/ane_weights/ok.py")
    clean_sync = (
        'const char *msg = "never use std::mutex or @synchronized";\n'
        'const char *raw = R"raw(pthread_mutex_lock(&m); sem_wait(&s);)raw";\n'
        "// std::condition_variable cv;\n"
        "/* os_unfair_lock_lock(&l); */\n"
        "void f() { os_sync_wait_on_address(p, 0, 4, 0); pthread_main_np(); pthread_set_qos_class_self_np(q, 0); }\n"
    )
    assert _find_forbidden_sync("void f(int fd) { ::flock(fd, LOCK_EX); }\n", "x.cpp")
    assert _find_forbidden_sync("void f(int fd) { flock(fd, LOCK_EX); }\n", "x.cpp")
    assert not _find_forbidden_sync(clean_sync, "ok.cpp"), _find_forbidden_sync(clean_sync, "ok.cpp")

    # 3. Physical module DAG detector (upward includes, Apple frameworks in core/, nested #if, comments/raw strings)
    bad_dag_core = '#if defined(__APPLE__)\n#import <CoreML/CoreML.h>\n#include "../daemon/server.hpp"\n#endif\n'
    dag_hits = _find_dag_violations(bad_dag_core, Path("core/bad.cpp"))
    assert len(dag_hits) == 2, dag_hits
    assert _find_dag_violations("#include <CoreFoundation/CoreFoundation.h>\n", Path("core/bad.cpp"))
    assert _find_dag_violations("#include <pthread/qos.h>\n", Path("core/bad.cpp"))
    assert _find_dag_violations("#include <Accelerate/Accelerate.h>\n", Path("ane/bad.cpp"))
    assert _find_dag_violations('#include "ane/fp16.hpp"\n', Path("platform/bad.cpp"))
    assert _find_dag_violations('#include "ffi/dictate_ffi.h"\n', Path("cli/bad.cpp"))
    assert _find_dag_violations('#include "cli/batch.hpp"\n', Path("asr/cohere/x.cpp"))
    assert _find_dag_violations('#include "../ffi/dictate_ffi.h"\n', Path("daemon/server.cpp"))
    clean_dag = (
        '#include "core/types.hpp"\n'
        '#include "ane/fp16.hpp"\n'
        '// #include "cli/main.hpp"\n'
        '/* #import <CoreML/CoreML.h> */\n'
        'constexpr const char *doc = R"(\n#include "cli/main.hpp"\n#include "../daemon/server.hpp"\n)";\n'
    )
    assert not _find_dag_violations(clean_dag, Path("asr/ok.cpp")), _find_dag_violations(clean_dag, Path("asr/ok.cpp"))
    assert not _find_dag_violations(
        '// #import <CoreML/CoreML.h>\nconstexpr const char *s = R"(\n#include <Foundation/Foundation.h>\n)";\n',
        Path("core/ok.cpp"),
    )

    # 4. FSM purity detector (nested switch default:, ambient clocks, comments/strings, glob discovery)
    nested_fsm_bad = (
        "void step(State s, Event e) {\n"
        "  switch (s) {\n"
        "    case State::idle:\n"
        "      switch (e) {\n"
        "        case Event::start: break;\n"
        "        default: break;\n"
        "      }\n"
        "      auto t = std::chrono::system_clock::now();\n"
        "      break;\n"
        "  }\n"
        "}\n"
    )
    fsm_hits = _find_fsm_violations(nested_fsm_bad, "src/daemon/bad_fsm.hpp")
    assert len(fsm_hits) == 2, fsm_hits
    assert _find_fsm_violations("auto x = gettimeofday(&tv, nullptr);\n", "src/core/stream.cpp")
    assert _find_fsm_violations("auto y = time(nullptr);\n", "src/core/stream.cpp")
    assert _find_wall_clock_calls("double t = CFAbsoluteTimeGetCurrent();\n", "src/cli/download.mm")
    assert _find_wall_clock_calls("id d = [NSDate date];\n", "src/platform/hud.mm")
    assert _find_wall_clock_calls("clock_gettime(CLOCK_REALTIME, &ts);\n", "src/daemon/ipc.cpp")
    clean_fsm = (
        "// default: is forbidden; system_clock is forbidden\n"
        "/* default: gettimeofday() time(0) CFAbsoluteTimeGetCurrent() */\n"
        'const char *msg = "default: system_clock time(0)";\n'
        'const char *raw = R"x(switch (e) { default: break; })x";\n'
        "void step(State s, uint64_t monotonic_us) { switch (s) { case State::idle: break; } }\n"
    )
    assert not _find_fsm_violations(clean_fsm, "src/daemon/ok_fsm.hpp")
    with tempfile.TemporaryDirectory() as td:
        tmp_src = Path(td)
        (tmp_src / "core").mkdir()
        (tmp_src / "daemon").mkdir()
        (tmp_src / "core" / "stream.cpp").write_text("", encoding="utf-8")
        (tmp_src / "core" / "stream.hpp").write_text("", encoding="utf-8")
        (tmp_src / "daemon" / "hotkey_mailbox.hpp").write_text("", encoding="utf-8")
        (tmp_src / "daemon" / "session_fsm.hpp").write_text("", encoding="utf-8")
        (tmp_src / "daemon" / "audio_FSM_extra.cpp").write_text("", encoding="utf-8")
        (tmp_src / "daemon" / "server.cpp").write_text("", encoding="utf-8")
        found_names = [p.name for p in _discover_fsm_files(tmp_src)]
        assert found_names == [
            "stream.cpp",
            "stream.hpp",
            "audio_FSM_extra.cpp",
            "hotkey_mailbox.hpp",
            "session_fsm.hpp",
        ], found_names

    # 5. C99 FFI header detector
    for bad_ffi in (
        "#include <vector>\n#define DICTATE_NONBLOCKING\n",
        "#include <cstdint>\n#define DICTATE_NONBLOCKING\n",
        "#include <atomic>\n#define DICTATE_NONBLOCKING\n",
        "namespace dictate { }\n#define DICTATE_NONBLOCKING\n",
        "std::string x;\n#define DICTATE_NONBLOCKING\n",
        "class Engine {};\n#define DICTATE_NONBLOCKING\n",
        "template<typename T> void f(T);\n#define DICTATE_NONBLOCKING\n",
        "#include <stdint.h>\nvoid f(void);\n",  # missing DICTATE_NONBLOCKING
        '#include "core/realtime.hpp"\n#define DICTATE_NONBLOCKING\n',  # .hpp include in C header
        "#include <filesystem>\n#define DICTATE_NONBLOCKING\n",
    ):
        assert _find_ffi_header_violations(bad_ffi), f"FFI detector missed violation in:\n{bad_ffi}"
    clean_ffi = (
        "#include <stdint.h>\n"
        "#include <stddef.h>\n"
        "// Never include <vector> or namespace or class or std::string\n"
        '/* #include <atomic> template<class T> */\n'
        '#define DICTATE_NONBLOCKING\n'
        "void dictate_ok(void) DICTATE_NONBLOCKING;\n"
    )
    assert not _find_ffi_header_violations(clean_ffi), _find_ffi_header_violations(clean_ffi)

    # 6. Rule 1 mutable-global detector & baseline ratchet
    mg_cases: list[tuple[str, list[tuple[str, str]]]] = [
        ("int g_x = 0;", [("t.cpp", "g_x")]),
        ("static int s_cnt;", [("t.cpp", "s_cnt")]),
        ("namespace { int n_var{1}; }", [("t.cpp", "n_var")]),
        ("namespace outer { namespace inner { static bool g_flag = false; } }", [("t.cpp", "g_flag")]),
        ("volatile sig_atomic_t g_stop = 0;", [("t.cpp", "g_stop")]),
        ('const char *g_ptr = "hi";', [("t.cpp", "g_ptr")]),
        ('const char *const k_ptr = "hi";', []),
        ('constexpr const char *k_ptr = "hi";', []),
        ("extern int g_ext;", []),
        ('extern "C" int g_cext;', []),
        ("extern int g_edef = 5;", [("t.cpp", "g_edef")]),
        ('extern "C" { int g_cdef = 1; extern int g_ok; }', [("t.cpp", "g_cdef")]),
        ("void (*g_cb)(int) = nullptr;", [("t.cpp", "g_cb")]),
        ("void (*const k_cb)(int) = nullptr;", []),
        ("void f(int x = 0, const char *p = nullptr);", []),
        ('std::string g_s("hello");', [("t.cpp", "g_s")]),
        ("Foo g_direct(Bar{1});", [("t.cpp", "g_direct")]),
        ("static_assert(dp_better(DpCell{3, 100, 10}, DpCell{2, 0, 99}));", []),
        ("struct { int a; } g_anon;", [("t.cpp", "g_anon")]),
        ("const struct { int a; } k_anon = {1};", []),
        ("typedef struct { int a; } my_t;", []),
        ("static int g_a = 1, g_b = 2;", [("t.cpp", "g_a"), ("t.cpp", "g_b")]),
        ("constinit int g_ci = 0;", [("t.cpp", "g_ci")]),
        ('// int g_c = 1;\n/* static int g_b = 2; */\nconstexpr const char *s = "int g_s = 3;";', []),
        ("#define MAKE_GLOBAL int g_macro = 1;\nvoid foo() { int local = 0; }\nstruct S { int field = 0; };", []),
        ("@implementation Foo {\n  NSFileHandle *_handle;\n}\n- (void)bar { int local = 1; }\n@end\n", []),
        ("@implementation Foo\nstatic int g_objc = 0;\n- (void)bar { int local = 1; }\n@end\n", [("t.cpp", "g_objc")]),
    ]
    for code, expected in mg_cases:
        got = [(r, sym) for r, sym, _, _ in _find_mutable_globals(code, "t.cpp")]
        assert got == expected, f"mutable-global detector mismatch for {code!r}: got {got}, expected {expected}"

    baseline_demo = {("src/demo.cpp", "g_sig"): "POSIX signal flag"}
    ok_findings = _find_mutable_globals("volatile sig_atomic_t g_sig = 0;\n", "src/demo.cpp")
    assert not _check_mutable_global_ratchet(ok_findings, baseline_demo)
    regressed_findings = _find_mutable_globals(
        "volatile sig_atomic_t g_sig = 0;\nstatic int g_new = 1;\n", "src/demo.cpp"
    )
    ratchet_hits = _check_mutable_global_ratchet(regressed_findings, baseline_demo)
    assert len(ratchet_hits) == 1 and "g_new" in ratchet_hits[0], ratchet_hits

    # 7. Shell script strictness, SIGPIPE, /tmp/ hygiene, bash -n, and shellcheck detectors
    for bad_sh in (
        "#!/usr/bin/env bash\necho ok\n",
        "#!/usr/bin/env bash\n# set -euo pipefail\necho ok\n",
        "#!/usr/bin/env bash\nset -euo pipefail\ncmd || true\n",
        "#!/usr/bin/env bash\nset -euo pipefail\ncmd || :\n",
        "#!/usr/bin/env bash\nset -euo pipefail\ncmd; true\n",
        "#!/usr/bin/env bash\nset -euo pipefail\nif foo; then\n  bar || true\nfi\n",
        "#!/usr/bin/env bash\nset -euo pipefail\nif [[ $# -gt 0 ]]; then bar || true; fi\n",
        "#!/usr/bin/env bash\nset -euo pipefail\ncmd | grep -q needle\n",
        "#!/usr/bin/env bash\nset -euo pipefail\ncmd | grep -Fq needle\n",
        "#!/usr/bin/env bash\nset -euo pipefail\ncmd | grep -iEq needle\n",
        "#!/usr/bin/env bash\nset -euo pipefail\ncmd | grep --quiet needle\n",
        "#!/usr/bin/env bash\nset -euo pipefail\ncmd |& grep -q needle\n",
        "#!/usr/bin/env bash\nset -euo pipefail\ncmd | head -n 5\n",
        "#!/usr/bin/env bash\nset -euo pipefail\ncmd | head -1\n",
        "#!/usr/bin/env bash\nset -euo pipefail\ncmd | head\n",
        "#!/usr/bin/env bash\nset -euo pipefail\ncmd |& head -c 16\n",
        "#!/usr/bin/env bash\nset -euo pipefail\nOUT=/tmp/ane-dictate.log\n",
        '#!/usr/bin/env bash\nset -euo pipefail\nOUT="/tmp/ane-dictate.log"\n',
        "#!/usr/bin/env bash\nset -euo pipefail\nOUT='/tmp/ane-dictate.log'\n",
        "#!/usr/bin/env bash\nset -euo pipefail\nOUT='/tmp/ane-${WORKTREE_HASH}.log'\n",
        "#!/usr/bin/env bash\nset -euo pipefail\necho hi >/private/tmp/out.txt\n",
    ):
        assert _find_shell_violations(bad_sh, "scripts/bad.sh"), f"shell detector missed:\n{bad_sh}"
    clean_sh = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "# cmd || true, cmd | grep -q, cmd | head, and /tmp/static.log are forbidden\n"
        'echo "never write || true or ; true or | grep -q or | head"\n'
        "echo 'literal || : here'\n"
        "rc=0\n"
        "cmd || rc=$?\n"
        'out="$(cmd)"\n'
        'grep -Fq "needle" <<<"${out}"\n'
        "cmd || grep -q needle file.txt\n"
        "head -n 5 file.txt\n"
        "cmd | awk 'NR <= 5'\n"
        "git rev-parse HEAD\n"
        'TMP_DIR="$(mktemp -d)"\n'
        'TMP_TPL="$(mktemp -d /tmp/ane-dictate.XXXXXX)"\n'
        "TMP_SQ=\"$(mktemp -d '/tmp/ane-dictate.XXXXXX')\"\n"
        'BASE="${TMPDIR:-/tmp}"\n'
        'SCOPED="/tmp/ane-dictate-${WORKTREE_HASH}/out.log"\n'
        'PID_SCOPED="/tmp/ane-dictate-$$.log"\n'
        "cp build/tmp/out dest\n"
    )
    assert not _find_shell_violations(clean_sh, "scripts/ok.sh"), _find_shell_violations(clean_sh, "scripts/ok.sh")

    sc_bin = _find_shellcheck_bin()
    assert sc_bin.is_file(), f"resolved shellcheck binary missing: {sc_bin}"
    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        ok_sh = tmp_dir / "ok.sh"
        ok_sh.write_text('#!/usr/bin/env bash\nset -euo pipefail\necho "ok"\n', encoding="utf-8")
        assert not _check_shell_syntax_and_lint([ok_sh], shellcheck_bin=sc_bin)

        bad_syntax_sh = tmp_dir / "bad_syntax.sh"
        bad_syntax_sh.write_text("#!/usr/bin/env bash\nset -euo pipefail\nif true; then\n", encoding="utf-8")
        syntax_hits = _check_shell_syntax_and_lint([bad_syntax_sh], shellcheck_bin=sc_bin)
        assert any("bash -n" in h for h in syntax_hits), syntax_hits

        bad_sc_sh = tmp_dir / "bad_sc2261.sh"
        bad_sc_sh.write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            'val="hi"\npython3 - <<<"${val}" <<\'PY\'\nimport sys\nprint(sys.stdin.read())\nPY\n',
            encoding="utf-8",
        )
        sc_hits = _check_shell_syntax_and_lint([bad_sc_sh], shellcheck_bin=sc_bin)
        assert any("SC2261" in h for h in sc_hits), sc_hits

    # 8. Scan completeness detector (empty required, empty scanned, missing file, complete set)
    p1, p2 = Path("/fake/a.cpp"), Path("/fake/b.cpp")
    assert _check_scan_completeness(set(), {p1}, "empty-req")
    assert _check_scan_completeness({p1}, set(), "empty-scan")
    assert _check_scan_completeness({p1, p2}, {p1}, "missing-file")
    assert not _check_scan_completeness({p1}, {p1, p2}, "superset-ok")

    # 9. Python relative import resolver
    pkg = ("ane_weights", "cohere")
    rel_tree = ast.parse("from .. import pipeline\nfrom ..pipeline import Stage\nfrom ..pipeline.sub import x\n")
    resolved = [_resolve_import_from(pkg, n) for n in rel_tree.body if isinstance(n, ast.ImportFrom)]
    assert resolved == ["ane_weights", "ane_weights.pipeline", "ane_weights.pipeline.sub"], resolved

    # 10. Sleep-polling ratchet & per-declaration DICTATE_NONBLOCKING verification
    assert _find_sleep_calls("void f() { std::this_thread::sleep_for(ms); }\n", "src/daemon/x.cpp", SLEEP_CALL_BASELINE)
    assert _find_sleep_calls("void f() { usleep(1000); }\n", "src/platform/x.cpp", SLEEP_CALL_BASELINE)
    assert _find_sleep_calls(
        '// sleep_for(1ms);\nconst char *s = "usleep(1)";\nvoid q() { ::nanosleep(&ts, nullptr); }\n',
        "src/ffi/dictate_ffi.cpp",
        SLEEP_CALL_BASELINE,
    )
    assert not _find_sleep_calls(
        '// sleep_for(1ms);\nconst char *s = "usleep(1)";\nvoid q() {}\n',
        "src/ffi/dictate_ffi.cpp",
        SLEEP_CALL_BASELINE,
    )
    nb_sample = (
        "class R {\n"
        "  void record(std::string_view tag = {}) noexcept DICTATE_NONBLOCKING {}\n"
        "  float peak() const noexcept DICTATE_NONBLOCKING;\n"
        "  IngestResult ingest_pcm16(const int16_t *p, size_t n) noexcept;\n"
        "};\n"
    )
    nb_hits = _find_missing_nonblocking_signatures(
        nb_sample, "src/platform/recorder.hpp", ("record", "peak", "ingest_pcm16")
    )
    assert len(nb_hits) == 1 and "ingest_pcm16" in nb_hits[0], nb_hits

    # 11. Repo-wide switch default: ratchet
    assert not _find_default_label_ratchet_violations(
        '// default:\nconst char *s = "default:";\nswitch (c) { case 1: break; default: break; }\n',
        "src/platform/macos.cpp",
        DEFAULT_LABEL_BASELINE,
    )
    assert _find_default_label_ratchet_violations(
        "switch (e) { case E::a: break; default: break; }\n",
        "src/daemon/server.cpp",
        DEFAULT_LABEL_BASELINE,
    )
    assert _find_default_label_ratchet_violations(
        "switch (c) { default: break; }\nswitch (d) { default: break; }\n",
        "src/platform/macos.cpp",
        DEFAULT_LABEL_BASELINE,
    )

    # 12. Zero magic Cohere token IDs, zero CoreML GPU fallbacks, and immutable model.stock.safetensors gates
    assert _find_magic_cohere_token_ids("struct V { int eos_id = 3; };\n", "cohere_cpu.hpp", is_python=False)
    assert _find_magic_cohere_token_ids("struct V { int nospeech_id{1}; };\n", "cohere_cpu.hpp", is_python=False)
    assert not _find_magic_cohere_token_ids(
        '// int eos_id = 3;\nstruct V { int eos_id = -1; int nospeech_id = -1; };\n',
        "cohere_cpu.hpp",
        is_python=False,
    )
    assert _find_magic_cohere_token_ids('d = {"eos_id": 3}\n', "export.py", is_python=True)
    assert _find_magic_cohere_token_ids("def f(nospeech_id: int = 1): pass\n", "pipe.py", is_python=True)
    assert not _find_magic_cohere_token_ids(
        'd = {"eos_id": control_ids["<|endoftext|>"]}\ndef f(eos_id: int = -1): pass\n',
        "pipe.py",
        is_python=True,
    )

    assert _find_silent_gpu_compute_units("cfg.computeUnits = MLComputeUnitsAll;\n", "rt.hpp", is_python=False)
    assert _find_silent_gpu_compute_units("cfg.computeUnits = MLComputeUnitsCPUAndGPU;\n", "rt.hpp", is_python=False)
    assert not _find_silent_gpu_compute_units(
        "// MLComputeUnitsAll\ncfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;\n", "rt.hpp", is_python=False
    )
    assert _find_silent_gpu_compute_units("x = ct.ComputeUnit.ALL\n", "exp.py", is_python=True)
    assert _find_silent_gpu_compute_units("x = ComputeUnit.CPU_AND_GPU\n", "exp.py", is_python=True)
    assert not _find_silent_gpu_compute_units("x = ct.ComputeUnit.CPU_AND_NE\n", "exp.py", is_python=True)

    for bad_stock in (
        'save_file(t, d / "model.stock.safetensors")\n',
        "save_safetensors_numpy(d / STOCK_SAFETENSORS_NAME, t)\n",
        '(d / "model.stock.safetensors").unlink()\n',
        '(d / STOCK_SAFETENSORS_NAME).write_bytes(b"x")\n',
        'open(d / "model.stock.safetensors", "wb")\n',
        '(d / STOCK_SAFETENSORS_NAME).open("a")\n',
        "os.replace(tmp, d / STOCK_SAFETENSORS_NAME)\n",
    ):
        assert _find_stock_safetensors_mutations(bad_stock, "bad.py"), f"missed stock mutation: {bad_stock}"
    clean_stock = (
        'p = d / STOCK_SAFETENSORS_NAME\n'
        'if p.is_file(): f = open(p, "rb")\n'
        'save_file(t, d / "cpu_head.safetensors")\n'
    )
    assert not _find_stock_safetensors_mutations(clean_stock, "ok.py")

    # 13. Low-QoS priority-inversion ban & notification-observer teardown balance
    for bad_qos in (
        "dispatch_get_global_queue(QOS_CLASS_BACKGROUND, 0);\n",
        "dispatch_get_global_queue(QOS_CLASS_UTILITY, 0);\n",
        "pthread_set_qos_class_self_np(QOS_CLASS_DEFAULT, 0);\n",
        "dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_LOW, 0);\n",
        "setpriority(PRIO_DARWIN_BG, 0, 1);\n",
    ):
        assert _find_low_qos_tiers(bad_qos, "src/bad.cpp"), f"missed low QoS tier: {bad_qos}"
    assert not _find_low_qos_tiers(
        "// QOS_CLASS_BACKGROUND\nconst char *s = \"QOS_CLASS_UTILITY\";\n"
        "pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);\n",
        "src/ok.cpp",
    )
    assert _find_unbalanced_notification_observers(
        "[nc addObserverForName:n object:nil queue:q usingBlock:^(NSNotification *){}];\n",
        "src/platform/bad.mm",
    )
    assert _find_unbalanced_notification_observers(
        "CFNotificationCenterAddObserver(c, h, cb, name, nullptr, 0);\n",
        "src/platform/bad.cpp",
    )
    assert not _find_unbalanced_notification_observers(
        "// addObserverForName: ignored in comment\n"
        "id tok = [nc addObserverForName:n object:nil queue:q usingBlock:^(NSNotification *){}];\n"
        "[nc removeObserver:tok];\n"
        "CFNotificationCenterAddObserver(c, h, cb, name, nullptr, 0);\n"
        "CFNotificationCenterRemoveObserver(c, h, name, nullptr);\n",
        "src/platform/ok.mm",
    )

    # 14. Single-source C++ DRY detector
    assert _find_cpp_dry_regressions('const char *prec_tag(Precision p) { return "q8"; }\n', "src/asr/x.cpp")
    assert _find_cpp_dry_regressions("class JsonReader {};\n", "src/asr/x.cpp")
    assert _find_cpp_dry_regressions("size_t utf8_seq_len(std::string_view s, size_t i) { return 1; }\n", "src/x.cpp")
    assert not _find_cpp_dry_regressions("size_t n = utf8_seq_len(s, 0);\n", "src/core/transcript.cpp")
    assert not _find_cpp_dry_regressions("class JsonReader {};\n", "src/core/json.hpp")
    assert _find_cpp_dry_regressions(
        "inline bool is_finite_f32(float x) noexcept DICTATE_NONBLOCKING { return true; }\n", "src/platform/hud.mm"
    )
    assert not _find_cpp_dry_regressions(
        "inline bool is_finite_f32(float x) noexcept DICTATE_NONBLOCKING { return true; }\n", "src/core/realtime.hpp"
    )
    assert not _find_cpp_dry_regressions(
        "void f(float x, bool ok) { if (detail::is_finite_f32(x) && ok) {} }\n", "src/ffi/dictate_ffi.cpp"
    )
    assert _find_cpp_dry_regressions("void f() { prompt_accessibility(); }\n", "src/platform/macos.cpp")
    assert _find_cpp_dry_regressions("void f() { (void)kAXTrustedCheckOptionPrompt; }\n", "src/daemon/server.cpp")
    assert not _find_cpp_dry_regressions("bool prompt_accessibility() { return true; }\n", "src/platform/macos.cpp")
    assert not _find_cpp_dry_regressions("void f() { (void)prompt_accessibility(); }\n", "src/daemon/ports.hpp")
    assert _find_cpp_dry_regressions("#include <cctype>\n", "src/cli/main.cpp")
    assert _find_cpp_dry_regressions("char f(unsigned char c) { return std::tolower(c); }\n", "src/platform/macos.cpp")
    assert _find_cpp_dry_regressions(
        'bool f(std::string_view s) { return s.rfind("OK ", 0) == 0; }\n', "src/cli/main.cpp"
    )
    assert not _find_cpp_dry_regressions(
        "size_t f(std::string_view s) { return s.rfind('/'); }\n", "src/platform/macos.cpp"
    )
    assert _find_cpp_dry_regressions(
        "constexpr char fold_ascii_lower(char c) noexcept { return c; }\n", "src/cli/batch.cpp"
    )
    assert not _find_cpp_dry_regressions(
        "constexpr char fold_ascii_lower(char c) noexcept { return c; }\n", "src/core/types.hpp"
    )
    assert _find_unpromoted_std_threads("void f() { std::thread t([]{}); t.join(); }\n", "src/platform/bad.cpp")
    assert _find_unpromoted_std_threads("void f() { std::thread t{[]{}}; t.join(); }\n", "src/platform/bad.cpp")
    # Multi-thread file with 2 spawns and only 1 QoS promotion must fail!
    assert _find_unpromoted_std_threads(
        "void f() {\n"
        "  std::thread a([]{ pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0); });\n"
        "  std::thread b([]{});\n"
        "  a.join(); b.join();\n"
        "}\n",
        "src/daemon/bad_multi.cpp",
    )
    assert _find_unpromoted_std_threads(
        'void f() { auto q = dispatch_queue_create("x", DISPATCH_QUEUE_SERIAL); (void)q; }\n',
        "src/platform/bad_gcd.cpp",
    )
    assert not _find_unpromoted_std_threads(
        "void f() { std::thread t([]{ pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0); }); t.join(); }\n",
        "src/platform/ok.cpp",
    )
    assert not _find_unpromoted_std_threads(
        "void f() {\n"
        "  auto attr = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);\n"
        '  auto q = dispatch_queue_create("x", attr); (void)q;\n'
        "}\n",
        "src/platform/ok_gcd.cpp",
    )

    # 15. Non-constexpr function-local static & class static data member detector + Python silent broad-except detector
    for bad_static in (
        "void f() { static int counter = 0; ++counter; }\n",
        "void f() { static const Foo inst = make_foo(); }\n",
        "void f() { static std::atomic<int> seq{0}; }\n",
        "struct S { static int x; };\n",
        "struct S { static inline int x = 0; };\n",
        "struct S { static const Foo x; };\n",
        "struct S { static void (*cb)(int); };\n",
    ):
        assert _find_non_constexpr_local_or_member_statics(bad_static, "src/bad.cpp"), (
            f"missed local/member static: {bad_static}"
        )
    clean_static = (
        "struct S {\n"
        "  static constexpr int kMax = 8;\n"
        "  static void on_cb(void *ctx) { static constexpr char kHex[] = \"01\"; (void)kHex; (void)ctx; }\n"
        "};\n"
    )
    assert not _find_non_constexpr_local_or_member_statics(clean_static, "src/ok.cpp")

    for bad_py_exc in (
        "try:\n    work()\nexcept:\n    raise\n",
        "try:\n    work()\nexcept Exception:\n    pass\n",
        "try:\n    work()\nexcept BaseException as exc:\n    log(exc)\n",
        "try:\n    work()\nexcept (ValueError, Exception):\n    return None\n",
    ):
        assert _find_silent_broad_excepts(bad_py_exc, "bad.py"), f"missed silent broad except: {bad_py_exc}"
    clean_py_exc = (
        "try:\n    work()\nexcept ValueError:\n    pass\n"
        "try:\n    swap()\nexcept BaseException:\n    cleanup()\n    raise\n"
    )
    assert not _find_silent_broad_excepts(clean_py_exc, "ok.py")

    # 16. Silent host execution detector (zero afplay/ffplay/speaker APIs or say without -o / -v ?)
    for bad_py_audio in (
        'import subprocess\nsubprocess.run(["afplay", "sample.wav"])\n',
        'import subprocess\nsubprocess.run(["/usr/bin/afplay", "sample.wav"])\n',
        'import subprocess\nsubprocess.run(["ffplay", "-nodisp", "sample.wav"])\n',
        'import subprocess\nsubprocess.run(["/usr/bin/say", "hello world"])\n',
        'import subprocess\nsubprocess.run([SAY_BIN, "-v", "Samantha", "hello world"])\n',
        'import subprocess\ncmd = ["/usr/bin/say", "hello"]\nsubprocess.run(cmd)\n',
        'import subprocess\nsubprocess.run(["say", "hello"])\n',
        'import os\nos.system("afplay sample.wav")\n',
        'import os\nos.system("/usr/bin/say hello")\n',
        's = AVSpeechSynthesizer()\n',
        'NSBeep()\n',
    ):
        assert _find_audible_speaker_violations(bad_py_audio, "bad_audio.py", kind="python"), (
            f"missed Python audible speaker violation: {bad_py_audio}"
        )
    clean_py_audio = (
        'import subprocess\n'
        'from pathlib import Path\n'
        'SAY_BIN = "/usr/bin/say"\n'
        'if Path(SAY_BIN).is_file():\n'
        '    subprocess.run([SAY_BIN, "-v", "?"], check=False)\n'
        '    cmd = [SAY_BIN, "-o", "out.wav", "--data-format=LEI16@16000"]\n'
        '    subprocess.run(cmd, check=True)\n'
        '    subprocess.run(["/usr/bin/say", "-v", "Daniel", "-o", "out.aiff", "hello"], check=True)\n'
    )
    assert not _find_audible_speaker_violations(clean_py_audio, "ok_audio.py", kind="python"), (
        _find_audible_speaker_violations(clean_py_audio, "ok_audio.py", kind="python")
    )

    for bad_sh_audio in (
        "#!/usr/bin/env bash\nset -euo pipefail\nafplay tests/fixtures/sample_en.wav\n",
        "#!/usr/bin/env bash\nset -euo pipefail\n/usr/bin/say 'hello from macbook'\n",
        "#!/usr/bin/env bash\nset -euo pipefail\nsay -v Samantha 'hello'\n",
    ):
        assert _find_audible_speaker_violations(bad_sh_audio, "scripts/bad.sh", kind="shell"), (
            f"missed shell audible speaker violation: {bad_sh_audio}"
        )
    clean_sh_audio = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "# Never run afplay or say without -o\n"
        "/usr/bin/say -v '?' >/dev/null\n"
        "/usr/bin/say -o /tmp/ane-$$.aiff 'offline only'\n"
    )
    assert not _find_audible_speaker_violations(clean_sh_audio, "scripts/ok.sh", kind="shell"), (
        _find_audible_speaker_violations(clean_sh_audio, "scripts/ok.sh", kind="shell")
    )

    for bad_cpp_audio in (
        'void f() { NSBeep(); }\n',
        'void f() { id s = [[NSSpeechSynthesizer alloc] init]; (void)s; }\n',
        'void f() { AudioServicesPlaySystemSound(1000); }\n',
        'void f() { system("afplay sample.wav"); }\n',
    ):
        assert _find_audible_speaker_violations(bad_cpp_audio, "src/bad.mm", kind="cpp"), (
            f"missed C++/ObjC++ audible speaker violation: {bad_cpp_audio}"
        )
    clean_cpp_audio = (
        '// Never call NSBeep() or afplay\n'
        'void f() { int say_count = 0; (void)say_count; }\n'
    )
    assert not _find_audible_speaker_violations(clean_cpp_audio, "src/ok.mm", kind="cpp")


def test_zero_mutexes_or_blocking_primitives_in_src_tools_and_tests() -> None:
    violations: list[str] = []
    for root in (SRC_ROOT, TOOLS_ROOT, TESTS_ROOT):
        for path in _iter_cpp_files(root):
            rel = path.relative_to(REPO_ROOT).as_posix()
            raw = _CACHE.raw(path)
            violations.extend(_find_forbidden_sync(raw, rel))
            if root in (SRC_ROOT, TOOLS_ROOT):
                violations.extend(_find_forbidden_yields(raw, rel))
            if root is SRC_ROOT:
                violations.extend(_find_forbidden_regex(raw, rel))
    for path in sorted((PYTHON_ROOT / "ane_weights").rglob("*.py")):
        rel = path.relative_to(REPO_ROOT).as_posix()
        violations.extend(_find_python_regex_imports(_CACHE.raw(path), rel))
    assert not violations, "Lock-free / zero-spin / zero-regex rule violated:\n" + "\n".join(violations)


def test_physical_module_dag_has_zero_upward_includes() -> None:
    """Enforces core -> ane -> asr -> {platform, daemon} -> cli DAG and pure-C++ src/core/ boundary."""
    files = _iter_cpp_files(SRC_ROOT)
    assert files, "src/ C++/ObjC++ file list is empty"
    violations: list[str] = []
    for path in files:
        violations.extend(_find_dag_violations(_CACHE.raw(path), path.relative_to(SRC_ROOT)))
    fsm_hdr = _CACHE.raw(SRC_ROOT / "daemon" / "session_fsm.hpp")
    if '"platform/' in fsm_hdr or "<platform/" in fsm_hdr:
        violations.append("daemon/session_fsm.hpp must not include platform/ headers (use core/hud_state.hpp)")
    for ffi_path in _iter_cpp_files(SRC_ROOT / "ffi"):
        ffi_raw = _CACHE.raw(ffi_path)
        if '"asr/cohere/' in ffi_raw or "<asr/cohere/" in ffi_raw:
            violations.append(
                f"{ffi_path.relative_to(SRC_ROOT)} must not include asr/cohere/ internals (use asr/coreml_backend.hpp)"
            )
    for base_name in ("transcriber.hpp", "transcriber.cpp"):
        base_raw = _CACHE.raw(SRC_ROOT / "asr" / base_name)
        if '"asr/cohere/' in base_raw or "<asr/cohere/" in base_raw or '"asr/coreml_backend.hpp"' in base_raw:
            violations.append(
                f"asr/{base_name} must not include backend headers (keep libdictate_asr.a cycle-free)"
            )
    cmake_raw = (REPO_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    for m_link in re.finditer(r"target_link_libraries\(\s*dictate_asr\b([^)]*)\)", cmake_raw, flags=re.S):
        if "dictate_cohere_coreml" in m_link.group(1):
            violations.append("CMakeLists.txt: dictate_asr must not link dictate_cohere_coreml")
    for m_link in re.finditer(r"target_link_libraries\(\s*dictate_core\b([^)]*)\)", cmake_raw, flags=re.S):
        if "dictate_config" in m_link.group(1):
            violations.append("CMakeLists.txt: dictate_core must not link desktop-only dictate_config")
    assert not violations, "Module DAG violated:\n" + "\n".join(violations)


def test_fsm_purity_zero_default_and_ambient_clocks() -> None:
    """Enforces exhaustive enum switches in discovered FSMs and zero non-monotonic wall clocks across all of src/."""
    fsm_files = _discover_fsm_files(SRC_ROOT)
    assert fsm_files, "No FSM files discovered under src/ (expected *fsm*, stream.{hpp,cpp}, hotkey_mailbox.hpp)"
    violations: list[str] = []
    for path in fsm_files:
        violations.extend(_find_fsm_violations(_CACHE.raw(path), path.relative_to(REPO_ROOT).as_posix()))
    for path in _iter_cpp_files(SRC_ROOT):
        violations.extend(_find_wall_clock_calls(_CACHE.raw(path), path.relative_to(REPO_ROOT).as_posix()))
    assert not violations, "FSM purity / monotonic-clock rule violated:\n" + "\n".join(violations)


def test_repo_wide_default_label_ratchet_in_src() -> None:
    """Enforces DEFAULT_LABEL_BASELINE across all C/C++/ObjC++ files in src/, tools/, and tests/."""
    violations: list[str] = []
    for root in (SRC_ROOT, TOOLS_ROOT, TESTS_ROOT):
        files = _iter_cpp_files(root)
        assert files, f"{root.relative_to(REPO_ROOT)}/ C++/ObjC++ file list is empty"
        for path in files:
            rel = path.relative_to(REPO_ROOT).as_posix()
            violations.extend(_find_default_label_ratchet_violations(_CACHE.raw(path), rel, DEFAULT_LABEL_BASELINE))
    for rel in sorted(DEFAULT_LABEL_BASELINE):
        if not (REPO_ROOT / rel).is_file():
            violations.append(f"DEFAULT_LABEL_BASELINE references non-existent file '{rel}'")
    assert not violations, "Repo-wide 'default:' switch ratchet violated:\n" + "\n".join(violations)


def test_ios_shared_ane_layer_has_zero_private_ane_symbols() -> None:
    for rel in ("ane/fp16.hpp", "ane/fp16.cpp", "ane/safetensors.hpp", "ane/safetensors.cpp"):
        code = _CACHE.stripped(SRC_ROOT / rel)
        assert "AppleNeuralEngine" not in code and "_ANE" not in code and "<ane/ane" not in code, (
            f"src/{rel} must remain portable to iOS without private ANE dependencies"
        )


def test_zero_fp32_ane_surface_calls_or_dead_f32_transpose() -> None:
    for root in (SRC_ROOT, TOOLS_ROOT, TESTS_ROOT):
        for path in _iter_cpp_files(root):
            code = _CACHE.stripped(path)
            rel = path.relative_to(REPO_ROOT)
            assert "AppleNeuralEngine" not in code and "_ANE" not in code and "<ane/ane" not in code, (
                f"{rel} must not reference private ANE APIs"
            )
            assert "<mlx/" not in code, f"{rel} must not depend on MLX C++ headers"
            assert "session_.write(" not in code and "session_.read(" not in code, (
                f"{rel} must use binary16 ANE surfaces"
            )
            assert "transpose_planar_f32_to_row_checked" not in code, (
                f"{rel} must not reintroduce dead FP32 planar transpose"
            )


def test_zero_silent_or_true_in_shell_scripts() -> None:
    shell_scripts = _iter_shell_scripts()
    assert shell_scripts, "shell script file list is empty (expected scripts/*.sh and .githooks/*)"
    violations: list[str] = []
    for path in shell_scripts:
        violations.extend(_find_shell_violations(_CACHE.raw(path), path.relative_to(REPO_ROOT).as_posix()))
    assert not violations, "Shell script strictness / SIGPIPE / /tmp hygiene violated:\n" + "\n".join(violations)


def test_shell_scripts_pass_bash_n_and_shellcheck() -> None:
    """Enforces `bash -n` and `shellcheck -s bash -S warning` across all scripts/*.sh and .githooks/*."""
    shell_scripts = _iter_shell_scripts()
    assert shell_scripts, "shell script file list is empty (expected scripts/*.sh and .githooks/*)"
    violations = _check_shell_syntax_and_lint(shell_scripts)
    assert not violations, "Shell syntax / shellcheck static gate violated:\n" + "\n".join(violations)


def _github_heading_slugs(markdown_text: str) -> set[str]:
    """Compute GitHub-compatible heading anchor slugs for a Markdown file."""
    slugs: set[str] = set()
    counts: dict[str, int] = {}
    in_fence = False
    for line in markdown_text.splitlines():
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = re.match(r"^\s{0,3}#{1,6}\s+(.+?)\s*$", line)
        if not m:
            continue
        heading = m.group(1)
        heading = re.sub(r"`([^`]*)`", r"\1", heading)
        heading = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", heading)
        heading = re.sub(r"<[^>]+>", "", heading)
        heading = heading.strip().lower()
        slug = re.sub(r"[^\w\- ]", "", heading, flags=re.UNICODE).replace(" ", "-")
        if not slug:
            continue
        seen = counts.get(slug, 0)
        counts[slug] = seen + 1
        slugs.add(slug if seen == 0 else f"{slug}-{seen}")
    return slugs


def _iter_markdown_files(root: Path) -> list[Path]:
    md_files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if not d.startswith(".") and d not in {".venv", ".git", "build", "_deps"}
        )
        for name in sorted(filenames):
            if name.endswith(".md"):
                md_files.append(Path(dirpath) / name)
    return md_files


def test_markdown_relative_links_and_assets_exist() -> None:
    md_link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)|(?:src(?:set)?|href)=\"([^\"]+)\"")
    backtick_repo_path_re = re.compile(
        r"`((?:src|tests|tools|export|python|scripts|bench|Formula|docs)/[A-Za-z0-9_./-]+)(?:::[^`]*)?`"
    )
    active_rule_docs = {
        (REPO_ROOT / "CODING_RULES.md").resolve(),
        (REPO_ROOT / "AGENTS.md").resolve(),
        (REPO_ROOT / "README.md").resolve(),
        *(p.resolve() for p in SRC_ROOT.rglob("README.md")),
        (PYTHON_ROOT / "ane_weights" / "README.md").resolve(),
        (BENCH_ROOT / "README.md").resolve(),
        (REPO_ROOT / "docs" / "cohere-transcribe-architecture.md").resolve(),
        (REPO_ROOT / "docs" / "homebrew-2026.md").resolve(),
    }
    violations: list[str] = []
    slug_cache: dict[Path, set[str]] = {}

    def slugs_for(path: Path) -> set[str]:
        if path not in slug_cache:
            slug_cache[path] = _github_heading_slugs(_CACHE.raw(path))
        return slug_cache[path]

    for md_path in _iter_markdown_files(REPO_ROOT):
        in_fence = False
        for lineno, line in enumerate(_CACHE.raw(md_path).splitlines(), start=1):
            if line.lstrip().startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            for m in md_link_re.finditer(line):
                raw_target = (m.group(1) or m.group(2) or "").strip()
                if not raw_target or raw_target.startswith(("http://", "https://", "mailto:")):
                    continue
                if raw_target.startswith("#"):
                    anchor = raw_target[1:]
                    if anchor and anchor not in slugs_for(md_path):
                        violations.append(
                            f"{md_path.relative_to(REPO_ROOT)}:{lineno}: missing local heading anchor '{raw_target}'"
                        )
                    continue
                parts = raw_target.split(" ", 1)[0].split("#", 1)
                target_path = parts[0]
                anchor = parts[1] if len(parts) > 1 else ""
                if not target_path:
                    continue
                resolved = (md_path.parent / target_path).resolve()
                if not resolved.exists():
                    violations.append(f"{md_path.relative_to(REPO_ROOT)}:{lineno}: broken relative path '{raw_target}'")
                elif anchor and resolved.is_file() and resolved.suffix.lower() == ".md":
                    if anchor not in slugs_for(resolved):
                        violations.append(
                            f"{md_path.relative_to(REPO_ROOT)}:{lineno}: missing anchor '#{anchor}' in '{target_path}'"
                        )
            if md_path.resolve() in active_rule_docs and not re.search(
                r"\b(?:historical|retired)\b", line, re.IGNORECASE
            ):
                for m_bt in backtick_repo_path_re.finditer(line):
                    ref_rel = m_bt.group(1)
                    if "*" in ref_rel or "{" in ref_rel or "<" in ref_rel:
                        continue
                    if not (REPO_ROOT / ref_rel).exists():
                        violations.append(
                            f"{md_path.relative_to(REPO_ROOT)}:{lineno}: stale backticked repo path '{ref_rel}'"
                        )
    assert not violations, "Broken relative Markdown/asset/anchor/code-path links:\n" + "\n".join(violations)


def _declared_versions() -> dict[str, str]:
    """The semantic version each release manifest declares; a manifest without one fails loudly."""
    cmake = re.search(
        r"^project\(\s*ane_dictate\s+VERSION\s+(\d+\.\d+\.\d+)\b",
        _CACHE.raw(REPO_ROOT / "CMakeLists.txt"),
        flags=re.MULTILINE,
    )
    assert cmake, "CMakeLists.txt: no project(ane_dictate VERSION X.Y.Z ...) declaration"
    pyproject = tomllib.loads(_CACHE.raw(REPO_ROOT / "pyproject.toml"))["project"]["version"]
    init = re.search(
        r'^__version__\s*=\s*"(\d+\.\d+\.\d+)"\s*$',
        _CACHE.raw(REPO_ROOT / "python" / "ane_weights" / "__init__.py"),
        flags=re.MULTILINE,
    )
    assert init, 'python/ane_weights/__init__.py: no __version__ = "X.Y.Z" declaration'
    formula = re.search(
        r'^\s*url\s+"https://github\.com/[^"]+/archive/refs/tags/v(\d+\.\d+\.\d+)\.tar\.gz"\s*$',
        _CACHE.raw(REPO_ROOT / "Formula" / "ane-dictate.rb"),
        flags=re.MULTILINE,
    )
    assert formula, "Formula/ane-dictate.rb: no tagged vX.Y.Z.tar.gz release URL declaration"
    return {
        "CMakeLists.txt": cmake.group(1),
        "pyproject.toml": pyproject,
        "python/ane_weights/__init__.py": init.group(1),
        "Formula/ane-dictate.rb": formula.group(1),
    }


def test_zero_sleep_polling_in_src() -> None:
    """Prevents replacing banned locks/CVs with sleep_for/usleep polling loops in production src/."""
    files = _iter_cpp_files(SRC_ROOT)
    assert files, "src/ C++/ObjC++ file list is empty"
    violations: list[str] = []
    for path in files:
        rel = path.relative_to(REPO_ROOT).as_posix()
        violations.extend(_find_sleep_calls(_CACHE.raw(path), rel, SLEEP_CALL_BASELINE))
    assert not violations, "Sleep-polling ban violated:\n" + "\n".join(violations)


def test_zero_duplicate_cpp_primitives() -> None:
    """Enforces single-source-of-truth DRY primitives across src/."""
    violations: list[str] = []
    for path in _iter_cpp_files(SRC_ROOT):
        rel = path.relative_to(REPO_ROOT).as_posix()
        violations.extend(_find_cpp_dry_regressions(_CACHE.raw(path), rel))
    assert not violations, "C++ DRY single-source rule violated:\n" + "\n".join(violations)


def test_zero_low_qos_priority_inversion_and_balanced_observers() -> None:
    """Enforces zero low/default QoS priority inversion in src/+tools/ and balanced notification observers in src/."""
    violations: list[str] = []
    for root in (SRC_ROOT, TOOLS_ROOT):
        for path in _iter_cpp_files(root):
            rel = path.relative_to(REPO_ROOT).as_posix()
            violations.extend(_find_low_qos_tiers(_CACHE.raw(path), rel))
    for path in _iter_cpp_files(SRC_ROOT):
        rel = path.relative_to(REPO_ROOT).as_posix()
        raw = _CACHE.raw(path)
        violations.extend(_find_unbalanced_notification_observers(raw, rel))
        violations.extend(_find_unpromoted_std_threads(raw, rel))
    assert not violations, "QoS / observer-teardown rule violated:\n" + "\n".join(violations)


def test_c99_ffi_header_and_realtime_nonblocking_annotations() -> None:
    ffi_violations = _find_ffi_header_violations(_CACHE.raw(SRC_ROOT / "ffi" / "dictate_ffi.h"))
    assert not ffi_violations, "C99 FFI header rule violated:\n" + "\n".join(ffi_violations)
    nb_violations: list[str] = []
    for rel, required_fns in REQUIRED_NONBLOCKING_SIGNATURES.items():
        nb_violations.extend(
            _find_missing_nonblocking_signatures(_CACHE.raw(SRC_ROOT / rel), f"src/{rel}", required_fns)
        )
    assert not nb_violations, "Per-declaration DICTATE_NONBLOCKING verification failed:\n" + "\n".join(nb_violations)


def test_cmake_enforces_unit_timeouts_and_switch_enum() -> None:
    cmake_text = _CACHE.raw(REPO_ROOT / "CMakeLists.txt")
    assert "$<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>" in cmake_text, (
        "CMakeLists.txt must enable -fobjc-arc globally on all OBJCXX (.mm) targets via objcxx_arc_flags"
    )
    assert "-Wglobal-constructors" in cmake_text and "-Wexit-time-destructors" in cmake_text, (
        "CMakeLists.txt must enable both -Wglobal-constructors and -Wexit-time-destructors on CXX/OBJCXX targets"
    )
    # Every add_test(NAME <name> ...) in CMakeLists.txt must carry an explicit bounded TIMEOUT.
    test_names = re.findall(r"add_test\(\s*NAME\s+([^\s)]+)", cmake_text)
    assert test_names, "CMakeLists.txt registered zero add_test() entries"
    for tname in test_names:
        assert re.search(
            rf"set_tests_properties\(\s*{re.escape(tname)}\s+PROPERTIES\b[^)]*\bTIMEOUT\s+\d+",
            cmake_text,
        ), f"CMakeLists.txt test '{tname}' is missing an explicit bounded TIMEOUT"
    # Every tests/unit/*_test.cpp file must be wired into CMakeLists.txt so unit tests are never silently orphaned.
    unit_files = sorted((TESTS_ROOT / "unit").glob("*_test.cpp"))
    assert unit_files, "tests/unit/*_test.cpp list is empty"
    for unit_path in unit_files:
        rel_unit = unit_path.relative_to(REPO_ROOT).as_posix()
        assert rel_unit in cmake_text, f"CMakeLists.txt does not register unit test source '{rel_unit}'"
    for target in (
        "dictate_core",
        "dictate_ane_io",
        "dictate_int8",
        "dictate_cohere_core",
        "dictate_cohere_coreml",
        "dictate_asr",
        "dictate_ffi",
        "dictate_daemon",
        "ane-dictate",
        "eval-stream",
        "e2e-ui-harness",
        "${ARG_TARGET}",
    ):
        assert re.search(
            rf"target_compile_options\(\s*{re.escape(target)}\s+PRIVATE\s+\$\{{strict_flags\}}\s+\$\{{fsm_switch_flags\}}\s*\)",
            cmake_text,
        ), f"CMakeLists.txt must enable fsm_switch_flags (-Wswitch-enum) on {target}"
    for platform_src in ("src/platform/recorder.cpp", "src/platform/audio_file.cpp", "src/platform/hud.mm"):
        assert re.search(
            rf'set_source_files_properties\(\s*{re.escape(platform_src)}\s+PROPERTIES\s+COMPILE_OPTIONS\s+"[^"]*\$\{{fsm_switch_flags\}}[^"]*"\)',
            cmake_text,
        ), f"CMakeLists.txt must enable fsm_switch_flags (-Wswitch-enum) on {platform_src}"


def test_python_ruff_lint_clean() -> None:
    sibling_ruff = Path(sys.executable).resolve().parent / "ruff"
    ruff_bin = str(sibling_ruff) if sibling_ruff.is_file() else (shutil.which("ruff") or "/opt/homebrew/bin/ruff")
    assert Path(ruff_bin).is_file(), "ruff binary is required to enforce Python static lint gate"
    proc = subprocess.run(
        [ruff_bin, "check", "python", "export", "tests/python", "tests/integration", "scripts", "bench"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"ruff check failed:\n{proc.stdout}\n{proc.stderr}"


def test_release_manifests_declare_one_version() -> None:
    versions = _declared_versions()
    assert len(set(versions.values())) == 1, "Version drift between release manifests: " + ", ".join(
        f"{path} declares {version}" for path, version in versions.items()
    )


def _assert_leaf_only_inverted_package(pkg_dir: Path) -> None:
    rel = pkg_dir.relative_to(REPO_ROOT)
    assert pkg_dir.is_dir(), f"{rel}/ module folder missing"
    banned_names = {"utils.py", "helpers.py", "common.py", "misc.py"}
    py_files = sorted(p.name for p in pkg_dir.glob("*.py"))
    assert not (set(py_files) & banned_names), f"Forbidden grab-bag file in {rel}/: {set(py_files) & banned_names}"
    subfolders = sorted(
        d.name for d in pkg_dir.iterdir() if d.is_dir() and d.name != "__pycache__" and not d.name.startswith(".")
    )
    non_init_py = [name for name in py_files if name != "__init__.py"]
    assert not (subfolders and non_init_py), (
        f"{rel}/ mixes subfolders {subfolders} with leaf modules {non_init_py} (violates inverted tree)"
    )
    init_tree = ast.parse(_CACHE.raw(pkg_dir / "__init__.py"))
    for node in init_tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        if isinstance(node, ast.Import) and all(a.name == "importlib" for a in node.names):
            continue
        if isinstance(node, ast.FunctionDef) and node.name in ("__getattr__", "__dir__"):
            continue
        assert isinstance(node, (ast.ImportFrom, ast.Assign, ast.AnnAssign)), (
            f"{rel}/__init__.py must only declare and re-export, found {type(node).__name__}"
        )


def test_cohere_package_is_leaf_only_inverted_tree() -> None:
    """Enforces Step 4.2/4.5 on python/ane_weights/{cohere,eval,interp}/: leaf-only files, pure re-export __init__."""
    _assert_leaf_only_inverted_package(REPO_ROOT / "python" / "ane_weights" / "cohere")
    _assert_leaf_only_inverted_package(REPO_ROOT / "python" / "ane_weights" / "eval")
    _assert_leaf_only_inverted_package(REPO_ROOT / "python" / "ane_weights" / "interp")


def _resolve_import_from(pkg_parts: tuple[str, ...], node: ast.ImportFrom) -> str:
    """Resolve an absolute or relative ImportFrom node to a dotted module prefix."""
    mod = node.module or ""
    if node.level == 0:
        return mod
    up = node.level - 1
    base = pkg_parts[: len(pkg_parts) - up] if up <= len(pkg_parts) else ()
    if mod:
        return ".".join((*base, mod))
    return ".".join(base)


def test_interp_package_has_zero_cohere_or_legacy_imports() -> None:
    """Enforces one-way DAG: `ane_weights.interp` never imports `ane_weights.cohere` or `ane_weights.pipeline`."""
    interp_dir = REPO_ROOT / "python" / "ane_weights" / "interp"
    py_root = REPO_ROOT / "python"
    banned_pkgs = ("ane_weights.cohere", "ane_weights.pipeline")
    banned_leafs = frozenset({"cohere", "pipeline"})
    violations: list[str] = []
    for py_path in sorted(interp_dir.rglob("*.py")):
        pkg_parts = py_path.parent.relative_to(py_root).parts
        tree = ast.parse(_CACHE.raw(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if any(alias.name == b or alias.name.startswith(b + ".") for b in banned_pkgs):
                        violations.append(f"{py_path.relative_to(REPO_ROOT)}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                resolved = _resolve_import_from(pkg_parts, node)
                raw_mod = f"{'.' * node.level}{node.module or ''}"
                if any(resolved == b or resolved.startswith(b + ".") for b in banned_pkgs):
                    violations.append(f"{py_path.relative_to(REPO_ROOT)}:{node.lineno}: from {raw_mod} import ...")
                elif resolved == "ane_weights":
                    for alias in node.names:
                        if alias.name in banned_leafs:
                            violations.append(
                                f"{py_path.relative_to(REPO_ROOT)}:{node.lineno}: from {raw_mod} import {alias.name}"
                            )
    assert not violations, "interp package must not depend on cohere or pipeline:\n" + "\n".join(violations)


def test_cohere_package_has_zero_legacy_pipeline_imports() -> None:
    """Enforces that Tier-1 Cohere modules never import from legacy `ane_weights.pipeline` (absolute or relative)."""
    cohere_dir = REPO_ROOT / "python" / "ane_weights" / "cohere"
    py_root = REPO_ROOT / "python"
    violations: list[str] = []
    for py_path in sorted(cohere_dir.rglob("*.py")):
        pkg_parts = py_path.parent.relative_to(py_root).parts
        tree = ast.parse(_CACHE.raw(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "ane_weights.pipeline" or alias.name.startswith("ane_weights.pipeline."):
                        violations.append(f"{py_path.relative_to(REPO_ROOT)}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                resolved = _resolve_import_from(pkg_parts, node)
                raw_mod = f"{'.' * node.level}{node.module or ''}"
                if resolved == "ane_weights.pipeline" or resolved.startswith("ane_weights.pipeline."):
                    violations.append(f"{py_path.relative_to(REPO_ROOT)}:{node.lineno}: from {raw_mod} import ...")
                elif resolved == "ane_weights" and any(a.name == "pipeline" for a in node.names):
                    violations.append(
                        f"{py_path.relative_to(REPO_ROOT)}:{node.lineno}: from {raw_mod} import pipeline"
                    )
    assert not violations, "Cohere package must not depend on legacy ane_weights.pipeline:\n" + "\n".join(violations)
    exp_violations: list[str] = []
    for exp_rel in (
        "export/cohere_coreml.py",
        "python/ane_weights/cohere/exporter.py",
        "python/ane_weights/cohere/cpu_head_export.py",
    ):
        exp_path = REPO_ROOT / exp_rel
        exp_tree = ast.parse(_CACHE.raw(exp_path))
        for node in ast.walk(exp_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    name = alias.name
                    if name == "ane_weights.cohere.pipeline" or name.startswith("ane_weights.cohere.pipeline."):
                        exp_violations.append(f"{exp_rel}:{node.lineno}: import {name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "ane_weights.cohere.pipeline" or mod.startswith("ane_weights.cohere.pipeline.") or (
                    node.level > 0 and mod == "pipeline"
                ):
                    exp_violations.append(f"{exp_rel}:{node.lineno}: from {'.' * node.level}{mod} import ...")
    assert not exp_violations, (
        "cohere exporter/cpu_head_export must not import ane_weights.cohere.pipeline (use ane_weights.cohere.audit):\n"
        + "\n".join(exp_violations)
    )


def test_cmake_does_not_install_legacy_parakeet_exporter() -> None:
    """Tier-1 install surface must not ship legacy `export/parakeet_coreml.py`."""
    cmake_text = _CACHE.raw(REPO_ROOT / "CMakeLists.txt")
    assert "parakeet_coreml.py" not in cmake_text, (
        "CMakeLists.txt must not reference or install legacy export/parakeet_coreml.py"
    )


def test_cohere_zero_magic_token_ids_gpu_fallbacks_and_stock_mutations() -> None:
    """Enforces dynamic vocab token IDs, zero CoreML GPU fallbacks, and immutable model.stock.safetensors."""
    violations: list[str] = []
    for path in _iter_cpp_files(SRC_ROOT / "asr" / "cohere"):
        rel = path.relative_to(REPO_ROOT).as_posix()
        violations.extend(_find_magic_cohere_token_ids(_CACHE.raw(path), rel, is_python=False))
    for path in _iter_cpp_files(SRC_ROOT / "asr"):
        rel = path.relative_to(REPO_ROOT).as_posix()
        violations.extend(_find_silent_gpu_compute_units(_CACHE.raw(path), rel, is_python=False))

    cohere_py_files = [EXPORT_ROOT / "cohere_coreml.py", *_iter_py_files(PYTHON_ROOT / "ane_weights" / "cohere")]
    for path in cohere_py_files:
        rel = path.relative_to(REPO_ROOT).as_posix()
        raw = _CACHE.raw(path)
        violations.extend(_find_magic_cohere_token_ids(raw, rel, is_python=True))
        violations.extend(_find_silent_gpu_compute_units(raw, rel, is_python=True))

    for root in (EXPORT_ROOT, PYTHON_ROOT / "ane_weights"):
        for path in _iter_py_files(root):
            rel = path.relative_to(REPO_ROOT).as_posix()
            raw = _CACHE.raw(path)
            violations.extend(_find_stock_safetensors_mutations(raw, rel))
            violations.extend(_find_silent_broad_excepts(raw, rel))

    assert not violations, (
        "Cohere provenance / token-ID / CoreML-compute-unit / silent-except gate violated:\n" + "\n".join(violations)
    )


_ESCAPING_OBJC_BLOCK_PREFIX_RE = re.compile(
    r"(?:"
    r"dispatch_(?:async|after|group_async|source_set_event_handler)\s*\([^;{]*?,\s*|"
    r"usingBlock\s*:\s*|"
    r"completionHandler\s*:\s*|"
    r"nw_path_monitor_set_update_handler\s*\([^;{]*?,\s*|"
    r"=\s*"
    r")\^(?:\s*\([^)]*\))?\s*\{"
)
_CPP_FN_DEF_RE = re.compile(
    r"(?:^|[;{}])\s*(?!if\b|for\b|while\b|switch\b|catch\b|else\b)"
    r"[A-Za-z_~][\w:<>,*\s&]*?\b([A-Za-z_~]\w*)\s*\(([^;{}]*)\)\s*"
    r"(?:const\s*)?(?:noexcept(?:\s*\([^)]*\))?\s*)?(?:DICTATE_NONBLOCKING\s*)?\{"
)
_CPP_REF_PARAM_RE = re.compile(r"(?:^|,)[^,]*?&+\s*([A-Za-z_]\w*)\s*(?:=[^,]*)?(?=,|$)")


def _find_objc_block_ref_captures(source: str, relpath: str) -> list[str]:
    """Catch Objective-C++ escaping blocks capturing C++ reference parameters by dangling reference."""
    code = _strip_cpp_comments_and_strings(source)
    violations: list[str] = []
    for fn_match in _CPP_FN_DEF_RE.finditer(code):
        params = fn_match.group(2)
        if "&" not in params:
            continue
        ref_params = [m.group(1) for m in _CPP_REF_PARAM_RE.finditer(params)]
        if not ref_params:
            continue
        body_open = fn_match.end() - 1
        body_end = _strip_balanced(code, "{", "}", body_open)
        body = code[body_open:body_end]
        for blk in _ESCAPING_OBJC_BLOCK_PREFIX_RE.finditer(body):
            blk_open = blk.end() - 1
            blk_end = _strip_balanced(body, "{", "}", blk_open)
            blk_text = body[blk_open:blk_end]
            for param in ref_params:
                ident_re = re.compile(rf"(?<!\.)(?<!->)(?<!::)\b{re.escape(param)}\b")
                hit = ident_re.search(blk_text)
                if hit is not None:
                    abs_pos = body_open + blk_open + hit.start()
                    lineno = code.count("\n", 0, abs_pos) + 1
                    violations.append(
                        f"{relpath}:{lineno}: escaping ObjC++ block captures C++ reference parameter "
                        f"'{param}' by reference (copy to a local value before the block)"
                    )
    return violations


def test_objc_blocks_never_capture_cpp_reference_parameters() -> None:
    """Enforces that escaping ObjC++ blocks in src/*.mm never capture C++ reference parameters (dangling stack ref)."""
    bad_hud = (
        "void install(const std::weak_ptr<State> &weak_state) {\n"
        "    dispatch_source_set_event_handler(timer, ^{\n"
        "        if (auto s = weak_state.lock()) { s->tick(); }\n"
        "    });\n"
        "}\n"
    )
    bad_async = (
        "void run_async(const std::string &model_dir) {\n"
        "    dispatch_async(q, ^{ inspect(model_dir); });\n"
        "}\n"
    )
    good_copy = (
        "void run_async(const std::string &model_dir) {\n"
        "    const std::string dir_copy(model_dir);\n"
        "    dispatch_async(q, ^{ inspect(dir_copy); });\n"
        "}\n"
    )
    good_sync = (
        "void draw(const Content &payload) {\n"
        "    [appearance performAsCurrentDrawingAppearance:^{ render(payload); }];\n"
        "}\n"
    )
    assert _find_objc_block_ref_captures(bad_hud, "synthetic/hud.mm")
    assert _find_objc_block_ref_captures(bad_async, "synthetic/coreml.mm")
    assert not _find_objc_block_ref_captures(good_copy, "synthetic/coreml.mm")
    assert not _find_objc_block_ref_captures(good_sync, "synthetic/hud.mm")

    violations: list[str] = []
    for path in sorted(SRC_ROOT.rglob("*")):
        if path.is_file() and path.suffix in (".mm", ".hpp", ".h"):
            rel = path.relative_to(REPO_ROOT).as_posix()
            violations.extend(_find_objc_block_ref_captures(_CACHE.raw(path), rel))
    assert not violations, "Escaping ObjC++ block captures C++ reference parameter:\n" + "\n".join(violations)


def _find_non_iosurface_mlmultiarray_allocs(text: str, relpath: str) -> list[str]:
    stripped = _strip_cpp_comments_and_strings(text)
    violations: list[str] = []
    for match in re.finditer(r"\binitWithDataPointer\s*:", stripped):
        lineno = stripped.count("\n", 0, match.start()) + 1
        violations.append(
            f"{relpath}:{lineno}: initWithDataPointer: disables CoreML IOSurface ANE backing; "
            "use initWithShape:dataType:error: + StridedPlanarF16MutView (getMutableBytesWithHandler:)"
        )
    return violations


def test_asr_coreml_uses_iosurface_backed_strided_mlmultiarray() -> None:
    """Forbids initWithDataPointer: in src/asr/ so ANE MLMultiArrays stay IOSurface-backed and stride-locked."""
    bad_src = (
        "MLMultiArray *a = [[MLMultiArray alloc] initWithDataPointer:p shape:s "
        "dataType:d strides:st deallocator:nil error:&e];\n"
    )
    good_src = (
        "MLMultiArray *a = [[MLMultiArray alloc] initWithShape:s "
        "dataType:MLMultiArrayDataTypeFloat16 error:&e];\n"
    )
    assert _find_non_iosurface_mlmultiarray_allocs(bad_src, "src/asr/bad.mm")
    assert not _find_non_iosurface_mlmultiarray_allocs(good_src, "src/asr/good.mm")

    violations: list[str] = []
    for path in sorted((SRC_ROOT / "asr").rglob("*")):
        if path.is_file() and path.suffix in CPP_EXTENSIONS:
            rel = path.relative_to(REPO_ROOT).as_posix()
            violations.extend(_find_non_iosurface_mlmultiarray_allocs(_CACHE.raw(path), rel))
    assert not violations, "Non-IOSurface MLMultiArray allocation in src/asr/:\n" + "\n".join(violations)


_FORBIDDEN_SPEAKER_APIS = frozenset({
    "NSSpeechSynthesizer",
    "AVSpeechSynthesizer",
    "NSSound",
    "NSBeep",
    "AudioServicesPlaySystemSound",
    "AudioServicesPlayAlertSound",
})
_FORBIDDEN_CPP_SPEAKER_RE = re.compile(
    r"\b(?:"
    r"NSSpeechSynthesizer|AVSpeechSynthesizer|NSSound|NSBeep|"
    r"AudioServicesPlaySystemSound|AudioServicesPlayAlertSound"
    r")\b"
    r'|"(?:[^"\\]*/)?(?:afplay|ffplay)(?:\s|")'
    r'|"/usr/bin/say(?:\s|")'
)
_SHELL_UNQUOTED_COMMENT_RE = re.compile(r"""'(?:\\.|[^'])*'|"(?:\\.|[^"\\])*"|(#[^\n]*)""")
_SHELL_BANNED_PLAYER_RE = re.compile(r"(?:^|[\s;|&()])(?:/usr/bin/)?(?:afplay|ffplay)\b")
_SHELL_SAY_CMD_RE = re.compile(r"(?:^|[\s;|&()])(?:/usr/bin/)?say\b([^;&|\n]*)")
_PY_BANNED_PLAYER_STR_RE = re.compile(r"(?:^|[\s/])(?:afplay|ffplay)(?:$|[\s\"'])")
_PY_SHELL_SAY_STR_RE = re.compile(r"(?:^|[\s;|&()])(?:/usr/bin/)?say\b")


def _strip_unquoted_shell_comment(line: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        return "" if m.group(1) is not None else m.group(0)

    return _SHELL_UNQUOTED_COMMENT_RE.sub(_repl, line)


def _is_py_say_prog(node: ast.AST) -> bool:
    if isinstance(node, ast.Name) and node.id == "SAY_BIN":
        return True
    if isinstance(node, ast.Attribute) and node.attr == "SAY_BIN":
        return True
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        val = node.value.strip()
        return val in ("say", "/usr/bin/say")
    return False


def _is_py_banned_player_prog(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        val = node.value.strip()
        return val in ("afplay", "/usr/bin/afplay", "ffplay", "/opt/homebrew/bin/ffplay")
    return False


def _say_seq_is_silent(elts: list[ast.AST]) -> bool:
    str_args = [
        e.value if isinstance(e, ast.Constant) and isinstance(e.value, str) else None
        for e in elts[1:]
    ]
    for idx, val in enumerate(str_args):
        if val in ("-o", "--output-file") and idx + 1 < len(str_args):
            return True
        if isinstance(val, str) and (val.startswith("-o=") or val.startswith("--output-file=")):
            return True
        if val == "-v" and idx + 1 < len(str_args) and str_args[idx + 1] == "?":
            return True
    return False


def _find_audible_speaker_violations(source: str, relpath: str, *, kind: str) -> list[str]:
    """Forbid audible MacBook speaker playback (afplay, ffplay, speaker APIs, or say without -o / -v ?)."""
    violations: list[str] = []
    if kind == "cpp":
        no_comments = _strip_cpp_comments(source)
        lines = no_comments.splitlines()
        for m in _FORBIDDEN_CPP_SPEAKER_RE.finditer(no_comments):
            lineno = no_comments.count("\n", 0, m.start()) + 1
            if re.match(r"^\s*#\s*pragma\s+(?:clang|GCC)\s+poison\b", lines[lineno - 1]):
                continue
            violations.append(f"{relpath}:{lineno}: forbidden audible host speaker API/command {m.group(0)!r}")
        return violations

    if kind == "shell":
        for lineno, line in enumerate(source.splitlines(), start=1):
            active = _strip_unquoted_shell_comment(line)
            if _SHELL_BANNED_PLAYER_RE.search(active):
                violations.append(f"{relpath}:{lineno}: forbidden audible speaker player (afplay/ffplay)")
            for m in _SHELL_SAY_CMD_RE.finditer(active):
                tail = m.group(1)
                has_out = bool(re.search(r"(?:^|\s)(?:-o|--output-file)(?:\s|=)", tail))
                has_voice_query = bool(re.search(r"(?:^|\s)-v\s*(?:\?|'\?'|\"\?\")(?:\s|$)", tail))
                if not (has_out or has_voice_query):
                    violations.append(
                        f"{relpath}:{lineno}: forbidden audible say without -o <file> or -v ?"
                    )
        return violations

    tree = ast.parse(source, filename=relpath)
    iter_seq_ids = {
        id(n.iter)
        for n in ast.walk(tree)
        if isinstance(n, (ast.For, ast.AsyncFor, ast.comprehension))
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in _FORBIDDEN_SPEAKER_APIS:
            violations.append(f"{relpath}:{node.lineno}: forbidden audible speaker API '{node.id}'")
        elif isinstance(node, ast.Attribute) and node.attr in _FORBIDDEN_SPEAKER_APIS:
            violations.append(f"{relpath}:{node.lineno}: forbidden audible speaker API '{node.attr}'")
        elif isinstance(node, (ast.List, ast.Tuple)) and node.elts and id(node) not in iter_seq_ids:
            first = node.elts[0]
            if _is_py_banned_player_prog(first):
                violations.append(
                    f"{relpath}:{node.lineno}: forbidden audible speaker player in command sequence"
                )
            elif _is_py_say_prog(first) and not _say_seq_is_silent(node.elts):
                violations.append(
                    f"{relpath}:{node.lineno}: /usr/bin/say command list must include -o <path> or -v ? "
                    "in its initial literal so speaker playback is impossible"
                )
        elif isinstance(node, ast.Call):
            fn = node.func
            fn_name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if fn_name in {
                "run",
                "Popen",
                "call",
                "check_call",
                "check_output",
                "system",
                "popen",
                "create_subprocess_exec",
                "create_subprocess_shell",
                "which",
            }:
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        s = arg.value
                        if _PY_BANNED_PLAYER_STR_RE.search(s):
                            violations.append(
                                f"{relpath}:{node.lineno}: forbidden audible speaker player {s!r} in {fn_name}()"
                            )
                        elif (
                            fn_name in {"system", "popen", "create_subprocess_shell"}
                            and _PY_SHELL_SAY_STR_RE.search(s)
                        ):
                            violations.append(
                                f"{relpath}:{node.lineno}: forbidden shell say invocation {s!r} in {fn_name}()"
                            )
                        elif fn_name == "create_subprocess_exec" and s.strip() in ("say", "/usr/bin/say"):
                            if not _say_seq_is_silent(node.args):
                                violations.append(
                                    f"{relpath}:{node.lineno}: create_subprocess_exec(say) missing -o or -v ?"
                                )
    return violations


def test_zero_audible_macbook_speaker_output() -> None:
    """Enforces Rule 6.4: zero afplay/ffplay/speaker APIs and zero say calls without -o or -v ? across repo."""
    self_resolved = Path(__file__).resolve()
    violations: list[str] = []
    for root in (SRC_ROOT, TOOLS_ROOT, TESTS_ROOT):
        for path in _iter_cpp_files(root):
            rel = path.relative_to(REPO_ROOT).as_posix()
            violations.extend(_find_audible_speaker_violations(_CACHE.raw(path), rel, kind="cpp"))
    for root in (EXPORT_ROOT, PYTHON_ROOT / "ane_weights", TESTS_ROOT, BENCH_ROOT, SCRIPTS_ROOT):
        if not root.is_dir():
            continue
        for path in _iter_py_files(root):
            if path.resolve() == self_resolved:
                continue
            rel = path.relative_to(REPO_ROOT).as_posix()
            violations.extend(_find_audible_speaker_violations(_CACHE.raw(path), rel, kind="python"))
    for path in _iter_shell_scripts():
        rel = path.relative_to(REPO_ROOT).as_posix()
        violations.extend(_find_audible_speaker_violations(_CACHE.raw(path), rel, kind="shell"))
    assert not violations, "Rule 6.4 Silent Host Execution violated:\n" + "\n".join(violations)


def _find_bare_asserts_ast(source: str, relpath: str) -> list[str]:
    tree = ast.parse(source, filename=relpath)
    return [
        f"{relpath}:{node.lineno}: bare `assert` in production cohere code (stripped under python -O)"
        for node in ast.walk(tree)
        if isinstance(node, ast.Assert)
    ]


def test_no_bare_assert_in_cohere_python() -> None:
    """Enforces Rule 6: zero bare `assert` statements in production python/ane_weights/cohere/."""
    assert _find_bare_asserts_ast("def f(x):\n    assert x > 0\n", "synthetic/bad.py")
    assert not _find_bare_asserts_ast(
        "def f(x):\n    # assert ignored\n    if x <= 0:\n        raise ValueError('bad')\n",
        "synthetic/good.py",
    )
    cohere_dir = PYTHON_ROOT / "ane_weights" / "cohere"
    files = _iter_py_files(cohere_dir)
    assert files, "python/ane_weights/cohere/ Python file list is empty"
    violations: list[str] = []
    for path in files:
        rel = path.relative_to(REPO_ROOT).as_posix()
        violations.extend(_find_bare_asserts_ast(_CACHE.raw(path), rel))
    assert not violations, "Rule 6 bare assert in python/ane_weights/cohere/:\n" + "\n".join(violations)


# --- New Deep Architectural DAG Gates: Python 49-module AST DAG, CMake 13-target iOS closure & intra-asr sublayers ---

_FOUNDATION_PY_MODULES: frozenset[str] = frozenset(
    {
        "ane_weights",
        "ane_weights.policy",
        "ane_weights.types",
        "ane_weights.audio",
        "ane_weights.acoustics",
        "ane_weights.asr_text_norm",
        "ane_weights.asr_align",
        "ane_weights.asr_stats",
        "ane_weights.asr_metrics",
        "ane_weights.statistics",
        "ane_weights.safetensors_io",
        "ane_weights.mil_audit",
        "ane_weights.weight_guard_cli",
        "ane_weights.vocab_learn",
        "ane_weights.latency",
    }
)

_DESKTOP_ONLY_CMAKE_TARGETS: frozenset[str] = frozenset(
    {"dictate_config", "dictate_platform", "dictate_daemon", "ane-dictate", "e2e-ui-harness"}
)


def _check_python_module_cycles_and_foundation(adj: dict[str, set[str]]) -> list[str]:
    errors: list[str] = []
    # 1. Foundation modules must never import higher-level cohere.*, eval.*, interp.*, tts_corpus, corpus_audit, or cli.
    for src in sorted(_FOUNDATION_PY_MODULES & set(adj)):
        for dst in sorted(adj[src]):
            if dst not in _FOUNDATION_PY_MODULES:
                errors.append(f"foundation Python module {src} imports upward module {dst}")

    # 2. Tarjan SCC cycle check across full (top-level + lazy) import graph
    idx = 0
    indices: dict[str, int] = {}
    low: dict[str, int] = {}
    st: list[str] = []
    on_st: set[str] = set()

    def scc(v: str) -> None:
        nonlocal idx
        indices[v] = low[v] = idx
        idx += 1
        st.append(v)
        on_st.add(v)
        for w in sorted(adj.get(v, ())):
            if w not in adj:
                continue
            if w not in indices:
                scc(w)
                low[v] = min(low[v], low[w])
            elif w in on_st:
                low[v] = min(low[v], indices[w])
        if low[v] == indices[v]:
            comp: list[str] = []
            while True:
                w = st.pop()
                on_st.remove(w)
                comp.append(w)
                if w == v:
                    break
            if len(comp) > 1:
                errors.append(f"Python package import cycle: {' <-> '.join(sorted(comp))}")

    for node in sorted(adj):
        if node not in indices:
            scc(node)
    return errors


def test_python_ane_weights_full_module_dag_has_zero_cycles_or_inversions() -> None:
    """Enforces 0 top-level/lazy cycles and strict foundation isolation across all 49 ane_weights modules."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("arch_diagram", SCRIPTS_ROOT / "arch_diagram.py")
    assert spec is not None and spec.loader is not None
    arch_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(arch_mod)

    nodes, edges, cycles = arch_mod.collect_python_ane_weights_dag(REPO_ROOT)
    assert len(nodes) >= 48, f"expected >= 48 Python modules, found {len(nodes)}"
    assert not cycles, f"Python ane_weights import cycles found: {cycles}"

    adj: dict[str, set[str]] = {m: set() for m in nodes}
    for e in edges:
        adj[str(e["source"])].add(str(e["target"]))
    errs = _check_python_module_cycles_and_foundation(adj)
    assert not errs, "\n".join(errs)

    # Known-bad negative proof: re-introducing the historical tts_corpus -> eval.quality import fails as a cycle!
    bad_cycle_adj = {k: set(v) for k, v in adj.items()}
    bad_cycle_adj["ane_weights.tts_corpus"].add("ane_weights.eval.quality")
    bad_cycle_adj["ane_weights.eval.quality"].add("ane_weights.eval.closed_loop")
    assert any("import cycle" in e for e in _check_python_module_cycles_and_foundation(bad_cycle_adj))

    # Known-bad negative proof: foundation module importing cohere fails!
    bad_found_adj = {k: set(v) for k, v in adj.items()}
    bad_found_adj["ane_weights.types"].add("ane_weights.cohere.spec")
    assert any("foundation Python module" in e for e in _check_python_module_cycles_and_foundation(bad_found_adj))


def _check_cmake_link_dag_and_ffi_closure(
    nodes: dict[str, dict],
    edges: list[dict],
) -> list[str]:
    errors: list[str] = []
    adj: dict[str, set[str]] = {k: set() for k in nodes}
    for e in edges:
        s, t = str(e["source"]), str(e["target"])
        if s in nodes and t in nodes:
            adj[s].add(t)
            if int(nodes[t]["layer"]) >= int(nodes[s]["layer"]):
                errors.append(
                    f"CMake target link violation: {s} (L{nodes[s]['layer']}) links {t} (L{nodes[t]['layer']})"
                )

    if "dictate_ffi" not in adj:
        return ["CMakeLists.txt missing dictate_ffi target"]
    closure: set[str] = set()
    stack = ["dictate_ffi"]
    while stack:
        cur = stack.pop()
        if cur not in closure:
            closure.add(cur)
            stack.extend(adj.get(cur, ()) - closure)
    leaked = sorted(closure & _DESKTOP_ONLY_CMAKE_TARGETS)
    if leaked:
        errors.append(f"iOS portable dictate_ffi transitive link closure leaks desktop target(s): {leaked}")
    return errors


def test_cmake_target_link_dag_and_portable_ios_ffi_closure() -> None:
    """Enforces downward CMake target_link_libraries DAG and desktop-free dictate_ffi iOS closure."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("arch_diagram", SCRIPTS_ROOT / "arch_diagram.py")
    assert spec is not None and spec.loader is not None
    arch_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(arch_mod)

    cmake_txt = (REPO_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    nodes, edges = arch_mod.parse_cmake_target_dag(cmake_txt, REPO_ROOT)
    assert len(nodes) == 13, f"expected 13 CMake architecture targets, got {sorted(nodes)}"
    errs = _check_cmake_link_dag_and_ffi_closure(nodes, edges)
    assert not errs, "\n".join(errs)

    # Known-bad negative proof: linking dictate_config or dictate_platform into dictate_ffi fails!
    bad_edges = [*edges, {"source": "dictate_ffi", "target": "dictate_config", "kind": "normal"}]
    assert any("leaks desktop target" in e for e in _check_cmake_link_dag_and_ffi_closure(nodes, bad_edges))


def _find_intra_asr_sublayer_violations(source: str, rel_to_src: str) -> list[str]:
    code = _strip_cpp_comments_and_strings(source, preserve_include_quotes=True)
    violations: list[str] = []
    if rel_to_src.startswith("asr/cohere/cohere_align."):
        for _delim, inc in INCLUDE_DIRECTIVE_PATTERN.findall(code):
            if inc.startswith(ANE_BANNED_APPLE_FRAMEWORK_PREFIXES):
                violations.append(f"src/{rel_to_src}: cohere_align must stay Apple-framework-free (found '{inc}')")
    elif rel_to_src.endswith((".cpp", ".hpp", ".h")) and not rel_to_src.startswith(
        ("asr/cohere/cohere_coreml", "asr/cohere/e5rt_platform", "asr/coreml_")
    ):
        if "#import" in code:
            violations.append(f"src/{rel_to_src}: pure C++ ASR unit must not use Objective-C #import")
        for _delim, inc in INCLUDE_DIRECTIVE_PATTERN.findall(code):
            if inc.startswith(("CoreML/", "Foundation/", "AppKit/", "objc/")):
                violations.append(
                    f"src/{rel_to_src}: pure C++ ASR sublayer includes CoreML/ObjC framework '{inc}' "
                    "(confine to dictate_cohere_coreml .mm adapters)"
                )
    return violations


def test_intra_asr_cohere_sublayer_framework_isolation() -> None:
    """Enforces CODING_RULES.md section 3 intra-src/asr/cohere sub-layer framework boundaries."""
    assert _find_intra_asr_sublayer_violations('#include <Accelerate/Accelerate.h>\n', "asr/cohere/cohere_align.cpp")
    assert _find_intra_asr_sublayer_violations('#include <CoreML/CoreML.h>\n', "asr/cohere/cohere_frontend.cpp")
    ok_acc = _find_intra_asr_sublayer_violations(
        '#include <Accelerate/Accelerate.h>\n', "asr/cohere/cohere_frontend.cpp"
    )
    assert not ok_acc

    violations: list[str] = []
    for path in sorted((SRC_ROOT / "asr").rglob("*")):
        if path.is_file() and path.suffix in CPP_EXTENSIONS:
            rel = path.relative_to(SRC_ROOT).as_posix()
            violations.extend(_find_intra_asr_sublayer_violations(_CACHE.raw(path), rel))
    assert not violations, "\n".join(violations)


def _ast_called_function_names(fn: ast.FunctionDef) -> set[str]:
    names: set[str] = set()
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Name):
                names.add(sub.func.id)
            elif isinstance(sub.func, ast.Attribute):
                names.add(sub.func.attr)
    return names


def test_mandatory_in_repo_weight_guard_and_export_ast_gates() -> None:
    """Enforces 100% self-contained in-repo weight_guard_cli + unconditional export/pipeline promotion gates."""
    wg_path = PYTHON_ROOT / "ane_weights" / "weight_guard_cli.py"
    wg_src = _CACHE.raw(wg_path)
    assert ".local/bin" not in wg_src and ".config/opencode" not in wg_src, (
        "weight_guard_cli.py must be 100% self-contained in-repo without external ~/.local/bin or ~/.config shims"
    )
    wg_tree = ast.parse(wg_src, filename=str(wg_path))
    for node in ast.walk(wg_tree):
        if isinstance(node, ast.Import) and any(a.name in ("subprocess", "shutil") for a in node.names):
            raise AssertionError("weight_guard_cli.py must not shell out to external weight-guard binaries")
        if isinstance(node, ast.ImportFrom) and node.module in ("subprocess", "shutil"):
            raise AssertionError("weight_guard_cli.py must not shell out to external weight-guard binaries")

    wg_funcs = {n.name: n for n in wg_tree.body if isinstance(n, ast.FunctionDef)}
    for req_fn in (
        "weight_heal_step",
        "audit_weight_artifact",
        "heal_weight_artifact",
        "emit_weight_guard_receipt",
        "verify_weight_guard_receipt",
        "run_canonical_weight_guard_gate",
        "run_weight_guard_self_check",
    ):
        assert req_fn in wg_funcs, f"weight_guard_cli.py missing mandatory function {req_fn}()"

    for mod_rel, fn_name in (
        ("python/ane_weights/cohere/exporter.py", "export_cohere_bundle"),
        ("python/ane_weights/cohere/pipeline.py", "run_cohere_pipeline"),
        ("python/ane_weights/cohere/cpu_head_export.py", "export_cpu_head_and_vocab"),
    ):
        mod_path = REPO_ROOT / mod_rel
        mod_tree = ast.parse(_CACHE.raw(mod_path), filename=str(mod_path))
        mod_funcs = {n.name: n for n in mod_tree.body if isinstance(n, ast.FunctionDef)}
        assert fn_name in mod_funcs, f"{mod_rel} missing {fn_name}()"
        called = _ast_called_function_names(mod_funcs[fn_name])
        assert "run_canonical_weight_guard_gate" in called, (
            f"{mod_rel}:{fn_name}() bypassed mandatory run_canonical_weight_guard_gate()"
        )

    if str(PYTHON_ROOT) not in sys.path:
        sys.path.insert(0, str(PYTHON_ROOT))
    from ane_weights.weight_guard_cli import run_weight_guard_self_check

    assert run_weight_guard_self_check()["status"] == "ok"


def _discover_module_tests() -> list[object]:
    return [obj for name, obj in globals().items() if name.startswith("test_") and callable(obj)]


def main() -> int:
    checks = _discover_module_tests()
    assert len(checks) >= 24, f"expected >= 24 coding rule tests, discovered {len(checks)}"
    for fn in checks:
        try:
            fn()
        except AssertionError as exc:
            print(f"CODING_RULE FAILURE in {fn.__name__}: {exc}", file=sys.stderr)
            return 1
    print(
        "PASS CODING_RULES static verification "
        "(RT lock-free, 0 yields/spins/regexes, 0 mutable globals, scan complete, DAG clean, FSM pure, "
        "binary16 surfaces, strict shell, valid links, one version)"
    )
    return 0


def test_compile_firewall_header_fails_clang_on_objc_and_poisoned_frameworks() -> None:
    """Verify src/core/compile_firewall.h is force-included in CMake and fails Clang on violations."""
    fw = REPO_ROOT / "src" / "core" / "compile_firewall.h"
    assert fw.is_file(), "missing src/core/compile_firewall.h"
    cmake_txt = _CACHE.raw(REPO_ROOT / "CMakeLists.txt")
    assert "-include ${CMAKE_CURRENT_SOURCE_DIR}/src/core/compile_firewall.h" in cmake_txt
    assert "add_dependencies(dictate_core dictate_compile_rules_gate)" in cmake_txt
    clang = shutil.which("clang++") or "/usr/bin/clang++"
    with tempfile.TemporaryDirectory(prefix="ane_fw_test_") as td:
        ok_cpp = Path(td) / "ok.cpp"
        ok_cpp.write_text("int ok_fn(int x) { return x + 1; }\n", encoding="utf-8")
        res_ok = subprocess.run(
            [
                clang, "-std=c++17", "-Werror", "-DDICTATE_PURE_CXX_TU=1",
                "-include", str(fw), "-fsyntax-only", str(ok_cpp),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_ok.returncode == 0, res_ok.stderr

        bad_mm = Path(td) / "bad.mm"
        bad_mm.write_text("int bad_objc() { return 0; }\n", encoding="utf-8")
        res_objc = subprocess.run(
            [clang, "-std=c++17", "-DDICTATE_PURE_CXX_TU=1", "-include", str(fw), "-fsyntax-only", str(bad_mm)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_objc.returncode != 0 and "Pure C++ portable target" in res_objc.stderr

        bad_poison = Path(td) / "bad_poison.cpp"
        bad_poison.write_text("void bad_call() { int MLModel = 0; (void)MLModel; }\n", encoding="utf-8")
        res_poison = subprocess.run(
            [clang, "-std=c++17", "-DDICTATE_PURE_CXX_TU=1", "-include", str(fw), "-fsyntax-only", str(bad_poison)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_poison.returncode != 0 and "poisoned" in res_poison.stderr


if __name__ == "__main__":
    raise SystemExit(main())
