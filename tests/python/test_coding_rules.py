#!/usr/bin/env python3
"""Mechanical enforcement of CODING_RULES.md invariants across src/, tools/, tests/, and scripts/."""

from __future__ import annotations

import ast
import os
import posixpath
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
TOOLS_ROOT = REPO_ROOT / "tools"
TESTS_ROOT = REPO_ROOT / "tests"
SCRIPTS_ROOT = REPO_ROOT / "scripts"

CPP_EXTENSIONS = frozenset({".hpp", ".h", ".cpp", ".mm", ".c", ".m"})

FORBIDDEN_SYNC_PATTERN = re.compile(
    r"\b(?:"
    r"std::(?:(?:recursive_|shared_)?(?:timed_)?mutex|"
    r"lock_guard|unique_lock|scoped_lock|shared_lock|"
    r"condition_variable(?:_any)?|"
    r"(?:counting|binary)_semaphore|latch|barrier)|"
    r"pthread_(?:mutex|rwlock|cond|spin)\w*|"
    r"os_unfair_(?:recursive_)?lock\w*|OSAllocatedUnfairLock|OSSpinLock\w*|"
    r"NSLock|NSRecursiveLock|NSCondition(?:Lock)?|"
    r"DispatchSemaphore|dispatch_semaphore_\w+|"
    r"sem_(?:wait|open|init)"
    r")\b|@synchronized\b"
)

INCLUDE_DIRECTIVE_PATTERN = re.compile(r'^\s*#\s*(?:include|import)\s*([<"])([^">]+)[">]', re.MULTILINE)
CORE_BANNED_SYSTEM_PREFIXES = (
    "CoreML/",
    "Metal/",
    "AudioToolbox/",
    "CoreAudio/",
    "AVFoundation/",
    "Foundation/",
    "AppKit/",
    "Accelerate/",
    "dispatch/",
    "objc/",
)
FSM_DEFAULT_PATTERN = re.compile(r"\bdefault\s*:")
FSM_WALL_CLOCK_PATTERN = re.compile(r"\bsystem_clock\b|\bgettimeofday\b|\btime\s*\(")
FFI_BANNED_CPP_HEADER_PATTERN = re.compile(
    r"^\s*#\s*include\s*<(?:"
    r"c(?:stdint|stddef|stdbool|stdio|stdlib|string|math|errno|limits|float|inttypes|ctype|time|assert)|"
    r"atomic|memory|optional|vector|string|string_view|array|functional|thread|chrono|utility|"
    r"algorithm|type_traits|stdexcept|iostream|fstream|sstream|span|variant|tuple|map|unordered_map|"
    r"set|unordered_set|system_error|limits|new|numeric|iterator"
    r")>",
    re.MULTILINE,
)
SILENT_FALLBACK_SHELL_PATTERN = re.compile(r"\|\|\s*(?:true\b|:)|;\s*true\b")
STRICT_SHELL_HEADER_PATTERN = re.compile(r"^\s*set\s+-euo\s+pipefail\b", re.MULTILINE)

# Single-pass C/C++/ObjC comment stripper: matches raw string literals, double/single-quoted literals,
# and // or /* ... */ comments in one regex pass so comment tokens inside strings are preserved and
# stripped comments keep exact newline counts for line-accurate diagnostics.
_CPP_TOKEN_RE = re.compile(
    r'(?P<str>(?:u8|u|U|L)?R"([^\s()\\]{0,16})\([\s\S]*?\)\2"'
    r'|"(?:\\[\s\S]|[^"\\])*"'
    r"|'(?:\\[\s\S]|[^'\\])*')"
    r"|(?P<comment>//[^\n]*|/\*[\s\S]*?\*/)"
)


def _strip_cpp_comments(source: str) -> str:
    def _repl(match: re.Match[str]) -> str:
        comment = match.group("comment")
        if comment is not None:
            return "\n" * comment.count("\n")
        return match.group(0)

    return _CPP_TOKEN_RE.sub(_repl, source)


class SourceCache:
    """Reads and strips each source file at most once per test run."""

    def __init__(self) -> None:
        self._raw: dict[Path, str] = {}
        self._stripped: dict[Path, str] = {}
        self._cpp_files: dict[Path, list[Path]] = {}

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

    def cpp_files(self, root: Path) -> list[Path]:
        files = self._cpp_files.get(root)
        if files is None:
            if not root.is_dir():
                files = []
            else:
                files = sorted(
                    p for p in root.rglob("*") if p.is_file() and p.suffix in CPP_EXTENSIONS
                )
            self._cpp_files[root] = files
        return files


_CACHE = SourceCache()


def _iter_cpp_files(root: Path) -> list[Path]:
    return _CACHE.cpp_files(root)


def test_coding_rules_doc_exists() -> None:
    rules = REPO_ROOT / "CODING_RULES.md"
    assert rules.is_file() and rules.stat().st_size > 500


def test_coding_rules_detectors() -> None:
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

    for banned in (
        "std::mutex",
        "std::shared_lock",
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
        assert FORBIDDEN_SYNC_PATTERN.search(banned), f"FORBIDDEN_SYNC_PATTERN missed '{banned}'"
    for allowed in ("os_sync_wait_on_address", "pthread_main_np", "pthread_set_qos_class_self_np"):
        assert not FORBIDDEN_SYNC_PATTERN.search(allowed), f"FORBIDDEN_SYNC_PATTERN false-positive on '{allowed}'"

    pkg = ("ane_weights", "cohere")
    rel_tree = ast.parse("from .. import pipeline\nfrom ..pipeline import Stage\nfrom ..pipeline.sub import x\n")
    resolved = [_resolve_import_from(pkg, n) for n in rel_tree.body if isinstance(n, ast.ImportFrom)]
    assert resolved == ["ane_weights", "ane_weights.pipeline", "ane_weights.pipeline.sub"], resolved


def test_zero_mutexes_or_blocking_primitives_in_src_tools_and_tests() -> None:
    violations: list[str] = []
    for root in (SRC_ROOT, TOOLS_ROOT, TESTS_ROOT):
        for path in _iter_cpp_files(root):
            code = _CACHE.stripped(path)
            for match in FORBIDDEN_SYNC_PATTERN.finditer(code):
                line = code.count("\n", 0, match.start()) + 1
                violations.append(
                    f"{path.relative_to(REPO_ROOT)}:{line}: forbidden lock/blocking primitive '{match.group(0)}'"
                )
    assert not violations, "Lock-free rule violated:\n" + "\n".join(violations)


def test_physical_module_dag_has_zero_upward_includes() -> None:
    """Enforces core -> ane -> asr -> {platform, daemon} -> cli DAG and pure-C++ src/core/ boundary."""
    forbidden_by_layer: dict[str, set[str]] = {
        "core": {"ane", "asr", "ffi", "platform", "daemon", "cli"},
        "ane": {"asr", "ffi", "platform", "daemon", "cli"},
        "asr": {"ffi", "platform", "daemon", "cli"},
        "ffi": {"platform", "daemon", "cli"},
        "platform": {"asr", "ffi", "daemon", "cli"},
        "daemon": {"ffi", "cli"},
    }
    violations: list[str] = []
    for path in _iter_cpp_files(SRC_ROOT):
        rel = path.relative_to(SRC_ROOT)
        layer = rel.parts[0]
        banned = forbidden_by_layer.get(layer, set())
        code = _CACHE.stripped(path)
        parent_posix = rel.parent.as_posix()
        for delim, inc in INCLUDE_DIRECTIVE_PATTERN.findall(code):
            if layer == "core" and inc.startswith(CORE_BANNED_SYSTEM_PREFIXES):
                violations.append(
                    f"src/{rel} includes forbidden Apple/ObjC/ANE/GPU header '{delim}{inc}'"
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
                    f"src/{rel} includes '{inc}' -> '{normalized}' "
                    f"(forbidden upward dependency {layer} -> {target_layer})"
                )
    assert not violations, "Module DAG violated:\n" + "\n".join(violations)


def test_fsm_purity_zero_default_and_ambient_clocks() -> None:
    """Enforces exhaustive enum switches (zero default:) and zero ambient wall clocks in core/daemon FSMs."""
    violations: list[str] = []
    for rel in ("core/stream.cpp", "daemon/session_fsm.hpp"):
        path = SRC_ROOT / rel
        code = _CACHE.stripped(path)
        for match in FSM_DEFAULT_PATTERN.finditer(code):
            line = code.count("\n", 0, match.start()) + 1
            violations.append(f"src/{rel}:{line}: forbidden catch-all 'default:' in exhaustive FSM")
        for match in FSM_WALL_CLOCK_PATTERN.finditer(code):
            line = code.count("\n", 0, match.start()) + 1
            violations.append(f"src/{rel}:{line}: forbidden ambient wall clock '{match.group(0)}' in FSM")
    assert not violations, "FSM purity violated:\n" + "\n".join(violations)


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
    violations: list[str] = []
    if SCRIPTS_ROOT.is_dir():
        for path in sorted(SCRIPTS_ROOT.rglob("*.sh")):
            rel = path.relative_to(REPO_ROOT)
            text = _CACHE.raw(path)
            if not STRICT_SHELL_HEADER_PATTERN.search(text):
                violations.append(f"{rel}: missing required 'set -euo pipefail'")
            for lineno, raw in enumerate(text.splitlines(), start=1):
                stripped = raw.split("#", 1)[0]
                match = SILENT_FALLBACK_SHELL_PATTERN.search(stripped)
                if match:
                    violations.append(f"{rel}:{lineno}: forbidden silent fallback '{match.group(0).strip()}'")
    assert not violations, "Shell script strictness violated:\n" + "\n".join(violations)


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
    assert not violations, "Broken relative Markdown/asset/anchor links:\n" + "\n".join(violations)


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
    return {
        "CMakeLists.txt": cmake.group(1),
        "pyproject.toml": pyproject,
        "python/ane_weights/__init__.py": init.group(1),
    }


def test_c99_ffi_header_and_realtime_nonblocking_annotations() -> None:
    ffi_h = _CACHE.stripped(SRC_ROOT / "ffi" / "dictate_ffi.h")
    for banned_cpp in ("namespace ", "std::", "class ", "template<", "template <", "<vector>", "<string>"):
        assert banned_cpp not in ffi_h, f"src/ffi/dictate_ffi.h must remain pure C99/C11; found '{banned_cpp}'"
    cpp_hdr = FFI_BANNED_CPP_HEADER_PATTERN.search(ffi_h)
    assert cpp_hdr is None, f"src/ffi/dictate_ffi.h must not include C++ stdlib header '{cpp_hdr.group(0).strip()}'"
    assert "DICTATE_NONBLOCKING" in ffi_h, "src/ffi/dictate_ffi.h must annotate RT functions with DICTATE_NONBLOCKING"
    for rel in ("core/audio_io.hpp", "core/spsc_queue.hpp", "platform/hud.hpp", "platform/recorder.hpp"):
        code = _CACHE.stripped(SRC_ROOT / rel)
        assert "DICTATE_NONBLOCKING" in code, f"src/{rel} missing DICTATE_NONBLOCKING compile-time RT verification"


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
        assert isinstance(node, (ast.ImportFrom, ast.Assign)), (
            f"{rel}/__init__.py must only declare and re-export, found {type(node).__name__}"
        )


def test_cohere_package_is_leaf_only_inverted_tree() -> None:
    """Enforces Step 4.2/4.5 on python/ane_weights/{cohere,eval}/: leaf-only files, pure re-export __init__.py."""
    _assert_leaf_only_inverted_package(REPO_ROOT / "python" / "ane_weights" / "cohere")
    _assert_leaf_only_inverted_package(REPO_ROOT / "python" / "ane_weights" / "eval")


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


def test_cmake_does_not_install_legacy_parakeet_exporter() -> None:
    """Tier-1 install surface must not ship legacy `export/parakeet_coreml.py`."""
    cmake_text = _CACHE.raw(REPO_ROOT / "CMakeLists.txt")
    assert "parakeet_coreml.py" not in cmake_text, (
        "CMakeLists.txt must not reference or install legacy export/parakeet_coreml.py"
    )


def main() -> int:
    checks = [
        test_coding_rules_doc_exists,
        test_coding_rules_detectors,
        test_cohere_package_is_leaf_only_inverted_tree,
        test_cohere_package_has_zero_legacy_pipeline_imports,
        test_cmake_does_not_install_legacy_parakeet_exporter,
        test_zero_mutexes_or_blocking_primitives_in_src_tools_and_tests,
        test_physical_module_dag_has_zero_upward_includes,
        test_fsm_purity_zero_default_and_ambient_clocks,
        test_ios_shared_ane_layer_has_zero_private_ane_symbols,
        test_zero_fp32_ane_surface_calls_or_dead_f32_transpose,
        test_zero_silent_or_true_in_shell_scripts,
        test_markdown_relative_links_and_assets_exist,
        test_c99_ffi_header_and_realtime_nonblocking_annotations,
        test_python_ruff_lint_clean,
        test_release_manifests_declare_one_version,
    ]
    for fn in checks:
        try:
            fn()
        except AssertionError as exc:
            print(f"CODING_RULE FAILURE in {fn.__name__}: {exc}", file=sys.stderr)
            return 1
    print(
        "PASS CODING_RULES static verification "
        "(0 locks/mutexes/semaphores, DAG clean, FSM pure, binary16 surfaces, strict shell, valid links, one version)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
