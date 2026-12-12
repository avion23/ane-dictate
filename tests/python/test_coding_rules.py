#!/usr/bin/env python3
"""Mechanical enforcement of CODING_RULES.md invariants across src/, tools/, tests/, and scripts/."""

from __future__ import annotations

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

FORBIDDEN_SYNC_PATTERN = re.compile(
    r"\b("
    r"std::mutex|std::recursive_mutex|std::shared_mutex|std::timed_mutex|"
    r"std::lock_guard|std::unique_lock|std::scoped_lock|std::condition_variable|"
    r"pthread_mutex_t|pthread_mutex_lock|pthread_cond_t|"
    r"os_unfair_lock|OSAllocatedUnfairLock|"
    r"NSLock|NSRecursiveLock|NSCondition|"
    r"DispatchSemaphore|dispatch_semaphore_t|dispatch_semaphore_create|dispatch_semaphore_wait"
    r")\b|@synchronized\b"
)

INCLUDE_PATTERN = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.MULTILINE)
OR_TRUE_PATTERN = re.compile(r"\|\|\s*true\b")


def _strip_cpp_comments(source: str) -> str:
    no_block = re.sub(r"/\*.*?\*/", "", source, flags=re.DOTALL)
    lines: list[str] = []
    for line in no_block.splitlines():
        idx = line.find("//")
        lines.append(line[:idx] if idx >= 0 else line)
    return "\n".join(lines)


def _iter_cpp_files(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix in {".hpp", ".h", ".cpp", ".mm"}
    )


def test_coding_rules_doc_exists() -> None:
    rules = REPO_ROOT / "CODING_RULES.md"
    assert rules.is_file() and rules.stat().st_size > 500


def test_zero_mutexes_or_blocking_primitives_in_src_tools_and_tests() -> None:
    violations: list[str] = []
    for root in (SRC_ROOT, TOOLS_ROOT, TESTS_ROOT):
        for path in _iter_cpp_files(root):
            code = _strip_cpp_comments(path.read_text(encoding="utf-8"))
            for match in FORBIDDEN_SYNC_PATTERN.finditer(code):
                line = code.count("\n", 0, match.start()) + 1
                violations.append(
                    f"{path.relative_to(REPO_ROOT)}:{line}: forbidden lock/blocking primitive '{match.group(0)}'"
                )
    assert not violations, "Lock-free rule violated:\n" + "\n".join(violations)


def test_physical_module_dag_has_zero_upward_includes() -> None:
    """Enforces core -> ane -> asr -> {platform, daemon} -> cli upward-include ban."""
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
        if not banned:
            continue
        text = path.read_text(encoding="utf-8")
        for inc in INCLUDE_PATTERN.findall(text):
            target_layer = inc.split("/", 1)[0]
            if target_layer in banned:
                violations.append(
                    f"src/{rel} includes '{inc}' (forbidden upward dependency {layer} -> {target_layer})"
                )
    assert not violations, "Module DAG violated:\n" + "\n".join(violations)


def test_ios_shared_ane_layer_has_zero_private_ane_symbols() -> None:
    for rel in ("ane/fp16.hpp", "ane/fp16.cpp", "ane/safetensors.hpp", "ane/safetensors.cpp"):
        text = (SRC_ROOT / rel).read_text(encoding="utf-8")
        assert "AppleNeuralEngine" not in text and "_ANE" not in text and "<ane/ane" not in text, (
            f"src/{rel} must remain portable to iOS without private ANE dependencies"
        )


def test_zero_fp32_ane_surface_calls_or_dead_f32_transpose() -> None:
    for path in _iter_cpp_files(SRC_ROOT):
        text = path.read_text(encoding="utf-8")
        rel = path.relative_to(REPO_ROOT)
        assert "AppleNeuralEngine" not in text and "_ANE" not in text and "<ane/ane" not in text, (
            f"{rel} must not reference private ANE APIs"
        )
        assert "<mlx/" not in text, f"{rel} must not depend on MLX C++ headers"
        assert "session_.write(" not in text and "session_.read(" not in text, (
            f"{rel} must use binary16 ANE surfaces"
        )
        assert "transpose_planar_f32_to_row_checked" not in text, (
            f"{rel} must not reintroduce dead FP32 planar transpose"
        )


def test_zero_silent_or_true_in_shell_scripts() -> None:
    violations: list[str] = []
    if SCRIPTS_ROOT.is_dir():
        for path in sorted(SCRIPTS_ROOT.rglob("*.sh")):
            for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                stripped = raw.split("#", 1)[0]
                if OR_TRUE_PATTERN.search(stripped):
                    violations.append(f"{path.relative_to(REPO_ROOT)}:{lineno}: forbidden silent '|| true'")
    assert not violations, "Silent fallback '|| true' found in scripts:\n" + "\n".join(violations)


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


def test_markdown_relative_links_and_assets_exist() -> None:
    md_link_re = re.compile(r"\[[^\]]+\]\(([^)]+)\)|(?:src(?:set)?|href)=\"([^\"]+)\"")
    violations: list[str] = []
    slug_cache: dict[Path, set[str]] = {}

    def slugs_for(path: Path) -> set[str]:
        if path not in slug_cache:
            slug_cache[path] = _github_heading_slugs(path.read_text(encoding="utf-8"))
        return slug_cache[path]

    for md_path in sorted(REPO_ROOT.rglob("*.md")):
        rel_parts = md_path.relative_to(REPO_ROOT).parts
        if any(part.startswith((".", "build", "_deps")) for part in rel_parts):
            continue
        in_fence = False
        for lineno, line in enumerate(md_path.read_text(encoding="utf-8").splitlines(), start=1):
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
        (REPO_ROOT / "CMakeLists.txt").read_text(encoding="utf-8"),
        flags=re.MULTILINE,
    )
    assert cmake, "CMakeLists.txt: no project(ane_dictate VERSION X.Y.Z ...) declaration"
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    init = re.search(
        r'^__version__\s*=\s*"(\d+\.\d+\.\d+)"\s*$',
        (REPO_ROOT / "python" / "ane_weights" / "__init__.py").read_text(encoding="utf-8"),
        flags=re.MULTILINE,
    )
    assert init, 'python/ane_weights/__init__.py: no __version__ = "X.Y.Z" declaration'
    return {
        "CMakeLists.txt": cmake.group(1),
        "pyproject.toml": pyproject,
        "python/ane_weights/__init__.py": init.group(1),
    }


def test_c99_ffi_header_and_realtime_nonblocking_annotations() -> None:
    ffi_h = (SRC_ROOT / "ffi" / "dictate_ffi.h").read_text(encoding="utf-8")
    for banned_cpp in ("namespace ", "std::", "class ", "template<", "template <", "<vector>", "<string>"):
        assert banned_cpp not in ffi_h, f"src/ffi/dictate_ffi.h must remain pure C99/C11; found '{banned_cpp}'"
    assert "DICTATE_NONBLOCKING" in ffi_h, "src/ffi/dictate_ffi.h must annotate RT functions with DICTATE_NONBLOCKING"
    for rel in ("core/audio_io.hpp", "core/spsc_queue.hpp", "platform/hud.hpp", "platform/recorder.hpp"):
        text = (SRC_ROOT / rel).read_text(encoding="utf-8")
        assert "DICTATE_NONBLOCKING" in text, f"src/{rel} missing DICTATE_NONBLOCKING compile-time RT verification"


def test_python_ruff_lint_clean() -> None:
    sibling_ruff = Path(sys.executable).resolve().parent / "ruff"
    ruff_bin = str(sibling_ruff) if sibling_ruff.is_file() else (shutil.which("ruff") or "/opt/homebrew/bin/ruff")
    assert Path(ruff_bin).is_file(), "ruff binary is required to enforce Python static lint gate"
    proc = subprocess.run(
        [ruff_bin, "check", "python", "export", "tests/python", "scripts", "bench"],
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


def test_cohere_package_is_leaf_only_inverted_tree() -> None:
    """Enforces Step 4.2/4.5 on python/ane_weights/cohere/: leaf-only files, pure re-export __init__.py, no utils."""
    import ast

    cohere_dir = REPO_ROOT / "python" / "ane_weights" / "cohere"
    assert cohere_dir.is_dir(), "python/ane_weights/cohere/ module folder missing"
    banned_names = {"utils.py", "helpers.py", "common.py", "misc.py"}
    py_files = [p.name for p in cohere_dir.glob("*.py")]
    assert not (set(py_files) & banned_names), f"Forbidden grab-bag file in cohere/: {set(py_files) & banned_names}"
    init_tree = ast.parse((cohere_dir / "__init__.py").read_text(encoding="utf-8"))
    for node in init_tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        assert isinstance(node, (ast.ImportFrom, ast.Assign)), (
            f"python/ane_weights/cohere/__init__.py must only declare and re-export, found {type(node).__name__}"
        )


def test_cohere_package_has_zero_legacy_pipeline_imports() -> None:
    """Enforces that Tier-1 Cohere modules never import from legacy `ane_weights.pipeline`."""
    import ast

    cohere_dir = REPO_ROOT / "python" / "ane_weights" / "cohere"
    violations: list[str] = []
    for py_path in sorted(cohere_dir.glob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "ane_weights.pipeline" or alias.name.startswith("ane_weights.pipeline."):
                        violations.append(f"{py_path.relative_to(REPO_ROOT)}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if mod == "ane_weights.pipeline" or mod.startswith("ane_weights.pipeline."):
                    violations.append(f"{py_path.relative_to(REPO_ROOT)}:{node.lineno}: from {mod} import ...")
                elif mod == "ane_weights" and any(a.name == "pipeline" for a in node.names):
                    violations.append(
                        f"{py_path.relative_to(REPO_ROOT)}:{node.lineno}: from ane_weights import pipeline"
                    )
    assert not violations, "Cohere package must not depend on legacy ane_weights.pipeline:\n" + "\n".join(violations)


def test_cmake_does_not_install_legacy_parakeet_exporter() -> None:
    """Tier-1 install surface must not ship legacy `export/parakeet_coreml.py`."""
    cmake_text = (REPO_ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "parakeet_coreml.py" not in cmake_text, (
        "CMakeLists.txt must not reference or install legacy export/parakeet_coreml.py"
    )


def main() -> int:
    checks = [
        test_coding_rules_doc_exists,
        test_cohere_package_is_leaf_only_inverted_tree,
        test_cohere_package_has_zero_legacy_pipeline_imports,
        test_cmake_does_not_install_legacy_parakeet_exporter,
        test_zero_mutexes_or_blocking_primitives_in_src_tools_and_tests,
        test_physical_module_dag_has_zero_upward_includes,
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
        "(0 locks/mutexes/semaphores, DAG clean, binary16 surfaces, 0 '|| true', valid links, one version)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
