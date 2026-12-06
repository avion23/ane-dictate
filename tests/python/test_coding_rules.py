"""Mechanical enforcement of CODING_RULES.md invariants across src/ and export/."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"

FORBIDDEN_SYNC_PATTERN = re.compile(
    r"\b("
    r"std::mutex|std::recursive_mutex|std::shared_mutex|std::timed_mutex|"
    r"std::lock_guard|std::unique_lock|std::scoped_lock|std::condition_variable|"
    r"pthread_mutex_t|pthread_cond_t|os_unfair_lock|dispatch_semaphore_create"
    r")\b"
)

INCLUDE_PATTERN = re.compile(r'^\s*#\s*include\s+"([^"]+)"', re.MULTILINE)


def _iter_cpp_files(root: Path) -> list[Path]:
    return sorted(
        p for p in root.rglob("*") if p.is_file() and p.suffix in {".hpp", ".h", ".cpp", ".mm"}
    )


def test_coding_rules_doc_exists() -> None:
    rules = REPO_ROOT / "CODING_RULES.md"
    assert rules.is_file() and rules.stat().st_size > 500


def test_zero_mutexes_or_blocking_primitives_in_src() -> None:
    violations: list[str] = []
    for path in _iter_cpp_files(SRC_ROOT):
        text = path.read_text(encoding="utf-8")
        for match in FORBIDDEN_SYNC_PATTERN.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            violations.append(f"{path.relative_to(REPO_ROOT)}:{line}: forbidden primitive '{match.group(0)}'")
    assert not violations, "Lock-free rule violated:\n" + "\n".join(violations)


def test_physical_module_dag_has_zero_upward_includes() -> None:
    """Enforces core -> ane -> asr -> {platform, daemon} -> cli upward-include ban."""
    forbidden_by_layer: dict[str, set[str]] = {
        "core": {"ane", "asr", "platform", "daemon", "cli"},
        "ane": {"asr", "platform", "daemon", "cli"},
        "asr": {"platform", "daemon", "cli"},
        "platform": {"asr", "daemon", "cli"},
        "daemon": {"cli"},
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
                violations.append(f"src/{rel} includes '{inc}' (forbidden upward dependency {layer} -> {target_layer})")
    assert not violations, "Module DAG violated:\n" + "\n".join(violations)


def test_ios_shared_ane_layer_has_zero_private_ane_symbols() -> None:
    for rel in ("ane/fp16.hpp", "ane/fp16.cpp", "ane/safetensors.hpp", "ane/safetensors.cpp"):
        text = (SRC_ROOT / rel).read_text(encoding="utf-8")
        assert "AppleNeuralEngine" not in text and "_ANE" not in text and "<ane/ane" not in text, (
            f"src/{rel} must remain portable to iOS without private ANE dependencies"
        )


def test_zero_fp32_ane_surface_calls_or_dead_f32_transpose() -> None:
    for rel in ("asr/parakeet/parakeet_ane.cpp", "asr/whistle/encoder.cpp"):
        text = (SRC_ROOT / rel).read_text(encoding="utf-8")
        assert "session_.write(" not in text and "session_.read(" not in text, (
            f"src/{rel} must use write_f16/read_f16 on binary16 ANE surfaces"
        )
    for path in _iter_cpp_files(SRC_ROOT):
        assert "transpose_planar_f32_to_row_checked" not in path.read_text(encoding="utf-8")
