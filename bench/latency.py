#!/usr/bin/env python3
"""Thin standalone entrypoint & compatibility facade delegating to `ane_weights.latency`.

Adds the sibling `python/` directory to `sys.path` when running directly from the source or
Homebrew share tree so `python3 bench/latency.py` works with the Python standard library only.
"""

from __future__ import annotations

import sys
from pathlib import Path

_PYTHON_DIR = str(Path(__file__).resolve().parents[1] / "python")
if _PYTHON_DIR not in sys.path:
    sys.path.insert(0, _PYTHON_DIR)

from ane_weights import latency as _latency  # noqa: E402
from ane_weights.latency import main  # noqa: E402


def __getattr__(name: str) -> object:
    return getattr(_latency, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_latency)))


if __name__ == "__main__":
    main()
