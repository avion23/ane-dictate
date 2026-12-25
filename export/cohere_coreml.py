#!/usr/bin/env python3.13
"""Thin script entrypoint delegating to `ane_weights.cohere.exporter.main`."""

from __future__ import annotations

import sys
from pathlib import Path

try:
    from ane_weights.cohere.exporter import main
except ImportError:
    _PYTHON_DIR = str(Path(__file__).resolve().parent.parent / "python")
    if _PYTHON_DIR not in sys.path:
        sys.path.insert(0, _PYTHON_DIR)
    from ane_weights.cohere.exporter import main

if __name__ == "__main__":
    main()
