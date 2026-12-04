#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx>=0.30", "numpy>=2.0", "safetensors>=0.4", "scipy>=1.13"]
# ///
"""Executable CLI wrapper dispatching to ane_weights.cli:main."""

from __future__ import annotations

import sys
from pathlib import Path


def _main() -> int:
    script = Path(__file__).resolve()
    for idx in (1, 2):
        if len(script.parents) > idx:
            pkg_dir = script.parents[idx] / "python"
            if pkg_dir.is_dir() and str(pkg_dir) not in sys.path:
                sys.path.insert(0, str(pkg_dir))
    from ane_weights.cli import main

    return main()


if __name__ == "__main__":
    raise SystemExit(_main())
