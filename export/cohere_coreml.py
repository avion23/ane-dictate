#!/usr/bin/env -S uv run --python 3.12 --script
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["coremltools>=9.0,<10.0", "mlx>=0.30", "numpy>=2.0", "safetensors>=0.4", "scipy>=1.13"]
# ///
"""Thin script entrypoint delegating to `ane_weights.cohere.exporter.main`."""

from __future__ import annotations

from ane_weights.cohere.exporter import main

if __name__ == "__main__":
    main()
