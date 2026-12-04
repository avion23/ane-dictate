"""Pytest hooks ensuring MLX Metal buffer caches stay bounded and reclaimed between modules."""

from __future__ import annotations

import gc
import sys
from collections.abc import Iterator

import pytest


@pytest.fixture(autouse=True, scope="module")
def _reclaim_mlx_metal_cache() -> Iterator[None]:
    yield
    mx = sys.modules.get("mlx.core")
    if mx is not None:
        setter = getattr(mx, "set_cache_limit", None)
        if setter is not None:
            setter(512 * 1024 * 1024)
        clearer = getattr(mx, "clear_cache", None)
        if clearer is not None:
            clearer()
    gc.collect()
