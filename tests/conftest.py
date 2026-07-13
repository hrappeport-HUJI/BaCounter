"""Shared test fixtures."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def small_rgb_png(tmp_path: Path) -> Path:
    """A tiny RGB PNG with an embedded dpi, written to a temp file."""
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 256, size=(40, 60, 3), dtype=np.uint8)
    path = tmp_path / "sample.png"
    Image.fromarray(arr).save(path, dpi=(300, 300))
    return path


@pytest.fixture
def gray_tiff(tmp_path: Path) -> Path:
    """A tiny 16-bit grayscale TIFF (exercises dtype/channel normalisation)."""
    import tifffile

    arr = (np.linspace(0, 65535, 30 * 50).reshape(30, 50)).astype(np.uint16)
    path = tmp_path / "gray.tif"
    tifffile.imwrite(path, arr)
    return path
