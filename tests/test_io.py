"""Multi-format, resolution-independent image loading."""

from __future__ import annotations

import numpy as np
import pytest

from bacounter.io import file_sha256, load_image, to_rgb_uint8


def test_load_png_normalises_to_rgb_uint8(small_rgb_png):
    img = load_image(small_rgb_png)
    assert img.array.dtype == np.uint8
    assert img.array.ndim == 3 and img.array.shape[2] == 3
    assert (img.height, img.width) == (40, 60)
    assert len(img.sha256) == 64
    # PNG stores dpi as pixels-per-metre, so 300 round-trips approximately.
    assert img.dpi == pytest.approx(300, abs=0.01)


def test_load_tiff_grayscale_16bit(gray_tiff):
    img = load_image(gray_tiff)
    # 16-bit single-channel -> scaled 3-channel uint8
    assert img.array.dtype == np.uint8
    assert img.array.shape == (30, 50, 3)
    assert img.array.max() == 255  # top of the ramp maps to full scale


def test_dpi_absent_is_none(tmp_path):
    from PIL import Image

    p = tmp_path / "no_dpi.png"
    Image.fromarray(np.zeros((10, 10, 3), np.uint8)).save(p)
    assert load_image(p).dpi is None


def test_to_rgb_uint8_drops_alpha():
    rgba = np.zeros((5, 5, 4), np.uint8)
    assert to_rgb_uint8(rgba).shape == (5, 5, 3)


def test_sha256_stable(small_rgb_png):
    assert file_sha256(small_rgb_png) == file_sha256(small_rgb_png)
