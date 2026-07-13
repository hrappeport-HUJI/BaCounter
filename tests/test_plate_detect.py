"""dpi-driven plate detection."""

from __future__ import annotations

import numpy as np

from bacounter.plate_detect import (
    detect_plate_quads,
    detect_plates,
    expected_plate_size_px,
)


def _bbox(quad):
    xs = [p[0] for p in quad]
    ys = [p[1] for p in quad]
    return min(xs), min(ys), max(xs), max(ys)


def test_expected_size_scales_with_dpi():
    long100, short100 = expected_plate_size_px(100)
    long200, short200 = expected_plate_size_px(200)
    assert long200 == 2 * long100
    assert round(long100) == 503 and round(short100) == 336


def test_detects_known_size_rectangle():
    dpi = 100  # plate ~ 503 x 336 px, fits a small test image
    long_px, short_px = expected_plate_size_px(dpi)
    h, w = 700, 900
    img = np.zeros((h, w, 3), np.uint8)  # dark "rack"
    cx, cy = 450, 350
    x0, y0 = int(cx - long_px / 2), int(cy - short_px / 2)
    x1, y1 = int(cx + long_px / 2), int(cy + short_px / 2)
    img[y0:y1, x0:x1] = 230  # bright landscape "plate"

    plates = detect_plates(img, dpi=dpi)
    assert len(plates) == 1
    bx0, by0, bx1, by1 = _bbox(plates[0].quad)
    assert abs((bx1 - bx0) - long_px) < 5  # landscape: long side horizontal
    assert abs((by1 - by0) - short_px) < 5
    assert abs((bx0 + bx1) / 2 - cx) < 5
    assert abs((by0 + by1) / 2 - cy) < 5


def test_rejects_non_plate_blobs():
    dpi = 100
    img = np.zeros((700, 900, 3), np.uint8)
    img[100:130, 100:130] = 240  # tiny bright speck, not plate-sized
    assert detect_plate_quads(img, dpi=dpi) == []
