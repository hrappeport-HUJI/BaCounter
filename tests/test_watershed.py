"""Watershed engine behaviour on synthetic spots with known colony counts."""

from __future__ import annotations

import numpy as np
import pytest
from skimage.draw import disk

from bacounter.counting import available_methods, get_method


def make_spot(centers, radius=8, size=200, bg=(150, 150, 150), fg=(200, 40, 40)):
    """Gray spot crop with red filled disks at `centers` (list of (x, y))."""
    img = np.zeros((size, size, 3), np.uint8)
    img[:] = bg
    for cx, cy in centers:
        rr, cc = disk((cy, cx), radius, shape=img.shape[:2])
        img[rr, cc] = fg
    return img


def test_engine_is_registered():
    assert "watershed" in available_methods()


def test_counts_well_separated_colonies():
    centers = [(40, 40), (150, 45), (95, 120), (45, 160), (160, 160)]
    img = make_spot(centers, radius=8)
    res = get_method("watershed").count(img)
    assert res.count == len(centers)
    assert res.n_points == len(centers)


def test_empty_spot():
    img = make_spot([], size=200)
    res = get_method("watershed").count(img)
    assert res.count == 0
    assert "empty" in res.flags


def test_touching_colonies_are_split():
    # Two disks close enough to merge into one blob.
    centers = [(90, 100), (110, 100)]
    img = make_spot(centers, radius=12)
    res = get_method("watershed").count(img)
    assert res.count == 2


def test_confluent_spot_flagged_tntc():
    # Fill almost the whole crop with foreground.
    img = np.zeros((200, 200, 3), np.uint8)
    img[:] = (150, 150, 150)
    img[10:190, 10:190] = (200, 40, 40)
    res = get_method("watershed").count(img)
    assert "tntc" in res.flags
    assert res.count > 0  # area-based estimate, not a precise enumeration


def test_points_are_within_crop():
    centers = [(40, 40), (150, 150)]
    img = make_spot(centers)
    res = get_method("watershed").count(img)
    for x, y in res.points:
        assert 0 <= x < 200 and 0 <= y < 200
