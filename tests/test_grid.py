"""Grid math: correct layout and resolution-independence."""

from __future__ import annotations

import numpy as np
import pytest

from bacounter import COLS, N_SPOTS, ROWS
from bacounter.grid import (
    SBS_X_FRAC,
    SBS_Y_FRAC,
    build_spots,
    cell_pitch,
    seed_grid_from_plate,
    spot_center,
    spot_centers,
    spot_roi,
    well_label,
)


def _axis_aligned_quad(w, h):
    return [(0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h))]


def test_well_labels():
    assert well_label(0, 0) == "A1"
    assert well_label(7, 11) == "H12"
    assert well_label(2, 5) == "C6"


def test_grid_produces_96_spots_row_major():
    grid = seed_grid_from_plate(_axis_aligned_quad(1200, 800))
    spots = build_spots(grid)
    assert len(spots) == N_SPOTS == ROWS * COLS
    assert spots[0].label == "A1"
    assert spots[1].label == "A2"
    assert spots[COLS].label == "B1"
    assert spots[-1].label == "H12"


def test_corner_centres_match_sbs_fractions():
    w, h = 1000.0, 900.0
    grid = seed_grid_from_plate(_axis_aligned_quad(w, h))
    a1 = spot_center(grid, 0, 0)
    h12 = spot_center(grid, ROWS - 1, COLS - 1)
    assert a1 == pytest.approx((SBS_X_FRAC[0] * w, SBS_Y_FRAC[0] * h))
    assert h12 == pytest.approx((SBS_X_FRAC[1] * w, SBS_Y_FRAC[1] * h))


def test_pitch_is_uniform_and_positive():
    grid = seed_grid_from_plate(_axis_aligned_quad(1200, 800))
    centers = spot_centers(grid)
    # spacing between consecutive columns within row A should be constant
    row_a = centers[:COLS]
    dxs = np.diff(row_a[:, 0])
    assert np.allclose(dxs, dxs[0])
    px, py = cell_pitch(grid)
    assert px > 0 and py > 0


def test_resolution_independence():
    """Doubling the plate size scales all geometry by exactly 2."""
    g1 = seed_grid_from_plate(_axis_aligned_quad(600, 400))
    g2 = seed_grid_from_plate(_axis_aligned_quad(1200, 800))
    assert np.allclose(spot_centers(g2), spot_centers(g1) * 2)
    p1 = np.array(cell_pitch(g1))
    p2 = np.array(cell_pitch(g2))
    assert np.allclose(p2, p1 * 2)


def test_spot_roi_centered_and_sized():
    grid = seed_grid_from_plate(_axis_aligned_quad(1200, 800))
    x0, y0, x1, y1 = spot_roi(grid, 3, 4)
    cx, cy = spot_center(grid, 3, 4)
    assert cx == pytest.approx((x0 + x1) / 2)
    assert cy == pytest.approx((y0 + y1) / 2)
    px, py = cell_pitch(grid)
    assert (x1 - x0) == pytest.approx(grid.spot_frac * px)
    assert (y1 - y0) == pytest.approx(grid.spot_frac * py)
