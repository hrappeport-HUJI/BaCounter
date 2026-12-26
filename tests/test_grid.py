"""Grid math: correct layout and resolution-independence."""

from __future__ import annotations

import numpy as np
import pytest

from bacounter import COLS, N_SPOTS, ROWS
from bacounter.grid import (
    DEFAULT_MARGIN_FRAC,
    build_spots,
    cell_pitch,
    effective_margin_frac,
    grid_cell_size,
    grid_center,
    grid_outer_bounds,
    resize_grid,
    resize_grid_to_handle,
    seed_grid_from_plate,
    spot_center,
    spot_centers,
    spot_roi,
    translate_grid,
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


def test_grid_is_centered_and_respects_margin():
    w, h = 1200.0, 800.0
    quad = _axis_aligned_quad(w, h)
    grid = seed_grid_from_plate(quad)
    assert grid_center(grid) == pytest.approx((w / 2, h / 2))
    assert effective_margin_frac(grid, quad) == pytest.approx(DEFAULT_MARGIN_FRAC)
    x0, y0, x1, y1 = grid_outer_bounds(grid)
    assert x0 >= DEFAULT_MARGIN_FRAC * w
    assert y0 >= DEFAULT_MARGIN_FRAC * h
    assert x1 <= (1 - DEFAULT_MARGIN_FRAC) * w
    assert y1 <= (1 - DEFAULT_MARGIN_FRAC) * h


def test_pitch_is_uniform_and_positive():
    grid = seed_grid_from_plate(_axis_aligned_quad(1200, 800))
    centers = spot_centers(grid)
    # spacing between consecutive columns within row A should be constant
    row_a = centers[:COLS]
    dxs = np.diff(row_a[:, 0])
    assert np.allclose(dxs, dxs[0])
    px, py = cell_pitch(grid)
    assert px > 0 and py > 0
    assert px == pytest.approx(py)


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
    side = grid_cell_size(grid)
    assert (x1 - x0) == pytest.approx(side)
    assert (y1 - y0) == pytest.approx(side)


def test_spot_rois_are_square_and_share_edges():
    spots = build_spots(seed_grid_from_plate(_axis_aligned_quad(1200, 800)))
    smap = {(spot.row, spot.col): spot for spot in spots}
    for spot in spots:
        x0, y0, x1, y1 = spot.roi
        assert x1 - x0 == pytest.approx(y1 - y0)
    for row in range(ROWS):
        for col in range(COLS - 1):
            assert smap[(row, col)].roi[2] == pytest.approx(
                smap[(row, col + 1)].roi[0]
            )
    for row in range(ROWS - 1):
        for col in range(COLS):
            assert smap[(row, col)].roi[3] == pytest.approx(
                smap[(row + 1, col)].roi[1]
            )


def test_translate_and_resize_stay_inside_plate():
    quad = _axis_aligned_quad(1200, 800)
    grid = seed_grid_from_plate(quad, margin_frac=0.1)
    side = grid_cell_size(grid)

    moved = translate_grid(grid, (10_000, 10_000), quad)
    assert grid_cell_size(moved) == pytest.approx(side)
    x0, y0, x1, y1 = grid_outer_bounds(moved)
    assert 0 <= x0 < x1 <= 1200
    assert 0 <= y0 < y1 <= 800

    enlarged = resize_grid(moved, side * 10, quad)
    x0, y0, x1, y1 = grid_outer_bounds(enlarged)
    assert 0 <= x0 < x1 <= 1200
    assert 0 <= y0 < y1 <= 800
    assert cell_pitch(enlarged)[0] == pytest.approx(cell_pitch(enlarged)[1])


def test_corner_resize_is_aspect_locked():
    quad = _axis_aligned_quad(1200, 800)
    grid = seed_grid_from_plate(quad, margin_frac=0.2)
    resized = resize_grid_to_handle(grid, (1100, 650), quad)
    x0, y0, x1, y1 = grid_outer_bounds(resized)
    assert (x1 - x0) / (y1 - y0) == pytest.approx(COLS / ROWS)
