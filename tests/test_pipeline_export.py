"""End-to-end (headless): seed grid -> count plate -> export Excel."""

from __future__ import annotations

import numpy as np
import pytest
from openpyxl import load_workbook
from skimage.draw import disk

from bacounter import COLS, N_SPOTS, ROWS
from bacounter.export import export_session
from bacounter.grid import seed_grid_from_plate, spot_center
from bacounter.model import Plate, Scan, Session, SpotStatus
from bacounter.pipeline import count_plate, plate_total


def _draw_colonies(img, center, n, radius=6, spread=18):
    cx, cy = center
    offsets = [(0, 0), (-spread, -spread), (spread, -spread), (spread, spread),
               (-spread, spread)]
    for i in range(n):
        ox, oy = offsets[i]
        rr, cc = disk((cy + oy, cx + ox), radius, shape=img.shape[:2])
        img[rr, cc] = (200, 40, 40)


@pytest.fixture
def synthetic_plate(tmp_path):
    w, h = 900, 700
    img = np.full((h, w, 3), 150, np.uint8)
    quad = [(0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h))]
    grid = seed_grid_from_plate(quad)
    expected = {(2, 3): 4, (5, 7): 1, (0, 0): 3}
    for (r, c), n in expected.items():
        _draw_colonies(img, spot_center(grid, r, c), n)
    plate = Plate(id=1, label="p1", quad=quad, grid=grid)
    scan = Scan(path=str(tmp_path / "syn.png"), width=w, height=h)
    session = Session(scan=scan, plates=[plate], method="watershed")
    return img, session, expected


def test_count_plate_matches_known(synthetic_plate):
    img, session, expected = synthetic_plate
    plate = count_plate(img, session.plates[0])
    assert len(plate.spots) == N_SPOTS
    smap = {(s.row, s.col): s for s in plate.spots}
    for (r, c), n in expected.items():
        assert smap[(r, c)].result.count == n, f"spot {(r, c)}"
    # a spot we left blank
    assert smap[(4, 4)].result.count == 0
    assert smap[(4, 4)].status is SpotStatus.EMPTY
    assert plate_total(plate) == sum(expected.values())


def test_points_in_image_coordinates(synthetic_plate):
    img, session, _ = synthetic_plate
    plate = count_plate(img, session.plates[0])
    smap = {(s.row, s.col): s for s in plate.spots}
    spot = smap[(2, 3)]
    cx, cy = spot_center(plate.grid, 2, 3)
    # detected points should sit near the spot centre, not near (0,0)
    for x, y in spot.result.points:
        assert abs(x - cx) < 60 and abs(y - cy) < 60


def test_recount_preserves_reviewed_spot(synthetic_plate):
    img, session, _ = synthetic_plate
    plate = count_plate(img, session.plates[0])
    spot = plate.spots[0]
    spot.result.count = 123
    spot.reviewed = True
    count_plate(img, plate)
    assert spot.result.count == 123
    assert spot.reviewed is True


def test_export_excel(synthetic_plate, tmp_path):
    img, session, expected = synthetic_plate
    count_plate(img, session.plates[0])
    out = tmp_path / "out.xlsx"
    export_session(session, out)
    assert out.exists()

    wb = load_workbook(out)
    assert "grid_p1" in wb.sheetnames
    assert "counts" in wb.sheetnames
    assert "metadata" in wb.sheetnames
    # counts sheet: header + 96 spot rows
    counts = wb["counts"]
    assert counts.max_row == 1 + N_SPOTS
    # grid matrix: A1 cell (row2,col2) equals the A1 count (3)
    grid = wb["grid_p1"]
    assert grid.cell(2, 2).value == expected[(0, 0)]
