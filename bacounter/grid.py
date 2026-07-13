"""8x12 grid registration — resolution-independent.

The grid is described by the four corners of the *spot-centre area* (image
coordinates, ordered TL, TR, BR, BL). Everything else — individual spot centres,
per-spot ROIs, well labels — is derived from those corners plus the row/column
counts by bilinear interpolation. No dpi or absolute pixel pitch is assumed, so
the same code works at any image resolution.

A grid can be *seeded* from a detected plate rectangle using standard SBS
fractions (where the 96-spot array sits inside a microplate/OmniTray footprint);
the user then nudges the four corners to fine-tune.
"""

from __future__ import annotations

import numpy as np

from bacounter.model import BBox, GridSpec, Point, Spot, SpotStatus

# Fractional position of the outer spot *centres* within the plate rectangle,
# from the SBS/ANSI 96 layout (A1 and H12 centres relative to a 127.76x85.48 mm
# footprint). Used only to seed a grid; the user adjusts afterwards.
SBS_X_FRAC = (0.1126, 0.8880)  # left (col 1) .. right (col 12) centre fraction
SBS_Y_FRAC = (0.1315, 0.8682)  # top (row A) .. bottom (row H) centre fraction


def well_label(row: int, col: int) -> str:
    """(0-based row, 0-based col) -> spreadsheet-style well label, e.g. (0,0)->'A1'."""
    return f"{chr(ord('A') + row)}{col + 1}"


def _bilerp(corners: list[Point], u: float, v: float) -> np.ndarray:
    """Bilinear interpolation inside a quad (corners TL, TR, BR, BL); u,v in [0,1]."""
    tl, tr, br, bl = (np.asarray(c, dtype=float) for c in corners)
    top = (1 - u) * tl + u * tr
    bottom = (1 - u) * bl + u * br
    return (1 - v) * top + v * bottom


def seed_grid_from_plate(
    quad: list[Point],
    rows: int = 8,
    cols: int = 12,
    x_frac: tuple[float, float] = SBS_X_FRAC,
    y_frac: tuple[float, float] = SBS_Y_FRAC,
    spot_frac: float = 0.9,
) -> GridSpec:
    """Seed a grid from a plate rectangle using SBS fractional insets.

    ``quad`` is the plate's four corners (TL, TR, BR, BL). The returned grid's
    corners are the spot-centre area (inset from the plate walls).
    """
    x0, x1 = x_frac
    y0, y1 = y_frac
    corners = [
        _bilerp(quad, x0, y0),  # TL centre
        _bilerp(quad, x1, y0),  # TR centre
        _bilerp(quad, x1, y1),  # BR centre
        _bilerp(quad, x0, y1),  # BL centre
    ]
    return GridSpec(
        rows=rows,
        cols=cols,
        corners=[tuple(c) for c in corners],
        spot_frac=spot_frac,
    )


def spot_center(grid: GridSpec, row: int, col: int) -> Point:
    """Centre of one spot in image coordinates."""
    u = col / (grid.cols - 1) if grid.cols > 1 else 0.0
    v = row / (grid.rows - 1) if grid.rows > 1 else 0.0
    return tuple(_bilerp(grid.corners, u, v))


def spot_centers(grid: GridSpec) -> np.ndarray:
    """All spot centres as an (rows*cols, 2) array, row-major (A1, A2, …)."""
    return np.array(
        [spot_center(grid, r, c) for r in range(grid.rows) for c in range(grid.cols)]
    )


def cell_pitch(grid: GridSpec) -> tuple[float, float]:
    """Approximate (x, y) spacing between adjacent spot centres, in pixels."""
    tl, tr, br, bl = (np.asarray(c, float) for c in grid.corners)
    px = np.linalg.norm(tr - tl) / max(grid.cols - 1, 1)
    py = np.linalg.norm(bl - tl) / max(grid.rows - 1, 1)
    return float(px), float(py)


def spot_roi(grid: GridSpec, row: int, col: int) -> BBox:
    """Axis-aligned ROI (x0, y0, x1, y1) around a spot centre.

    Side length is ``spot_frac`` of the cell pitch on each axis.
    """
    cx, cy = spot_center(grid, row, col)
    px, py = cell_pitch(grid)
    hx = grid.spot_frac * px / 2.0
    hy = grid.spot_frac * py / 2.0
    return (cx - hx, cy - hy, cx + hx, cy + hy)


def build_spots(grid: GridSpec) -> list[Spot]:
    """Create the full set of (empty) spots for a grid, row-major."""
    spots: list[Spot] = []
    for r in range(grid.rows):
        for c in range(grid.cols):
            spots.append(
                Spot(
                    row=r,
                    col=c,
                    label=well_label(r, c),
                    roi=spot_roi(grid, r, c),
                    status=SpotStatus.OK,
                )
            )
    return spots
