"""8x12 square-grid registration — resolution-independent.

The grid is described by the four corners of the *spot-centre area* (image
coordinates, ordered TL, TR, BR, BL). Everything else — individual spot centres,
per-spot ROIs, well labels — is derived from those corners plus the row/column
counts by bilinear interpolation. No dpi or absolute pixel pitch is assumed, so
the same code works at any image resolution.

A grid is seeded as the largest centred 12x8 array of touching square cells that
respects a plate-relative margin.  ``GridSpec.corners`` continue to describe the
four *outer spot centres* for backwards-compatible session serialization.
"""

from __future__ import annotations

import numpy as np

from bacounter.model import BBox, GridSpec, Point, Spot, SpotStatus

DEFAULT_MARGIN_FRAC = 0.08
MAX_MARGIN_FRAC = 0.40


def well_label(row: int, col: int) -> str:
    """(0-based row, 0-based col) -> spreadsheet-style well label, e.g. (0,0)->'A1'."""
    return f"{chr(ord('A') + row)}{col + 1}"


def _bilerp(corners: list[Point], u: float, v: float) -> np.ndarray:
    """Bilinear interpolation inside a quad (corners TL, TR, BR, BL); u,v in [0,1]."""
    tl, tr, br, bl = (np.asarray(c, dtype=float) for c in corners)
    top = (1 - u) * tl + u * tr
    bottom = (1 - u) * bl + u * br
    return (1 - v) * top + v * bottom


def plate_bounds(quad: list[Point]) -> BBox:
    """Axis-aligned ``(x0, y0, x1, y1)`` bounds of a detected plate quad."""
    points = np.asarray(quad, dtype=float)
    return (
        float(points[:, 0].min()),
        float(points[:, 1].min()),
        float(points[:, 0].max()),
        float(points[:, 1].max()),
    )


def make_square_grid(
    center: Point,
    cell_size: float,
    rows: int = 8,
    cols: int = 12,
) -> GridSpec:
    """Build an axis-aligned grid from its centre and square cell side."""
    if rows < 1 or cols < 1:
        raise ValueError("rows and cols must be positive")
    if cell_size <= 0:
        raise ValueError("cell_size must be positive")
    cx, cy = center
    hx = (cols - 1) * cell_size / 2.0
    hy = (rows - 1) * cell_size / 2.0
    return GridSpec(
        rows=rows,
        cols=cols,
        corners=[
            (cx - hx, cy - hy),
            (cx + hx, cy - hy),
            (cx + hx, cy + hy),
            (cx - hx, cy + hy),
        ],
        spot_frac=1.0,
    )


def seed_grid_from_plate(
    quad: list[Point],
    rows: int = 8,
    cols: int = 12,
    margin_frac: float = DEFAULT_MARGIN_FRAC,
) -> GridSpec:
    """Seed a centred grid of touching square cells inside a plate.

    ``margin_frac`` is a minimum inset on each axis relative to that plate
    dimension.  The limiting axis determines the common cell side; any aspect
    ratio slack on the other axis is shared equally between its two margins.
    """
    if not 0.0 <= margin_frac < 0.5:
        raise ValueError("margin_frac must be in [0, 0.5)")
    x0, y0, x1, y1 = plate_bounds(quad)
    width, height = x1 - x0, y1 - y0
    if width <= 0 or height <= 0:
        raise ValueError("plate quad must have positive width and height")
    usable_w = width * (1.0 - 2.0 * margin_frac)
    usable_h = height * (1.0 - 2.0 * margin_frac)
    cell_size = min(usable_w / cols, usable_h / rows)
    return make_square_grid(
        ((x0 + x1) / 2.0, (y0 + y1) / 2.0), cell_size, rows, cols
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


def grid_center(grid: GridSpec) -> Point:
    """Centre of the complete grid footprint."""
    corners = np.asarray(grid.corners, dtype=float)
    center = corners.mean(axis=0)
    return float(center[0]), float(center[1])


def grid_cell_size(grid: GridSpec) -> float:
    """Square side represented by a grid, using the smaller legacy pitch."""
    return min(cell_pitch(grid))


def grid_outer_bounds(grid: GridSpec) -> BBox:
    """Outer bounds of all cells, including half a cell past edge centres."""
    cx, cy = grid_center(grid)
    side = grid_cell_size(grid)
    hw = grid.cols * side / 2.0
    hh = grid.rows * side / 2.0
    return cx - hw, cy - hh, cx + hw, cy + hh


def grid_handle_points(grid: GridSpec) -> list[Point]:
    """Return centre followed by TL, TR, BR, BL outer resize handles."""
    cx, cy = grid_center(grid)
    x0, y0, x1, y1 = grid_outer_bounds(grid)
    return [(cx, cy), (x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _max_cell_size_at(center: Point, quad: list[Point], rows: int, cols: int) -> float:
    x0, y0, x1, y1 = plate_bounds(quad)
    cx, cy = center
    return min(
        2.0 * max(cx - x0, 0.0) / cols,
        2.0 * max(x1 - cx, 0.0) / cols,
        2.0 * max(cy - y0, 0.0) / rows,
        2.0 * max(y1 - cy, 0.0) / rows,
    )


def translate_grid(grid: GridSpec, center: Point, quad: list[Point]) -> GridSpec:
    """Translate a grid, clamping its complete footprint inside ``quad``."""
    side = grid_cell_size(grid)
    x0, y0, x1, y1 = plate_bounds(quad)
    hw, hh = grid.cols * side / 2.0, grid.rows * side / 2.0
    if 2 * hw > x1 - x0 or 2 * hh > y1 - y0:
        side = min((x1 - x0) / grid.cols, (y1 - y0) / grid.rows)
        hw, hh = grid.cols * side / 2.0, grid.rows * side / 2.0
    cx = float(np.clip(center[0], x0 + hw, x1 - hw))
    cy = float(np.clip(center[1], y0 + hh, y1 - hh))
    return make_square_grid((cx, cy), side, grid.rows, grid.cols)


def resize_grid(grid: GridSpec, cell_size: float, quad: list[Point]) -> GridSpec:
    """Resize about the current centre, clamped to remain inside ``quad``."""
    center = grid_center(grid)
    maximum = _max_cell_size_at(center, quad, grid.rows, grid.cols)
    if maximum <= 0:
        raise ValueError("grid centre must lie inside the plate")
    side = float(np.clip(cell_size, np.finfo(float).eps, maximum))
    return make_square_grid(center, side, grid.rows, grid.cols)


def resize_grid_to_handle(
    grid: GridSpec, handle: Point, quad: list[Point]
) -> GridSpec:
    """Aspect-lock a dragged corner handle to the nearest square-grid size."""
    cx, cy = grid_center(grid)
    dx, dy = abs(handle[0] - cx), abs(handle[1] - cy)
    # Least-squares projection of the pointer onto (cols/2, rows/2) * side.
    hc, hr = grid.cols / 2.0, grid.rows / 2.0
    side = (hc * dx + hr * dy) / (hc * hc + hr * hr)
    return resize_grid(grid, side, quad)


def effective_margin_frac(grid: GridSpec, quad: list[Point]) -> float:
    """Minimum centred plate-relative margin implied by the grid's size."""
    x0, y0, x1, y1 = plate_bounds(quad)
    width, height = x1 - x0, y1 - y0
    side = grid_cell_size(grid)
    mx = (width - grid.cols * side) / (2.0 * width)
    my = (height - grid.rows * side) / (2.0 * height)
    return float(np.clip(min(mx, my), 0.0, MAX_MARGIN_FRAC))


def spot_roi(grid: GridSpec, row: int, col: int) -> BBox:
    """Axis-aligned ROI (x0, y0, x1, y1) around a spot centre.

    Side length is ``spot_frac`` of the smaller cell pitch on both axes. New
    constrained grids have equal pitches and ``spot_frac=1``, yielding touching
    square ROIs. The smaller-pitch rule safely normalises malformed legacy grids.
    """
    cx, cy = spot_center(grid, row, col)
    side = grid.spot_frac * grid_cell_size(grid)
    half = side / 2.0
    return (cx - half, cy - half, cx + half, cy + half)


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
