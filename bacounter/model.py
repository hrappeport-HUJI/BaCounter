"""Serializable data model for a BaCounter working session.

``Session`` is the serialization root: it holds everything needed to reopen a
half-counted plate exactly where the user left off. Every field is plain JSON
data (no numpy), and all coordinates are in **image pixel space** so they are
independent of zoom/view and of the display resolution.
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field

# A 2D point in image pixel coordinates, stored as (x, y).
Point = tuple[float, float]
# Axis-aligned region of interest: (x0, y0, x1, y1) in image pixel coordinates.
BBox = tuple[float, float, float, float]


class SpotStatus(str, Enum):
    """User/pipeline-assigned state of a single grid spot."""

    OK = "ok"
    EMPTY = "empty"
    TNTC = "tntc"  # too numerous to count
    UNREADABLE = "unreadable"


class CountResult(BaseModel):
    """Result of applying a counting method to one spot.

    ``points`` are the individually marked colonies. ``count`` is the reported
    number, which may exceed ``len(points)`` when a method *estimates* colonies
    inside clumps (e.g. area / mean-colony-area) rather than marking each one.
    """

    points: list[Point] = Field(default_factory=list)
    count: int = 0
    method: str = ""
    params: dict = Field(default_factory=dict)
    flags: list[str] = Field(default_factory=list)  # e.g. "tntc", "empty", "low_conf"
    area_stats: dict = Field(default_factory=dict)  # mean_area, total_area, coverage

    @property
    def n_points(self) -> int:
        return len(self.points)


class GridSpec(BaseModel):
    """8x12 grid registration for one plate.

    The grid is defined by the four corners of the spot-centre area (image
    coordinates, ordered TL, TR, BR, BL). Per-spot ROIs are derived from these
    corners plus ``rows``/``cols`` by ``bacounter.grid`` — this keeps the model
    resolution-independent (no dpi or absolute pixel pitch stored).
    """

    rows: int = 8
    cols: int = 12
    corners: list[Point]  # TL, TR, BR, BL of the grid of spot centres
    # New grids use the full pitch so neighbouring square ROIs share an edge.
    # The field remains serialized so legacy sessions with 0.9 still load as-is.
    spot_frac: float = 1.0


class Spot(BaseModel):
    """One grid cell and its (editable) count."""

    row: int
    col: int
    label: str  # e.g. "A1"
    roi: BBox
    status: SpotStatus = SpotStatus.OK
    reviewed: bool = False
    notes: str = ""
    result: Optional[CountResult] = None


class Plate(BaseModel):
    """A single plate detected within a scan."""

    id: int
    label: str = ""
    quad: list[Point]  # 4 corners of the plate rectangle in image coordinates
    grid: Optional[GridSpec] = None
    spots: list[Spot] = Field(default_factory=list)
    low_signal: bool = False  # dark / likely unreadable plate


class Scan(BaseModel):
    """The source image a session was built from."""

    path: str
    sha256: str = ""
    width: int = 0
    height: int = 0
    dpi: Optional[float] = None  # informational only; pipeline never requires it


class Session(BaseModel):
    """Root of everything that gets saved to / loaded from a .bacounter.json."""

    schema_version: int = 1
    scan: Scan
    plates: list[Plate] = Field(default_factory=list)
    method: str = "watershed"  # global default counting method
    params: dict = Field(default_factory=dict)  # global default params
    created: float = Field(default_factory=time.time)
    modified: float = Field(default_factory=time.time)

    def touch(self) -> None:
        """Update the modified timestamp (call before saving)."""
        self.modified = time.time()
