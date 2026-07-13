"""Headless orchestration: run a counting engine over a plate's 96 spots.

Each spot's ROI is cropped from the (deskewed) plate image, handed to the
engine, and the returned points are translated from spot-local coordinates back
into image coordinates so they line up with the rest of the session.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from bacounter import grid as gridmod
from bacounter.counting import get_method
from bacounter.counting.base import CountingMethod
from bacounter.model import CountResult, Plate, Session, Spot, SpotStatus

ProgressFn = Callable[[int, int], None]


def _crop_roi(image: np.ndarray, roi) -> tuple[np.ndarray, tuple[int, int]]:
    """Crop an axis-aligned ROI, clamped to the image; return (crop, (ox, oy))."""
    x0, y0, x1, y1 = roi
    h, w = image.shape[:2]
    xi0, yi0 = max(0, int(round(x0))), max(0, int(round(y0)))
    xi1, yi1 = min(w, int(round(x1))), min(h, int(round(y1)))
    return image[yi0:yi1, xi0:xi1], (xi0, yi0)


def _status_from_result(res: CountResult) -> SpotStatus:
    if "tntc" in res.flags:
        return SpotStatus.TNTC
    if "empty" in res.flags or res.count == 0:
        return SpotStatus.EMPTY
    return SpotStatus.OK


def count_spot(
    image: np.ndarray,
    spot: Spot,
    method: CountingMethod,
    params: Optional[dict] = None,
) -> Spot:
    """Count one spot in-place (sets ``spot.result`` and ``spot.status``).

    Does not touch spots the user already reviewed.
    """
    if spot.reviewed:
        return spot
    crop, (ox, oy) = _crop_roi(image, spot.roi)
    if crop.size == 0:
        spot.result = CountResult(count=0, method=method.name, flags=["unreadable"])
        spot.status = SpotStatus.UNREADABLE
        return spot
    res = method.count(crop, params=params)
    res.points = [(x + ox, y + oy) for (x, y) in res.points]  # -> image coords
    spot.result = res
    spot.status = _status_from_result(res)
    return spot


def count_plate(
    image: np.ndarray,
    plate: Plate,
    method_name: Optional[str] = None,
    params: Optional[dict] = None,
    progress: Optional[ProgressFn] = None,
) -> Plate:
    """Count all spots of a plate (building spots from the grid if needed)."""
    if plate.grid is None:
        raise ValueError(f"Plate {plate.id} has no grid; register a grid first.")
    if not plate.spots:
        plate.spots = gridmod.build_spots(plate.grid)

    if plate.low_signal:
        for spot in plate.spots:
            if not spot.reviewed:
                spot.status = SpotStatus.UNREADABLE
                spot.result = CountResult(count=0, method="", flags=["unreadable"])
        return plate

    method = get_method(method_name or "watershed")
    n = len(plate.spots)
    for i, spot in enumerate(plate.spots):
        count_spot(image, spot, method, params)
        if progress:
            progress(i + 1, n)
    return plate


def count_session(
    image: np.ndarray,
    session: Session,
    params: Optional[dict] = None,
    progress: Optional[ProgressFn] = None,
) -> Session:
    """Count every plate in a session using its configured method/params."""
    for plate in session.plates:
        count_plate(image, plate, session.method, params or session.params, progress)
    return session


def plate_total(plate: Plate) -> int:
    """Sum of counts across a plate's spots (TNTC/unreadable count as reported)."""
    return sum(s.result.count for s in plate.spots if s.result is not None)
