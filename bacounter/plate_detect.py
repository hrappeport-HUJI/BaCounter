"""Plate detection using the known physical plate size.

The plates are standard ANSI/SBS single-well (Nunc OmniTray) trays with a fixed
footprint of 127.76 x 85.47 mm. When the image dpi is known we therefore know
the plate's size in pixels exactly, so detection reduces to *locating* bright
plate regions and dropping a rectangle of the known size at each — robust to
rim glare and reflections, which would otherwise corrupt an edge-measured box.

Detection returns proposals; the GUI lets the user confirm, nudge, add, or
remove plates.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import ndimage as ndi
from skimage.color import rgb2gray
from skimage.filters import gaussian, threshold_otsu
from skimage.measure import regionprops
from skimage.morphology import binary_closing, disk, remove_small_objects

from bacounter.model import Plate, Point

# ANSI/SBS single-well (OmniTray) footprint.
PLATE_LONG_MM = 127.76
PLATE_SHORT_MM = 85.47


def mm_to_px(mm: float, dpi: float) -> float:
    return mm * dpi / 25.4


def expected_plate_size_px(dpi: float) -> tuple[float, float]:
    """(long, short) plate side length in pixels for a given dpi."""
    return mm_to_px(PLATE_LONG_MM, dpi), mm_to_px(PLATE_SHORT_MM, dpi)


def _axis_aligned_quad(cx: float, cy: float, width: float, height: float) -> list[Point]:
    """Quad (TL, TR, BR, BL) centred at (cx, cy)."""
    hw, hh = width / 2.0, height / 2.0
    return [
        (cx - hw, cy - hh),
        (cx + hw, cy - hh),
        (cx + hw, cy + hh),
        (cx - hw, cy + hh),
    ]


def detect_plate_quads(
    img: np.ndarray,
    dpi: Optional[float] = None,
    max_plates: Optional[int] = None,
    min_area_frac: float = 0.015,
) -> list[list[Point]]:
    """Propose plate rectangles as quads (TL, TR, BR, BL) in image coordinates.

    Parameters
    ----------
    dpi:
        If known, each plate is placed as a rectangle of the exact known size
        (choosing landscape/portrait from the blob's aspect). If ``None``, the
        blob's own bounding box is used instead.
    max_plates:
        Keep only the N largest candidates.
    """
    gray = gaussian(rgb2gray(img), 2)
    thr = threshold_otsu(gray)
    mask = gray > thr
    mask = binary_closing(mask, disk(3))
    mask = remove_small_objects(mask, min_size=int(min_area_frac * mask.size))

    lbl, n = ndi.label(mask)
    if n == 0:
        return []

    if dpi:
        long_px, short_px = expected_plate_size_px(dpi)
        exp_area = long_px * short_px

    quads: list[tuple[float, list[Point]]] = []
    for region in regionprops(lbl):
        min_r, min_c, max_r, max_c = region.bbox
        bw, bh = (max_c - min_c), (max_r - min_r)
        cy, cx = region.centroid
        landscape = bw >= bh

        if dpi:
            # Reject blobs whose area is nowhere near a plate (rack speckle, pins).
            if not (0.45 * exp_area < region.bbox_area < 2.2 * exp_area):
                continue
            width, height = (long_px, short_px) if landscape else (short_px, long_px)
        else:
            width, height = float(bw), float(bh)

        quads.append((region.area, _axis_aligned_quad(cx, cy, width, height)))

    quads.sort(key=lambda t: -t[0])
    if max_plates is not None:
        quads = quads[:max_plates]
    return [q for _, q in quads]


def detect_plates(
    img: np.ndarray,
    dpi: Optional[float] = None,
    max_plates: Optional[int] = None,
) -> list[Plate]:
    """Detect plates and return :class:`~bacounter.model.Plate` proposals."""
    quads = detect_plate_quads(img, dpi=dpi, max_plates=max_plates)
    return [
        Plate(id=i + 1, label=f"plate-{i + 1}", quad=quad)
        for i, quad in enumerate(quads)
    ]
