"""Color-agnostic colony/background separation for a single spot crop.

Colonies are found as pixels whose CIELAB colour differs from the crop's local
background by more than a threshold (``deltaE``). Because it keys on *difference
from background* rather than a fixed hue, the same code finds red/magenta
colonies on chromogenic agar and white/cream colonies on plain agar, and copes
with the darker-or-lighter ambiguity automatically.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import ndimage as ndi
from skimage.color import rgb2lab
from skimage.filters import threshold_otsu
from skimage.morphology import (
    binary_opening,
    disk,
    remove_small_holes,
    remove_small_objects,
)

# Minimum LAB deltaE for a pixel to count as colony (guards blank spots from
# Otsu latching onto sensor noise).
DEFAULT_MIN_DELTAE = 6.0


def background_lab(lab: np.ndarray) -> np.ndarray:
    """Robust background colour = per-channel median (colonies are the minority)."""
    return np.median(lab.reshape(-1, 3), axis=0)


def deltae_map(crop: np.ndarray) -> np.ndarray:
    """Per-pixel CIELAB distance from the crop's background colour."""
    if crop.ndim == 2:
        crop = np.stack([crop] * 3, axis=-1)
    lab = rgb2lab(crop[:, :, :3])
    bg = background_lab(lab)
    return np.sqrt(((lab - bg) ** 2).sum(axis=2))


def foreground_mask(
    crop: np.ndarray,
    min_deltae: float = DEFAULT_MIN_DELTAE,
    sensitivity: float = 1.0,
    min_area: Optional[int] = None,
) -> np.ndarray:
    """Boolean colony mask for an RGB spot ``crop``.

    Parameters
    ----------
    min_deltae:
        Absolute LAB-distance floor; blank spots stay empty.
    sensitivity:
        Scales the Otsu threshold (>1 stricter, <1 looser).
    min_area:
        Speckle/hole cleanup size in px; auto-derived from crop size if None.
    """
    if crop.ndim == 2:
        crop = np.stack([crop] * 3, axis=-1)
    lab = rgb2lab(crop[:, :, :3])
    bg = background_lab(lab)
    de = np.sqrt(((lab - bg) ** 2).sum(axis=2))
    if de.max() < min_deltae:
        return np.zeros(de.shape, dtype=bool)

    try:
        t = threshold_otsu(de)
    except Exception:
        t = de.max() * 0.5
    thr = max(t / max(sensitivity, 1e-3), min_deltae)
    mask = de > thr

    # Orientation guard: when colonies fill most of the crop, the median
    # background sits on colony colour and the mask inverts (it selects the
    # agar). Chromogenic colonies are more chromatic than agar, so flip to the
    # higher-chroma class when the signal is clear.
    if mask.any() and (~mask).any():
        chroma = np.sqrt(lab[:, :, 1] ** 2 + lab[:, :, 2] ** 2)
        if chroma[mask].mean() + 3.0 < chroma[~mask].mean():
            mask = ~mask

    if min_area is None:
        min_area = max(4, int(0.00008 * mask.size))
    mask = remove_small_holes(mask, area_threshold=min_area)
    mask = remove_small_objects(mask, min_size=min_area)
    mask = binary_opening(mask, disk(1))
    return mask


def coverage(mask: np.ndarray) -> float:
    """Fraction of the crop occupied by foreground."""
    return float(mask.mean()) if mask.size else 0.0


def estimate_colony_area(mask: np.ndarray) -> float:
    """Median area (px) of connected components — the typical single-colony size.

    Uses the smaller components (below the median) as the single-colony estimate
    so that a few large clumps do not inflate it.
    """
    labels, n = ndi.label(mask)
    if n == 0:
        return 0.0
    areas = np.bincount(labels.ravel())[1:]
    if areas.size == 0:
        return 0.0
    small = areas[areas <= np.median(areas)]
    return float(np.median(small)) if small.size else float(np.median(areas))
