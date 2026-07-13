"""Image loading — any raster format, any resolution.

The loader normalises whatever it is given (grayscale, RGBA, 16-bit, float, …)
to a contiguous ``(H, W, 3)`` ``uint8`` RGB array so downstream stages have a
single, predictable input. It never assumes a dpi or pixel size; dpi is read
from metadata only when present and is informational.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np

PathLike = Union[str, Path]


@dataclass
class LoadedImage:
    array: np.ndarray  # (H, W, 3) uint8
    path: str
    sha256: str
    width: int
    height: int
    dpi: Optional[float] = None


def file_sha256(path: PathLike, chunk: int = 1 << 20) -> str:
    """Streaming SHA-256 of a file (used for session integrity checks)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    """Scale an arbitrary-dtype array into 0..255 uint8."""
    if arr.dtype == np.uint8:
        return arr
    a = arr.astype(np.float64)
    mx = float(a.max()) if a.size else 0.0
    if mx <= 0:
        return np.zeros(arr.shape, dtype=np.uint8)
    if mx <= 1.0:  # float image in 0..1
        a = a * 255.0
    elif mx > 255:  # e.g. 16-bit
        a = a / mx * 255.0
    return np.clip(a, 0, 255).astype(np.uint8)


def to_rgb_uint8(arr: np.ndarray) -> np.ndarray:
    """Coerce any decoded image array to contiguous (H, W, 3) uint8 RGB."""
    arr = np.asarray(arr)
    if arr.ndim == 2:  # grayscale
        arr = np.stack([arr] * 3, axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 4:  # RGBA -> drop alpha
        arr = arr[:, :, :3]
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        arr = arr[:, :, :3]
    else:
        raise ValueError(f"Unsupported image shape {arr.shape}")
    return np.ascontiguousarray(_to_uint8(arr))


def _read_dpi(path: PathLike) -> Optional[float]:
    """Best-effort dpi from metadata; ``None`` if unavailable. Never raises."""
    try:
        from PIL import Image

        with Image.open(path) as im:
            dpi = im.info.get("dpi")
        if dpi:
            x = float(dpi[0])
            return x if x > 1 else None
    except Exception:
        pass
    return None


def _read_array(path: PathLike) -> np.ndarray:
    ext = Path(path).suffix.lower()
    if ext in (".tif", ".tiff"):
        import tifffile

        return tifffile.imread(str(path))
    import imageio.v3 as iio

    return iio.imread(str(path))


def load_image(path: PathLike) -> LoadedImage:
    """Load ``path`` as normalised RGB uint8, with hash and (optional) dpi."""
    path = str(path)
    arr = to_rgb_uint8(_read_array(path))
    h, w = arr.shape[:2]
    return LoadedImage(
        array=arr,
        path=path,
        sha256=file_sha256(path),
        width=w,
        height=h,
        dpi=_read_dpi(path),
    )
