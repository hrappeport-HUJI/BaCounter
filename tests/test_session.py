"""Session save/load and image-integrity checks."""

from __future__ import annotations

from bacounter.io import load_image
from bacounter.model import Scan
from bacounter.session import (
    check_image_integrity,
    default_session_path,
    load_session,
    new_session,
    save_session,
)


def _session_for(image_path):
    img = load_image(image_path)
    scan = Scan(
        path=img.path, sha256=img.sha256, width=img.width, height=img.height, dpi=img.dpi
    )
    return new_session(scan)


def test_save_load_roundtrip(tmp_path, small_rgb_png):
    session = _session_for(small_rgb_png)
    session.method = "watershed"
    out = default_session_path(small_rgb_png)
    save_session(session, out)
    assert out.exists()

    loaded = load_session(out)
    assert loaded.scan.path == session.scan.path
    assert loaded.scan.sha256 == session.scan.sha256
    assert loaded.method == "watershed"


def test_integrity_ok_missing_changed(tmp_path, small_rgb_png):
    session = _session_for(small_rgb_png)
    assert check_image_integrity(session) == "ok"

    # Point at a nonexistent file.
    session.scan.path = str(tmp_path / "gone.png")
    assert check_image_integrity(session) == "missing"

    # Restore path but corrupt the stored hash -> "changed".
    session.scan.path = str(small_rgb_png)
    session.scan.sha256 = "0" * 64
    assert check_image_integrity(session) == "changed"


def test_default_session_path_suffix(tmp_path):
    p = default_session_path(tmp_path / "PlateMaster_1E-6016.tif")
    assert p.name == "PlateMaster_1E-6016.bacounter.json"
