"""Save / load a working session so partial counting can be resumed later.

A session is written as a human-readable ``.bacounter.json`` that references the
source image by path and records its content hash. On load we can report whether
that image is still present and unchanged, so the user is warned if it moved or
was edited.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

from bacounter.io import file_sha256
from bacounter.model import Scan, Session

PathLike = Union[str, Path]

SESSION_SUFFIX = ".bacounter.json"


def default_session_path(image_path: PathLike) -> Path:
    """Sidecar session path next to an image (``foo.tif`` -> ``foo.bacounter.json``)."""
    p = Path(image_path)
    return p.with_name(p.stem + SESSION_SUFFIX)


def save_session(session: Session, path: PathLike) -> Path:
    """Serialise ``session`` to ``path`` (pretty JSON). Returns the written path."""
    session.touch()
    path = Path(path)
    path.write_text(session.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_session(path: PathLike) -> Session:
    """Load a session from a ``.bacounter.json`` file."""
    text = Path(path).read_text(encoding="utf-8")
    return Session.model_validate_json(text)


def new_session(scan: Scan, method: str = "watershed") -> Session:
    """Create an empty session for a freshly loaded image."""
    return Session(scan=scan, method=method)


def check_image_integrity(session: Session, image_path: Optional[PathLike] = None) -> str:
    """Compare the on-disk image to the session's stored hash.

    Returns ``"ok"``, ``"missing"`` (file not found), or ``"changed"`` (hash
    differs — the file was edited or replaced).
    """
    p = Path(image_path or session.scan.path)
    if not p.exists():
        return "missing"
    if session.scan.sha256 and file_sha256(p) != session.scan.sha256:
        return "changed"
    return "ok"
