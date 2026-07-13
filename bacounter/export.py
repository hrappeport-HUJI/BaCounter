"""Excel export of a counted session.

Produces one workbook with:
  * a **grid sheet per plate** — an 8x12 matrix mirroring the plate layout,
  * a **counts sheet** — one long-form row per spot (for pivoting/analysis),
  * a **metadata sheet** — image, resolution, method, timestamp, app version.
TNTC spots are written as ``"TNTC"`` and unreadable ones as ``"NA"``.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Union

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from bacounter import COLS, ROWS, __version__
from bacounter.model import Plate, Session, Spot, SpotStatus
from bacounter.pipeline import plate_total

PathLike = Union[str, Path]

_BOLD = Font(bold=True)
_CENTER = Alignment(horizontal="center")
_FILL = {
    SpotStatus.TNTC: PatternFill("solid", fgColor="FFE0A0"),      # orange
    SpotStatus.UNREADABLE: PatternFill("solid", fgColor="D0D0D0"),  # gray
    SpotStatus.EMPTY: PatternFill("solid", fgColor="F2F2F2"),      # near-white
}


def _safe_title(title: str) -> str:
    """Excel sheet titles: <=31 chars, no []:*?/\\ characters."""
    return re.sub(r"[\[\]:*?/\\]", "_", title)[:31]


def _spot_map(plate: Plate) -> dict[tuple[int, int], Spot]:
    return {(s.row, s.col): s for s in plate.spots}


def _cell_value(spot: Spot):
    if spot.result is None:
        return ""
    if spot.status is SpotStatus.TNTC:
        return "TNTC"
    if spot.status is SpotStatus.UNREADABLE:
        return "NA"
    return spot.result.count


def _write_matrix_sheet(wb: Workbook, plate: Plate) -> None:
    ws = wb.create_sheet(title=_safe_title(f"grid_{plate.label or plate.id}"))
    for c in range(COLS):  # column headers 1..12
        cell = ws.cell(1, c + 2, c + 1)
        cell.font, cell.alignment = _BOLD, _CENTER
    smap = _spot_map(plate)
    for r in range(ROWS):  # row headers A..H
        ws.cell(r + 2, 1, chr(ord("A") + r)).font = _BOLD
        for c in range(COLS):
            spot = smap.get((r, c))
            cell = ws.cell(r + 2, c + 2, _cell_value(spot) if spot else "")
            cell.alignment = _CENTER
            if spot is not None and spot.status in _FILL:
                cell.fill = _FILL[spot.status]
    ws.column_dimensions["A"].width = 4
    for c in range(COLS):
        ws.column_dimensions[chr(ord("B") + c)].width = 6


def _write_counts_sheet(wb: Workbook, session: Session) -> None:
    ws = wb.create_sheet(title="counts")
    headers = ["plate", "well", "row", "col", "count", "status", "flags",
               "method", "reviewed", "n_points"]
    for c, h in enumerate(headers, start=1):
        ws.cell(1, c, h).font = _BOLD
    row = 2
    for plate in session.plates:
        plabel = plate.label or str(plate.id)
        for spot in plate.spots:
            res = spot.result
            ws.cell(row, 1, plabel)
            ws.cell(row, 2, spot.label)
            ws.cell(row, 3, chr(ord("A") + spot.row))
            ws.cell(row, 4, spot.col + 1)
            ws.cell(row, 5, res.count if res else "")
            ws.cell(row, 6, spot.status.value)
            ws.cell(row, 7, ",".join(res.flags) if res else "")
            ws.cell(row, 8, res.method if res else "")
            ws.cell(row, 9, spot.reviewed)
            ws.cell(row, 10, res.n_points if res else "")
            row += 1
    ws.freeze_panes = "A2"


def _write_metadata_sheet(wb: Workbook, session: Session) -> None:
    ws = wb.create_sheet(title="metadata")
    rows = [
        ("image", session.scan.path),
        ("sha256", session.scan.sha256),
        ("width_px", session.scan.width),
        ("height_px", session.scan.height),
        ("dpi", session.scan.dpi if session.scan.dpi else "unknown"),
        ("method", session.method),
        ("params", str(session.params)),
        ("n_plates", len(session.plates)),
        ("exported", datetime.now().isoformat(timespec="seconds")),
        ("bacounter_version", __version__),
    ]
    for plate in session.plates:
        rows.append((f"plate_{plate.label or plate.id}_total", plate_total(plate)))
    for r, (k, v) in enumerate(rows, start=1):
        ws.cell(r, 1, k).font = _BOLD
        ws.cell(r, 2, v)
    ws.column_dimensions["A"].width = 22
    ws.column_dimensions["B"].width = 60


def export_session(session: Session, path: PathLike) -> Path:
    """Write ``session`` to an ``.xlsx`` workbook at ``path``."""
    wb = Workbook()
    wb.remove(wb.active)  # drop the default empty sheet
    for plate in session.plates:
        _write_matrix_sheet(wb, plate)
    _write_counts_sheet(wb, session)
    _write_metadata_sheet(wb, session)
    path = Path(path)
    wb.save(str(path))
    return path
