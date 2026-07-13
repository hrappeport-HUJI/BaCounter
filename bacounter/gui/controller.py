"""The BaCounter control panel and napari-layer orchestration.

Workflow the panel drives:
    Load image -> Detect plates -> Propose grid -> Count -> Review/edit -> Save/Export

Layers used (napari stores coordinates as (row, col) = (y, x); the model uses
(x, y), so conversions happen at the boundary):
    * "scan"        Image  -- the loaded image
    * "plates"      Shapes -- editable plate rectangles (proposals)
    * "grid"        Shapes -- the 96 spot ROIs of the active plate, labelled with counts
    * "grid corners" Points -- 4 draggable handles that reshape the grid
    * "CFUs"        Points -- one marker per colony, user-editable (add/delete)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from qtpy.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

import bacounter.counting  # noqa: F401  ensure engines are registered
from bacounter import COLS, ROWS
from bacounter import grid as gridmod
from bacounter.counting import available_methods
from bacounter.export import export_session
from bacounter.io import load_image
from bacounter.model import CountResult, Plate, Scan, Session, SpotStatus
from bacounter.pipeline import count_plate, plate_total
from bacounter.plate_detect import _axis_aligned_quad, detect_plates, expected_plate_size_px
from bacounter.session import (
    check_image_integrity,
    default_session_path,
    load_session,
    new_session,
    save_session,
)

BACOUNTER_LAYERS = ("scan", "plates", "grid", "grid corners", "CFUs")


# --- coordinate helpers: model (x, y)  <->  napari (row, col) ----------------
def xy_to_rc(points) -> np.ndarray:
    return np.array([[y, x] for (x, y) in points], dtype=float).reshape(-1, 2)


def rc_to_xy(arr) -> list[tuple[float, float]]:
    return [(float(x), float(y)) for (y, x) in np.asarray(arr)]


def roi_to_rect_rc(roi) -> np.ndarray:
    x0, y0, x1, y1 = roi
    return np.array([[y0, x0], [y0, x1], [y1, x1], [y1, x0]], dtype=float)


def quad_to_rc(quad) -> np.ndarray:
    return np.array([[y, x] for (x, y) in quad], dtype=float)


def rc_rect_to_bbox_quad(shape_rc):
    """A napari rectangle's vertices (row,col) -> axis-aligned quad [(x,y)*4]."""
    ys = shape_rc[:, 0]
    xs = shape_rc[:, 1]
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


class BaCounterWidget(QWidget):
    def __init__(self, viewer):
        super().__init__()
        self.viewer = viewer
        self.image: Optional[np.ndarray] = None
        self.session: Optional[Session] = None
        self.active_idx: int = 0
        self.session_path: Optional[str] = None
        self._updating = False

        self.img_layer = None
        self.plates_layer = None
        self.grid_layer = None
        self.corner_layer = None
        self.cfu_layer = None

        self._build_ui()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        layout = QVBoxLayout()
        self.setLayout(layout)

        # 1. Load
        g_load = QGroupBox("1. Image")
        f = QVBoxLayout()
        self.btn_load = QPushButton("Load image…")
        self.btn_load.clicked.connect(self.on_load_image)
        f.addWidget(self.btn_load)
        g_load.setLayout(f)
        layout.addWidget(g_load)

        # 2. Plates
        g_plate = QGroupBox("2. Plates")
        pf = QFormLayout()
        self.dpi_spin = QDoubleSpinBox()
        self.dpi_spin.setRange(0, 5000)
        self.dpi_spin.setValue(600)
        self.dpi_spin.setSuffix(" dpi")
        pf.addRow("Resolution", self.dpi_spin)
        self.btn_detect = QPushButton("Detect plates")
        self.btn_detect.clicked.connect(self.on_detect)
        self.btn_add_plate = QPushButton("Add plate")
        self.btn_add_plate.clicked.connect(self.on_add_plate)
        row = QHBoxLayout()
        row.addWidget(self.btn_detect)
        row.addWidget(self.btn_add_plate)
        pf.addRow(row)
        self.plate_combo = QComboBox()
        self.plate_combo.currentIndexChanged.connect(self.on_plate_selected)
        pf.addRow("Active plate", self.plate_combo)
        g_plate.setLayout(pf)
        layout.addWidget(g_plate)

        # 3. Grid
        g_grid = QGroupBox("3. Grid")
        gf = QVBoxLayout()
        self.btn_grid = QPushButton("Propose 8×12 grid")
        self.btn_grid.clicked.connect(self.on_propose_grid)
        gf.addWidget(self.btn_grid)
        gf.addWidget(QLabel("Drag the 4 corner handles to align."))
        g_grid.setLayout(gf)
        layout.addWidget(g_grid)

        # 4. Count
        g_count = QGroupBox("4. Count")
        cf = QFormLayout()
        self.method_combo = QComboBox()
        self.method_combo.addItems(available_methods())
        cf.addRow("Method", self.method_combo)
        self.btn_count = QPushButton("Count active plate")
        self.btn_count.clicked.connect(self.on_count)
        cf.addRow(self.btn_count)
        self.btn_apply = QPushButton("Apply manual edits")
        self.btn_apply.clicked.connect(self.on_apply_edits)
        cf.addRow(self.btn_apply)
        cf.addRow(QLabel("Click a grid cell to zoom in.\nEdit the 'CFUs' points layer."))
        g_count.setLayout(cf)
        layout.addWidget(g_count)

        # 5. Session / export
        g_io = QGroupBox("5. Save / Export")
        iof = QVBoxLayout()
        row2 = QHBoxLayout()
        self.btn_save = QPushButton("Save session")
        self.btn_save.clicked.connect(self.on_save)
        self.btn_load_sess = QPushButton("Load session")
        self.btn_load_sess.clicked.connect(self.on_load_session)
        row2.addWidget(self.btn_save)
        row2.addWidget(self.btn_load_sess)
        iof.addLayout(row2)
        self.btn_export = QPushButton("Export to Excel…")
        self.btn_export.clicked.connect(self.on_export)
        iof.addWidget(self.btn_export)
        g_io.setLayout(iof)
        layout.addWidget(g_io)

        self.status = QLabel("Load an image to begin.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addStretch()

    def set_status(self, msg: str):
        self.status.setText(msg)

    # -------------------------------------------------------------- loading
    def on_load_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load plate image", "", "Images (*.tif *.tiff *.png *.jpg *.jpeg)"
        )
        if path:
            self.load_image(path)

    def load_image(self, path: str):
        li = load_image(path)
        self.image = li.array
        scan = Scan(
            path=li.path, sha256=li.sha256, width=li.width, height=li.height, dpi=li.dpi
        )
        self.session = new_session(scan)
        self.active_idx = 0
        if li.dpi:
            self.dpi_spin.setValue(li.dpi)
        self._clear_layers()
        self.img_layer = self.viewer.add_image(self.image, name="scan")
        self.viewer.reset_view()
        self.set_status(
            f"Loaded {Path(path).name}  ({li.width}×{li.height}, "
            f"dpi={li.dpi or 'unknown'}). Now Detect plates."
        )

    # -------------------------------------------------------------- plates
    def _current_dpi(self) -> Optional[float]:
        v = self.dpi_spin.value()
        return v if v > 0 else None

    def _default_plate(self, plate_id: int) -> Plate:
        h, w = self.image.shape[:2]
        dpi = self._current_dpi()
        if dpi:
            long_px, short_px = expected_plate_size_px(dpi)
        else:
            long_px, short_px = w * 0.6, h * 0.4
        quad = _axis_aligned_quad(w / 2, h / 2, long_px, short_px)
        return Plate(id=plate_id, label=f"plate-{plate_id}", quad=quad)

    def on_detect(self):
        if self.image is None:
            return self._warn("Load an image first.")
        plates = detect_plates(self.image, dpi=self._current_dpi())
        if not plates:
            plates = [self._default_plate(1)]
            msg = "No plates auto-found; added one — drag it into place."
        else:
            msg = f"Detected {len(plates)} plate(s). Adjust rectangles, add any missed, then Propose grid."
        self.session.plates = plates
        self.active_idx = 0
        self._refresh_plates_layer()
        self._populate_plate_combo()
        self._refresh_grid_layers()
        self.set_status(msg)

    def on_add_plate(self):
        if self.image is None:
            return self._warn("Load an image first.")
        self._sync_quads_from_layer()
        new_id = len(self.session.plates) + 1
        self.session.plates.append(self._default_plate(new_id))
        self.active_idx = len(self.session.plates) - 1
        self._refresh_plates_layer()
        self._populate_plate_combo()
        self.set_status("Added a plate — drag it onto the missed plate, then Propose grid.")

    def _refresh_plates_layer(self):
        rects = [quad_to_rc(p.quad) for p in self.session.plates]
        if self.plates_layer is None:
            self.plates_layer = self.viewer.add_shapes(
                rects, shape_type="rectangle", name="plates",
                edge_color="red", face_color="transparent", edge_width=6,
            )
        else:
            self.plates_layer.data = rects
            self.plates_layer.shape_type = ["rectangle"] * len(rects)

    def _populate_plate_combo(self):
        self._updating = True
        self.plate_combo.clear()
        self.plate_combo.addItems([p.label for p in self.session.plates])
        self.plate_combo.setCurrentIndex(self.active_idx)
        self._updating = False

    def on_plate_selected(self, idx: int):
        if self._updating or idx < 0:
            return
        self.active_idx = idx
        self._refresh_grid_layers()
        self._refresh_cfu_layer()

    def _sync_quads_from_layer(self):
        """Read (possibly edited) plate rectangles back from the canvas."""
        if self.plates_layer is None or self.session is None:
            return
        data = self.plates_layer.data
        for i, shape in enumerate(data):
            if i < len(self.session.plates):
                self.session.plates[i].quad = rc_rect_to_bbox_quad(np.asarray(shape))

    def current_plate(self) -> Optional[Plate]:
        if not self.session or not self.session.plates:
            return None
        return self.session.plates[self.active_idx]

    # ---------------------------------------------------------------- grid
    def on_propose_grid(self):
        plate = self.current_plate()
        if plate is None:
            return self._warn("Detect or add a plate first.")
        self._sync_quads_from_layer()
        plate.grid = gridmod.seed_grid_from_plate(plate.quad)
        plate.spots = gridmod.build_spots(plate.grid)
        self._refresh_grid_layers()
        self.set_status("Grid proposed. Drag the 4 corner handles to align, then Count.")

    def _refresh_grid_layers(self):
        plate = self.current_plate()
        if plate is None or plate.grid is None:
            self._set_layer_empty(self.grid_layer)
            self._set_layer_empty(self.corner_layer)
            return
        rects = [roi_to_rect_rc(s.roi) for s in plate.spots]
        counts = [
            "" if s.result is None else ("TNTC" if s.status is SpotStatus.TNTC else str(s.result.count))
            for s in plate.spots
        ]
        features = {"count": counts}
        text = {"string": "{count}", "size": 9, "color": "yellow", "anchor": "center"}
        if self.grid_layer is None:
            self.grid_layer = self.viewer.add_shapes(
                rects, shape_type="rectangle", name="grid",
                edge_color="cyan", face_color="transparent", edge_width=2,
                features=features, text=text,
            )
            self.grid_layer.mouse_drag_callbacks.append(self._on_grid_click)
        else:
            self.grid_layer.data = rects
            self.grid_layer.shape_type = ["rectangle"] * len(rects)
            self.grid_layer.features = features
            self.grid_layer.text = text

        self._refresh_corner_layer()

    def _refresh_corner_layer(self):
        plate = self.current_plate()
        corners_rc = xy_to_rc(plate.grid.corners)
        self._updating = True
        if self.corner_layer is None:
            self.corner_layer = self.viewer.add_points(
                corners_rc, name="grid corners", size=28,
                face_color="lime", symbol="cross",
            )
            self.corner_layer.events.data.connect(self._on_corners_moved)
        else:
            self.corner_layer.data = corners_rc
        self._updating = False

    def _on_corners_moved(self, event=None):
        if self._updating:
            return
        plate = self.current_plate()
        if plate is None or plate.grid is None:
            return
        data = self.corner_layer.data
        if len(data) != 4:
            return
        plate.grid.corners = rc_to_xy(data)
        plate.spots = gridmod.build_spots(plate.grid)  # counts reset on re-align
        self._updating = True
        rects = [roi_to_rect_rc(s.roi) for s in plate.spots]
        self.grid_layer.data = rects
        self.grid_layer.shape_type = ["rectangle"] * len(rects)
        self.grid_layer.features = {"count": [""] * len(rects)}
        self._updating = False
        self.set_status("Grid re-aligned. Re-run Count.")

    def _on_grid_click(self, layer, event):
        plate = self.current_plate()
        if plate is None:
            return
        y, x = event.position[-2], event.position[-1]
        for s in plate.spots:
            x0, y0, x1, y1 = s.roi
            if x0 <= x <= x1 and y0 <= y <= y1:
                self._focus_spot(s)
                break
        yield

    def _focus_spot(self, spot):
        x0, y0, x1, y1 = spot.roi
        self.viewer.camera.center = ((y0 + y1) / 2, (x0 + x1) / 2)
        self.viewer.camera.zoom = 350.0 / max(x1 - x0, 1)
        n = "-" if spot.result is None else spot.result.count
        self.set_status(
            f"Spot {spot.label}: count = {n}  ({spot.status.value}). "
            "Select the 'CFUs' layer to add/delete markers, then Apply manual edits."
        )

    # --------------------------------------------------------------- count
    def on_count(self):
        plate = self.current_plate()
        if plate is None or plate.grid is None:
            return self._warn("Propose a grid first.")
        method = self.method_combo.currentText()
        self.session.method = method
        count_plate(self.image, plate, method_name=method)
        self._refresh_grid_layers()
        self._refresh_cfu_layer()
        self.set_status(
            f"Counted {plate.label} with '{method}': total {plate_total(plate)}. "
            "Click cells to inspect; edit CFUs; then Apply or Export."
        )

    def _all_points_rc(self, plate) -> np.ndarray:
        pts = []
        for s in plate.spots:
            if s.result:
                pts.extend(s.result.points)
        return xy_to_rc(pts) if pts else np.empty((0, 2))

    def _refresh_cfu_layer(self):
        plate = self.current_plate()
        pts = self._all_points_rc(plate) if plate else np.empty((0, 2))
        if self.cfu_layer is None:
            self.cfu_layer = self.viewer.add_points(
                pts, name="CFUs", size=14, face_color="lime", border_color="black"
            )
        else:
            self.cfu_layer.data = pts

    def on_apply_edits(self):
        plate = self.current_plate()
        if plate is None or plate.grid is None or self.cfu_layer is None:
            return self._warn("Nothing to apply — count a plate first.")
        pts = rc_to_xy(self.cfu_layer.data)
        for s in plate.spots:
            s.result = CountResult(method="manual", points=[])
            s.status = SpotStatus.EMPTY
        for (x, y) in pts:
            for s in plate.spots:
                x0, y0, x1, y1 = s.roi
                if x0 <= x <= x1 and y0 <= y <= y1:
                    s.result.points.append((x, y))
                    break
        for s in plate.spots:
            s.result.count = len(s.result.points)
            s.status = SpotStatus.OK if s.result.count else SpotStatus.EMPTY
        self._refresh_grid_layers()
        self.set_status(f"Applied manual edits: total {plate_total(plate)}.")

    # ----------------------------------------------------------- save/load
    def on_save(self):
        if not self.session:
            return self._warn("Nothing to save.")
        default = str(default_session_path(self.session.scan.path))
        path, _ = QFileDialog.getSaveFileName(
            self, "Save session", default, "BaCounter session (*.json)"
        )
        if not path:
            return
        self._sync_quads_from_layer()
        save_session(self.session, path)
        self.session_path = path
        self.set_status(f"Saved session → {path}")

    def on_load_session(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load session", "", "BaCounter session (*.json)"
        )
        if not path:
            return
        session = load_session(path)
        status = check_image_integrity(session)
        img_path = session.scan.path
        if status != "ok":
            img_path, _ = QFileDialog.getOpenFileName(
                self, f"Image {status}; locate it", "",
                "Images (*.tif *.tiff *.png *.jpg *.jpeg)",
            )
            if not img_path:
                return self._warn("Load cancelled: image not provided.")
        li = load_image(img_path)
        self.image = li.array
        self.session = session
        self.session_path = path
        self.active_idx = 0
        self._clear_layers()
        self.img_layer = self.viewer.add_image(self.image, name="scan")
        self._refresh_plates_layer()
        self._populate_plate_combo()
        self._refresh_grid_layers()
        self._refresh_cfu_layer()
        self.viewer.reset_view()
        self.set_status(f"Loaded session {Path(path).name} ({len(session.plates)} plate(s)).")

    def on_export(self):
        if not self.session:
            return self._warn("Nothing to export.")
        path, _ = QFileDialog.getSaveFileName(
            self, "Export counts", "counts.xlsx", "Excel (*.xlsx)"
        )
        if not path:
            return
        export_session(self.session, path)
        self.set_status(f"Exported → {path}")

    # -------------------------------------------------------------- helpers
    def _warn(self, msg: str):
        self.set_status(msg)
        QMessageBox.information(self, "BaCounter", msg)

    def _set_layer_empty(self, layer):
        if layer is not None:
            layer.data = []

    def _clear_layers(self):
        for name in BACOUNTER_LAYERS:
            if name in self.viewer.layers:
                self.viewer.layers.remove(name)
        self.img_layer = self.plates_layer = self.grid_layer = None
        self.corner_layer = self.cfu_layer = None
