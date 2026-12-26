"""BaCounter control panel and napari-layer orchestration.

The GUI keeps geometry and review state in the serializable model. Napari uses
``(row, col)`` coordinates while the model uses ``(x, y)``, so conversion is
kept at this boundary.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from qtpy.QtCore import QSettings
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

import bacounter.counting  # noqa: F401  ensure engines are registered
from bacounter import grid as gridmod
from bacounter.counting import available_methods, get_method
from bacounter.export import export_session
from bacounter.io import load_image
from bacounter.model import CountResult, Plate, Scan, Session, Spot, SpotStatus
from bacounter.pipeline import count_plate, plate_total
from bacounter.plate_detect import _axis_aligned_quad, detect_plates, expected_plate_size_px
from bacounter.session import (
    check_image_integrity,
    default_session_path,
    load_session,
    new_session,
    save_session,
)

BACOUNTER_LAYERS = (
    "scan",
    "plates",
    "grid",
    "grid controls",
    "grid corners",  # remove layers created by iteration 1
    "CFUs",
)
SETTINGS_ORGANIZATION = "HUJI"
SETTINGS_APPLICATION = "BaCounter"
GRID_MARGIN_KEY = "grid/margin_percent"


# --- coordinate helpers: model (x, y) <-> napari (row, col) -----------------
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
    """A napari rectangle's vertices -> axis-aligned model quad."""
    ys = shape_rc[:, 0]
    xs = shape_rc[:, 1]
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


class BaCounterWidget(QWidget):
    def __init__(self, viewer, settings: Optional[QSettings] = None):
        super().__init__()
        self.viewer = viewer
        self.settings = settings or QSettings(
            SETTINGS_ORGANIZATION, SETTINGS_APPLICATION
        )
        self.image: Optional[np.ndarray] = None
        self.session: Optional[Session] = None
        self.active_idx = 0
        self.focused_spot_idx: Optional[int] = None
        self.session_path: Optional[str] = None
        self._updating = False
        self._cfu_dirty = False
        self._cfu_baseline = np.empty((0, 2), dtype=float)
        self._last_handles_xy: Optional[np.ndarray] = None
        self._method_values: dict[str, dict] = {
            name: get_method(name).default_params() for name in available_methods()
        }
        self.param_widgets: dict[str, QWidget] = {}

        self.img_layer = None
        self.plates_layer = None
        self.grid_layer = None
        self.control_layer = None
        self.cfu_layer = None

        self._build_ui()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        layout = QVBoxLayout()
        self.setLayout(layout)

        g_load = QGroupBox("1. Image")
        load_layout = QVBoxLayout()
        self.btn_load = QPushButton("Load image…")
        self.btn_load.clicked.connect(self.on_load_image)
        load_layout.addWidget(self.btn_load)
        g_load.setLayout(load_layout)
        layout.addWidget(g_load)

        g_plate = QGroupBox("2. Plates")
        plate_form = QFormLayout()
        self.dpi_spin = QDoubleSpinBox()
        self.dpi_spin.setRange(0, 5000)
        self.dpi_spin.setValue(600)
        self.dpi_spin.setSuffix(" dpi")
        plate_form.addRow("Resolution", self.dpi_spin)
        self.btn_detect = QPushButton("Detect plates")
        self.btn_detect.clicked.connect(self.on_detect)
        self.btn_add_plate = QPushButton("Add plate")
        self.btn_add_plate.clicked.connect(self.on_add_plate)
        plate_buttons = QHBoxLayout()
        plate_buttons.addWidget(self.btn_detect)
        plate_buttons.addWidget(self.btn_add_plate)
        plate_form.addRow(plate_buttons)
        self.plate_combo = QComboBox()
        self.plate_combo.currentIndexChanged.connect(self.on_plate_selected)
        plate_form.addRow("Active plate", self.plate_combo)
        plate_nav = QHBoxLayout()
        self.btn_prev_plate = QPushButton("← Plate")
        self.btn_prev_plate.clicked.connect(self.on_prev_plate)
        self.btn_next_plate = QPushButton("Plate →")
        self.btn_next_plate.clicked.connect(self.on_next_plate)
        plate_nav.addWidget(self.btn_prev_plate)
        plate_nav.addWidget(self.btn_next_plate)
        plate_form.addRow(plate_nav)
        g_plate.setLayout(plate_form)
        layout.addWidget(g_plate)

        g_grid = QGroupBox("3. Grid")
        grid_form = QFormLayout()
        self.margin_spin = QDoubleSpinBox()
        self.margin_spin.setRange(0.0, 40.0)
        self.margin_spin.setDecimals(1)
        self.margin_spin.setSingleStep(0.5)
        self.margin_spin.setSuffix(" %")
        saved_margin = self.settings.value(
            GRID_MARGIN_KEY, gridmod.DEFAULT_MARGIN_FRAC * 100.0, type=float
        )
        if not 0.0 <= saved_margin <= 40.0:
            saved_margin = gridmod.DEFAULT_MARGIN_FRAC * 100.0
        self.margin_spin.setValue(saved_margin)
        self.margin_spin.valueChanged.connect(self.on_margin_changed)
        grid_form.addRow("Grid margin", self.margin_spin)
        grid_buttons = QHBoxLayout()
        self.btn_grid = QPushButton("Propose 8×12 grid")
        self.btn_grid.clicked.connect(self.on_propose_grid)
        self.btn_recenter = QPushButton("Recenter")
        self.btn_recenter.clicked.connect(self.on_recenter_grid)
        grid_buttons.addWidget(self.btn_grid)
        grid_buttons.addWidget(self.btn_recenter)
        grid_form.addRow(grid_buttons)
        grid_form.addRow(QLabel("Drag the centre handle to move; corners resize."))
        g_grid.setLayout(grid_form)
        layout.addWidget(g_grid)

        g_count = QGroupBox("4. Count / Review")
        count_layout = QVBoxLayout()
        method_form = QFormLayout()
        self.method_combo = QComboBox()
        self.method_combo.addItems(available_methods())
        self.method_combo.currentTextChanged.connect(self._on_method_changed)
        method_form.addRow("Method", self.method_combo)
        self.param_form = QFormLayout()
        method_form.addRow(self.param_form)
        count_layout.addLayout(method_form)
        self.btn_count = QPushButton("Count active plate")
        self.btn_count.clicked.connect(self.on_count)
        count_layout.addWidget(self.btn_count)

        well_nav = QHBoxLayout()
        self.btn_prev_well = QPushButton("← Well")
        self.btn_prev_well.clicked.connect(self.on_prev_well)
        self.well_label = QLabel("No well selected")
        self.btn_next_well = QPushButton("Well →")
        self.btn_next_well.clicked.connect(self.on_next_well)
        well_nav.addWidget(self.btn_prev_well)
        well_nav.addWidget(self.well_label)
        well_nav.addWidget(self.btn_next_well)
        count_layout.addLayout(well_nav)

        review_buttons = QHBoxLayout()
        self.btn_accept = QPushButton("Accept result")
        self.btn_accept.clicked.connect(self.on_accept_result)
        self.btn_apply = QPushButton("Apply manual edits")
        self.btn_apply.clicked.connect(self.on_apply_edits)
        review_buttons.addWidget(self.btn_accept)
        review_buttons.addWidget(self.btn_apply)
        count_layout.addLayout(review_buttons)
        self.reviewed_check = QCheckBox("Reviewed")
        self.reviewed_check.toggled.connect(self.on_reviewed_toggled)
        count_layout.addWidget(self.reviewed_check)
        count_layout.addWidget(
            QLabel("Select a well, then add/delete points on the 'CFUs' layer.")
        )
        self.progress_label = QLabel("Reviewed 0/0")
        count_layout.addWidget(self.progress_label)
        g_count.setLayout(count_layout)
        layout.addWidget(g_count)

        g_io = QGroupBox("5. Save / Export")
        io_layout = QVBoxLayout()
        io_buttons = QHBoxLayout()
        self.btn_save = QPushButton("Save session")
        self.btn_save.clicked.connect(self.on_save)
        self.btn_load_sess = QPushButton("Load session")
        self.btn_load_sess.clicked.connect(self.on_load_session)
        io_buttons.addWidget(self.btn_save)
        io_buttons.addWidget(self.btn_load_sess)
        io_layout.addLayout(io_buttons)
        self.btn_export = QPushButton("Export to Excel…")
        self.btn_export.clicked.connect(self.on_export)
        io_layout.addWidget(self.btn_export)
        g_io.setLayout(io_layout)
        layout.addWidget(g_io)

        self.status = QLabel("Load an image to begin.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addStretch()
        self._on_method_changed(self.method_combo.currentText())
        self._update_review_ui()

    def set_status(self, msg: str):
        self.status.setText(msg)

    # --------------------------------------------------------- method params
    def _clear_param_form(self):
        while self.param_form.count():
            item = self.param_form.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.param_widgets.clear()

    def _make_param_widget(self, param, value):
        if param.kind == "int":
            widget = QSpinBox()
            widget.setRange(
                int(param.min) if param.min is not None else -2_000_000_000,
                int(param.max) if param.max is not None else 2_000_000_000,
            )
            if param.step is not None:
                widget.setSingleStep(max(1, int(param.step)))
            widget.setValue(int(value))
            signal = widget.valueChanged
        elif param.kind == "float":
            widget = QDoubleSpinBox()
            widget.setDecimals(4)
            widget.setRange(
                float(param.min) if param.min is not None else -1e9,
                float(param.max) if param.max is not None else 1e9,
            )
            if param.step is not None:
                widget.setSingleStep(float(param.step))
            widget.setValue(float(value))
            signal = widget.valueChanged
        elif param.kind == "bool":
            widget = QCheckBox()
            widget.setChecked(bool(value))
            signal = widget.toggled
        elif param.kind == "choice":
            widget = QComboBox()
            for choice in param.choices or []:
                widget.addItem(str(choice), choice)
            selected = widget.findText(str(value))
            widget.setCurrentIndex(max(selected, 0))
            widget.currentIndexChanged.connect(
                lambda index, name=param.name, combo=widget: self._on_param_changed(
                    name, combo.itemData(index)
                )
            )
            return widget
        else:
            raise ValueError(f"Unsupported parameter kind: {param.kind!r}")
        widget.setToolTip(param.help)
        signal.connect(
            lambda new_value, name=param.name: self._on_param_changed(
                name, new_value
            )
        )
        return widget

    def _on_method_changed(self, name: str):
        if not name:
            return
        method = get_method(name)
        values = self._method_values.setdefault(name, method.default_params())
        self._clear_param_form()
        for param in method.parameter_schema():
            widget = self._make_param_widget(param, values.get(param.name, param.default))
            self.param_widgets[param.name] = widget
            self.param_form.addRow(param.label, widget)
        if self.session is not None:
            self.session.method = name
            self.session.params = dict(values)

    def _on_param_changed(self, name: str, value):
        method_name = self.method_combo.currentText()
        self._method_values.setdefault(method_name, {})[name] = value
        if self.session is not None:
            self.session.method = method_name
            self.session.params = dict(self._method_values[method_name])

    # -------------------------------------------------------------- loading
    def on_load_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Load plate image", "", "Images (*.tif *.tiff *.png *.jpg *.jpeg)"
        )
        if path:
            self.load_image(path)

    def load_image(self, path: str):
        if not self._resolve_dirty_changes():
            return
        li = load_image(path)
        self.image = li.array
        self.session = new_session(
            Scan(
                path=li.path,
                sha256=li.sha256,
                width=li.width,
                height=li.height,
                dpi=li.dpi,
            )
        )
        self.session.params = dict(
            self._method_values[self.method_combo.currentText()]
        )
        self.active_idx = 0
        self.focused_spot_idx = None
        if li.dpi:
            self.dpi_spin.setValue(li.dpi)
        self._clear_layers()
        self.img_layer = self.viewer.add_image(self.image, name="scan")
        self.viewer.reset_view()
        self._update_review_ui()
        self.set_status(
            f"Loaded {Path(path).name} ({li.width}×{li.height}, "
            f"dpi={li.dpi or 'unknown'}). Now detect plates."
        )

    # -------------------------------------------------------------- plates
    def _current_dpi(self) -> Optional[float]:
        value = self.dpi_spin.value()
        return value if value > 0 else None

    def _default_plate(self, plate_id: int) -> Plate:
        h, w = self.image.shape[:2]
        dpi = self._current_dpi()
        if dpi:
            long_px, short_px = expected_plate_size_px(dpi)
        else:
            long_px, short_px = w * 0.6, h * 0.4
        return Plate(
            id=plate_id,
            label=f"plate-{plate_id}",
            quad=_axis_aligned_quad(w / 2, h / 2, long_px, short_px),
        )

    def on_detect(self):
        if self.image is None:
            return self._warn("Load an image first.")
        if not self._resolve_dirty_changes():
            return
        plates = detect_plates(self.image, dpi=self._current_dpi())
        if not plates:
            plates = [self._default_plate(1)]
            message = "No plates auto-found; added one — drag it into place."
        else:
            message = (
                f"Detected {len(plates)} plate(s). Adjust rectangles, then propose grids."
            )
        self.session.plates = plates
        self.active_idx = 0
        self.focused_spot_idx = None
        self._refresh_plates_layer()
        self._populate_plate_combo()
        self._refresh_grid_layers()
        self._refresh_cfu_layer()
        self._update_review_ui()
        self.set_status(message)

    def on_add_plate(self):
        if self.image is None:
            return self._warn("Load an image first.")
        if not self._resolve_dirty_changes():
            return
        self._sync_quads_from_layer()
        new_id = len(self.session.plates) + 1
        self.session.plates.append(self._default_plate(new_id))
        self.active_idx = len(self.session.plates) - 1
        self.focused_spot_idx = None
        self._refresh_plates_layer()
        self._populate_plate_combo()
        self._refresh_grid_layers()
        self._update_review_ui()
        self.set_status("Added a plate — drag it into place, then propose a grid.")

    def _refresh_plates_layer(self):
        rects = [quad_to_rc(plate.quad) for plate in self.session.plates]
        self._updating = True
        if self.plates_layer is None:
            self.plates_layer = self.viewer.add_shapes(
                rects,
                shape_type="rectangle",
                name="plates",
                edge_color="red",
                face_color="transparent",
                edge_width=6,
            )
            self.plates_layer.mouse_drag_callbacks.append(self._on_plate_drag)
        else:
            self.plates_layer.data = rects
            self.plates_layer.shape_type = ["rectangle"] * len(rects)
        self._updating = False

    def _on_plate_drag(self, layer, event):
        before = [list(plate.quad) for plate in self.session.plates]
        yield
        while event.type == "mouse_move":
            yield
        if self._updating:
            return
        for index, shape in enumerate(layer.data):
            if index >= len(before):
                break
            proposed = rc_rect_to_bbox_quad(np.asarray(shape))
            if not np.allclose(proposed, before[index]):
                self._apply_plate_quad(index, proposed, before[index])

    def _apply_plate_quad(self, index, proposed, previous=None) -> bool:
        plate = self.session.plates[index]
        previous = previous or list(plate.quad)
        if plate.grid is not None and not self._confirm_geometry_reset(plate):
            plate.quad = previous
            self._refresh_plates_layer()
            return False
        plate.quad = [tuple(point) for point in proposed]
        if plate.grid is not None:
            plate.grid = gridmod.seed_grid_from_plate(
                plate.quad, margin_frac=self.margin_spin.value() / 100.0
            )
            plate.spots = gridmod.build_spots(plate.grid)
            if index == self.active_idx:
                self.focused_spot_idx = None
                self._refresh_grid_layers()
                self._refresh_cfu_layer()
        self._update_review_ui()
        return True

    def _populate_plate_combo(self):
        self._updating = True
        self.plate_combo.clear()
        self.plate_combo.addItems([plate.label for plate in self.session.plates])
        self.plate_combo.setCurrentIndex(self.active_idx)
        self._updating = False

    def on_plate_selected(self, index: int):
        if self._updating or index < 0 or index == self.active_idx:
            return
        if not self._resolve_dirty_changes():
            self._updating = True
            self.plate_combo.setCurrentIndex(self.active_idx)
            self._updating = False
            return
        self.active_idx = index
        self.focused_spot_idx = None
        self._refresh_grid_layers()
        self._refresh_cfu_layer()
        self._update_review_ui()

    def on_prev_plate(self):
        if self.session and self.active_idx > 0:
            self.plate_combo.setCurrentIndex(self.active_idx - 1)

    def on_next_plate(self):
        if self.session and self.active_idx + 1 < len(self.session.plates):
            self.plate_combo.setCurrentIndex(self.active_idx + 1)

    def _sync_quads_from_layer(self):
        if self.plates_layer is None or self.session is None:
            return
        for index, shape in enumerate(self.plates_layer.data):
            if index < len(self.session.plates):
                self.session.plates[index].quad = rc_rect_to_bbox_quad(
                    np.asarray(shape)
                )

    def current_plate(self) -> Optional[Plate]:
        if not self.session or not self.session.plates:
            return None
        return self.session.plates[self.active_idx]

    def current_spot(self) -> Optional[Spot]:
        plate = self.current_plate()
        if (
            plate is None
            or self.focused_spot_idx is None
            or not 0 <= self.focused_spot_idx < len(plate.spots)
        ):
            return None
        return plate.spots[self.focused_spot_idx]

    # ---------------------------------------------------------------- grid
    def on_propose_grid(self):
        plate = self.current_plate()
        if plate is None:
            return self._warn("Detect or add a plate first.")
        self._sync_quads_from_layer()
        if plate.grid is not None and not self._confirm_geometry_reset(plate):
            return
        plate.grid = gridmod.seed_grid_from_plate(
            plate.quad, margin_frac=self.margin_spin.value() / 100.0
        )
        plate.spots = gridmod.build_spots(plate.grid)
        self.focused_spot_idx = None
        self._refresh_grid_layers()
        self._refresh_cfu_layer()
        self._update_review_ui()
        self.set_status(
            "Grid proposed. Drag the centre to move or a corner to resize, then count."
        )

    def on_recenter_grid(self):
        plate = self.current_plate()
        if plate is None:
            return self._warn("Detect or add a plate first.")
        if plate.grid is not None and not self._confirm_geometry_reset(plate):
            return
        plate.grid = gridmod.seed_grid_from_plate(
            plate.quad, margin_frac=self.margin_spin.value() / 100.0
        )
        plate.spots = gridmod.build_spots(plate.grid)
        self.focused_spot_idx = None
        self._refresh_grid_layers()
        self._refresh_cfu_layer()
        self._update_review_ui()
        self.set_status("Grid recentered using the saved margin.")

    def on_margin_changed(self, value: float):
        if self._updating:
            return
        plate = self.current_plate()
        if plate is not None and plate.grid is not None:
            previous = gridmod.effective_margin_frac(plate.grid, plate.quad) * 100.0
            if not self._confirm_geometry_reset(plate):
                self._updating = True
                self.margin_spin.setValue(previous)
                self._updating = False
                return
            plate.grid = gridmod.seed_grid_from_plate(
                plate.quad, margin_frac=value / 100.0
            )
            plate.spots = gridmod.build_spots(plate.grid)
            self.focused_spot_idx = None
            self._refresh_grid_layers()
            self._refresh_cfu_layer()
            self._update_review_ui()
        self.settings.setValue(GRID_MARGIN_KEY, value)

    def _refresh_grid_layers(self):
        plate = self.current_plate()
        if plate is None or plate.grid is None:
            self._set_layer_empty(self.grid_layer)
            self._set_layer_empty(self.control_layer)
            self._last_handles_xy = None
            return
        rects = [roi_to_rect_rc(spot.roi) for spot in plate.spots]
        counts = [
            ""
            if spot.result is None
            else (
                "TNTC"
                if spot.status is SpotStatus.TNTC
                else "NA"
                if spot.status is SpotStatus.UNREADABLE
                else str(spot.result.count)
            )
            for spot in plate.spots
        ]
        features = {"count": counts}
        text = {"string": "{count}", "size": 9, "color": "yellow", "anchor": "center"}
        self._updating = True
        if self.grid_layer is None:
            self.grid_layer = self.viewer.add_shapes(
                rects,
                shape_type="rectangle",
                name="grid",
                edge_color="cyan",
                face_color="transparent",
                edge_width=2,
                features=features,
                text=text,
            )
            self.grid_layer.editable = False
            self.grid_layer.mouse_drag_callbacks.append(self._on_grid_click)
        else:
            self.grid_layer.data = rects
            self.grid_layer.shape_type = ["rectangle"] * len(rects)
            self.grid_layer.features = features
            self.grid_layer.text = text
        self._updating = False
        self._refresh_control_layer()

    def _refresh_control_layer(self):
        plate = self.current_plate()
        handles = gridmod.grid_handle_points(plate.grid)
        self._last_handles_xy = np.asarray(handles, dtype=float)
        handles_rc = xy_to_rc(handles)
        self._updating = True
        if self.control_layer is None:
            self.control_layer = self.viewer.add_points(
                handles_rc,
                name="grid controls",
                size=26,
                face_color="lime",
                border_color="black",
                symbol="square",
            )
            self.control_layer.events.data.connect(self._on_handles_moved)
        else:
            self.control_layer.data = handles_rc
        self.control_layer.editable = True
        self.control_layer.mode = "select"
        self._updating = False

    def _on_handles_moved(self, event=None):
        if self._updating or self._last_handles_xy is None:
            return
        plate = self.current_plate()
        if plate is None or plate.grid is None:
            return
        handles = np.asarray(rc_to_xy(self.control_layer.data), dtype=float)
        if handles.shape != (5, 2):
            self._refresh_control_layer()
            return
        changed = np.linalg.norm(handles - self._last_handles_xy, axis=1)
        index = int(np.argmax(changed))
        if changed[index] < 1e-9:
            return
        if not self._confirm_geometry_reset(plate):
            self._refresh_control_layer()
            return
        if index == 0:
            new_grid = gridmod.translate_grid(
                plate.grid, tuple(handles[0]), plate.quad
            )
            persist_margin = False
        else:
            new_grid = gridmod.resize_grid_to_handle(
                plate.grid, tuple(handles[index]), plate.quad
            )
            persist_margin = True
        plate.grid = new_grid
        plate.spots = gridmod.build_spots(new_grid)
        self.focused_spot_idx = None
        if persist_margin:
            margin = gridmod.effective_margin_frac(new_grid, plate.quad) * 100.0
            self._updating = True
            self.margin_spin.setValue(margin)
            self._updating = False
            self.settings.setValue(GRID_MARGIN_KEY, margin)
        self._refresh_grid_layers()
        self._refresh_cfu_layer()
        self._update_review_ui()
        self.set_status("Grid geometry updated. Count the plate when aligned.")

    def _on_grid_click(self, layer, event):
        plate = self.current_plate()
        if plate is not None:
            y, x = event.position[-2], event.position[-1]
            for index, spot in enumerate(plate.spots):
                x0, y0, x1, y1 = spot.roi
                if x0 <= x <= x1 and y0 <= y <= y1:
                    self.focus_spot(index)
                    break
        yield

    def _confirm_geometry_reset(self, plate: Plate) -> bool:
        if not any(spot.result is not None for spot in plate.spots):
            return True
        answer = QMessageBox.question(
            self,
            "Reset plate results?",
            "Changing plate or grid geometry invalidates this plate's counts and "
            "review state. Clear them and continue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes

    # ---------------------------------------------------------- count/review
    def on_count(self):
        plate = self.current_plate()
        if plate is None or plate.grid is None:
            return self._warn("Propose a grid first.")
        if not self._resolve_dirty_changes():
            return
        method = self.method_combo.currentText()
        params = dict(self._method_values[method])
        self.session.method = method
        self.session.params = params
        count_plate(
            self.image, plate, method_name=method, params=params
        )
        self._refresh_grid_layers()
        if plate.spots and self.focused_spot_idx is None:
            self.focused_spot_idx = 0
        self._refresh_cfu_layer()
        self._update_review_ui()
        self.set_status(
            f"Counted {plate.label} with '{method}': total {plate_total(plate)}."
        )

    def focus_spot(self, index: int) -> bool:
        plate = self.current_plate()
        if plate is None or not 0 <= index < len(plate.spots):
            return False
        if index != self.focused_spot_idx and not self._resolve_dirty_changes():
            return False
        self.focused_spot_idx = index
        spot = plate.spots[index]
        self._refresh_cfu_layer()
        self._update_review_ui()
        x0, y0, x1, y1 = spot.roi
        self.viewer.camera.center = ((y0 + y1) / 2.0, (x0 + x1) / 2.0)
        self.viewer.camera.zoom = 350.0 / max(x1 - x0, 1.0)
        count = "-" if spot.result is None else spot.result.count
        self.set_status(
            f"Spot {spot.label}: count={count}, status={spot.status.value}. "
            "Accept it or edit CFU points and apply."
        )
        return True

    # Backwards-compatible name used by iteration-1 callers.
    def _focus_spot(self, spot):
        plate = self.current_plate()
        if plate is not None and spot in plate.spots:
            return self.focus_spot(plate.spots.index(spot))
        return False

    def on_prev_well(self):
        if self.focused_spot_idx is None:
            if self.current_plate() and self.current_plate().spots:
                self.focus_spot(0)
        elif self.focused_spot_idx > 0:
            self.focus_spot(self.focused_spot_idx - 1)

    def on_next_well(self):
        plate = self.current_plate()
        if plate is None or not plate.spots:
            return
        if self.focused_spot_idx is None:
            self.focus_spot(0)
        elif self.focused_spot_idx + 1 < len(plate.spots):
            self.focus_spot(self.focused_spot_idx + 1)

    def _refresh_cfu_layer(self):
        spot = self.current_spot()
        points = (
            xy_to_rc(spot.result.points)
            if spot is not None and spot.result is not None and spot.result.points
            else np.empty((0, 2), dtype=float)
        )
        self._updating = True
        if self.cfu_layer is None:
            self.cfu_layer = self.viewer.add_points(
                points,
                name="CFUs",
                size=14,
                face_color="lime",
                border_color="black",
            )
            self.cfu_layer.events.data.connect(self._on_cfu_data_changed)
        else:
            self.cfu_layer.data = points
        self._cfu_baseline = np.asarray(points, dtype=float).copy()
        self._cfu_dirty = False
        self._updating = False

    def _on_cfu_data_changed(self, event=None):
        if self._updating:
            return
        current = np.asarray(self.cfu_layer.data, dtype=float).reshape(-1, 2)
        self._cfu_dirty = not (
            current.shape == self._cfu_baseline.shape
            and np.allclose(current, self._cfu_baseline)
        )

    def on_apply_edits(self):
        spot = self.current_spot()
        if spot is None or self.cfu_layer is None:
            return self._warn("Select a well before applying manual edits.")
        x0, y0, x1, y1 = spot.roi
        points = [
            (x, y)
            for x, y in rc_to_xy(self.cfu_layer.data)
            if x0 <= x <= x1 and y0 <= y <= y1
        ]
        spot.result = CountResult(
            points=points,
            count=len(points),
            method="manual",
            flags=["empty"] if not points else [],
        )
        spot.status = SpotStatus.OK if points else SpotStatus.EMPTY
        spot.reviewed = True
        self._refresh_grid_layers()
        self._refresh_cfu_layer()
        self._update_review_ui()
        self.set_status(f"Applied manual count for {spot.label}: {len(points)}.")

    def on_accept_result(self):
        spot = self.current_spot()
        if spot is None or spot.result is None:
            return self._warn("Select a counted well first.")
        if self._cfu_dirty:
            return self._warn("Apply or discard marker edits before accepting.")
        spot.reviewed = True
        self._update_review_ui()
        self.set_status(f"Accepted {spot.label}: {spot.result.count}.")

    def on_reviewed_toggled(self, checked: bool):
        if self._updating:
            return
        spot = self.current_spot()
        if spot is None:
            return
        if checked and spot.result is None:
            self._updating = True
            self.reviewed_check.setChecked(False)
            self._updating = False
            return self._warn("Count this well before marking it reviewed.")
        spot.reviewed = checked
        self._update_review_ui()

    def _ask_dirty_action(self) -> str:
        box = QMessageBox(self)
        box.setWindowTitle("Unsaved marker edits")
        box.setText("Apply marker edits before leaving this well?")
        apply_button = box.addButton("Apply", QMessageBox.ButtonRole.AcceptRole)
        discard_button = box.addButton("Discard", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        clicked = box.clickedButton()
        if clicked is apply_button:
            return "apply"
        if clicked is discard_button:
            return "discard"
        return "cancel"

    def _resolve_dirty_changes(self) -> bool:
        if not self._cfu_dirty:
            return True
        action = self._ask_dirty_action()
        if action == "apply":
            self.on_apply_edits()
            return True
        if action == "discard":
            self._refresh_cfu_layer()
            return True
        return False

    def _update_review_ui(self):
        plate = self.current_plate()
        spot = self.current_spot()
        n_plates = len(self.session.plates) if self.session else 0
        has_plate = plate is not None
        n_spots = len(plate.spots) if plate else 0
        reviewed = sum(item.reviewed for item in plate.spots) if plate else 0
        complete_plates = (
            sum(bool(p.spots) and all(s.reviewed for s in p.spots) for p in self.session.plates)
            if self.session
            else 0
        )
        self.progress_label.setText(
            f"Plate {self.active_idx + 1 if has_plate else 0}/{n_plates}: "
            f"reviewed {reviewed}/{n_spots} · complete plates {complete_plates}/{n_plates}"
        )
        self.well_label.setText(spot.label if spot else "No well selected")
        self._updating = True
        self.reviewed_check.setChecked(bool(spot and spot.reviewed))
        self._updating = False
        self.reviewed_check.setEnabled(spot is not None)
        self.btn_accept.setEnabled(bool(spot and spot.result is not None))
        self.btn_apply.setEnabled(spot is not None)
        self.btn_prev_well.setEnabled(
            bool(spot and self.focused_spot_idx is not None and self.focused_spot_idx > 0)
        )
        self.btn_next_well.setEnabled(
            bool(
                n_spots
                and (
                    self.focused_spot_idx is None
                    or self.focused_spot_idx + 1 < n_spots
                )
            )
        )
        self.btn_prev_plate.setEnabled(has_plate and self.active_idx > 0)
        self.btn_next_plate.setEnabled(
            has_plate and self.active_idx + 1 < n_plates
        )

    # ----------------------------------------------------------- save/load
    def on_save(self):
        if not self.session:
            return self._warn("Nothing to save.")
        if not self._resolve_dirty_changes():
            return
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
        if not self._resolve_dirty_changes():
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Load session", "", "BaCounter session (*.json)"
        )
        if not path:
            return
        session = load_session(path)
        status = check_image_integrity(session)
        image_path = session.scan.path
        if status != "ok":
            image_path, _ = QFileDialog.getOpenFileName(
                self,
                f"Image {status}; locate it",
                "",
                "Images (*.tif *.tiff *.png *.jpg *.jpeg)",
            )
            if not image_path:
                return self._warn("Load cancelled: image not provided.")
        loaded = load_image(image_path)
        self.image = loaded.array
        self.session = session
        self.session_path = path
        self.active_idx = 0
        self.focused_spot_idx = None
        if session.method in available_methods():
            merged = get_method(session.method).default_params()
            merged.update(session.params)
            self._method_values[session.method] = merged
            self.method_combo.setCurrentText(session.method)
            self._on_method_changed(session.method)
        self._clear_layers()
        self.img_layer = self.viewer.add_image(self.image, name="scan")
        self._refresh_plates_layer()
        self._populate_plate_combo()
        self._refresh_grid_layers()
        self._refresh_cfu_layer()
        self._update_review_ui()
        self.viewer.reset_view()
        self.set_status(
            f"Loaded session {Path(path).name} ({len(session.plates)} plate(s))."
        )

    def on_export(self):
        if not self.session:
            return self._warn("Nothing to export.")
        if not self._resolve_dirty_changes():
            return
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
            self._updating = True
            layer.data = []
            self._updating = False

    def _clear_layers(self):
        for name in BACOUNTER_LAYERS:
            if name in self.viewer.layers:
                self.viewer.layers.remove(name)
        self.img_layer = None
        self.plates_layer = None
        self.grid_layer = None
        self.control_layer = None
        self.cfu_layer = None
        self._last_handles_xy = None
        self._cfu_dirty = False
