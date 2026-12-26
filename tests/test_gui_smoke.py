"""GUI smoke test — drives the whole workflow on a synthetic plate.

Opening a napari window needs a real display, so this is opt-in: set
``BACOUNTER_GUI_TEST=1`` to run it (it is skipped by default so headless
`pytest` runs stay fast and can't segfault on a missing GL context).
"""

from __future__ import annotations

import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("BACOUNTER_GUI_TEST"),
    reason="set BACOUNTER_GUI_TEST=1 to run the GUI smoke test (needs a display)",
)

pytest.importorskip("napari")

from bacounter import N_SPOTS
from bacounter.counting.base import Param
from bacounter.grid import grid_center
from bacounter.plate_detect import expected_plate_size_px


def _synthetic_plate_png(tmp_path):
    from PIL import Image

    dpi = 100
    long_px, short_px = expected_plate_size_px(dpi)
    h, w = int(short_px * 1.7), int(long_px * 1.3)
    img = np.zeros((h, w, 3), np.uint8)
    cx, cy = w // 2, h // 2
    x0, y0 = int(cx - long_px / 2), int(cy - short_px / 2)
    x1, y1 = int(cx + long_px / 2), int(cy + short_px / 2)
    img[y0:y1, x0:x1] = 210  # bright plate
    path = tmp_path / "synthetic.png"
    im = Image.fromarray(img)
    im.save(path, dpi=(dpi, dpi))
    return path


def test_gui_full_workflow(tmp_path):
    from qtpy.QtCore import QSettings

    from bacounter.gui.app import create_app

    settings = QSettings(
        str(tmp_path / "settings.ini"), QSettings.Format.IniFormat
    )
    viewer, w = create_app(show=True, settings=settings)
    try:
        w.margin_spin.setValue(10.0)
        w.load_image(str(_synthetic_plate_png(tmp_path)))
        assert "scan" in viewer.layers

        w.on_detect()
        assert len(w.session.plates) >= 1
        assert "plates" in viewer.layers

        w.on_propose_grid()
        assert "grid" in viewer.layers
        assert len(w.grid_layer.data) == N_SPOTS
        assert w.current_plate().grid is not None
        assert len(w.control_layer.data) == 5
        spots = w.current_plate().spots
        assert spots[0].roi[2] == pytest.approx(spots[1].roi[0])
        assert spots[0].roi[3] == pytest.approx(spots[12].roi[1])
        assert spots[0].roi[2] - spots[0].roi[0] == pytest.approx(
            spots[0].roi[3] - spots[0].roi[1]
        )

        w.param_widgets["sensitivity"].setValue(1.2)
        w.on_count()
        assert "CFUs" in viewer.layers
        assert all(s.result is not None for s in w.current_plate().spots)
        assert w.session.params["sensitivity"] == pytest.approx(1.2)
        assert all(
            s.result.params["sensitivity"] == pytest.approx(1.2)
            for s in w.current_plate().spots
        )

        # Manual edits affect only the focused well and mark it reviewed.
        first, second = w.current_plate().spots[:2]
        second_before = second.model_copy(deep=True)
        cx = (first.roi[0] + first.roi[2]) / 2
        cy = (first.roi[1] + first.roi[3]) / 2
        w.cfu_layer.data = np.array([[cy, cx]], dtype=float)
        assert w._cfu_dirty
        w.on_apply_edits()
        assert first.reviewed is True
        assert first.result.method == "manual"
        assert first.result.count == 1
        assert second == second_before
        w.on_next_well()
        assert w.current_spot().label == "A2"
        w.on_accept_result()
        assert w.current_spot().reviewed is True

        # Geometry edits after counting can be cancelled or confirmed.
        old_center = grid_center(w.current_plate().grid)
        moved = np.asarray(w.control_layer.data).copy()
        moved[0, 1] += 5
        w._confirm_geometry_reset = lambda plate: False
        w.control_layer.data = moved
        assert grid_center(w.current_plate().grid) == pytest.approx(old_center)
        w._confirm_geometry_reset = lambda plate: True
        w.control_layer.data = moved
        assert grid_center(w.current_plate().grid) != pytest.approx(old_center)
        assert all(s.result is None for s in w.current_plate().spots)

        # Plate and well navigation stay synchronized.
        w.on_add_plate()
        assert w.active_idx == 1
        w.on_propose_grid()
        w.on_prev_plate()
        assert w.active_idx == 0

        # Recount and review after geometry reset so persistence covers both.
        w.on_count()
        w.focus_spot(0)
        w.on_accept_result()
        saved_center = grid_center(w.current_plate().grid)

        # save + export round-trip through the widget's model
        from bacounter.export import export_session
        from bacounter.session import load_session, save_session

        sess_path = tmp_path / "s.bacounter.json"
        save_session(w.session, sess_path)
        restored = load_session(sess_path)
        assert restored.plates[0].grid is not None
        assert grid_center(restored.plates[0].grid) == pytest.approx(saved_center)
        assert restored.plates[0].spots[0].reviewed is True
        assert restored.params["sensitivity"] == pytest.approx(1.2)

        xlsx = tmp_path / "out.xlsx"
        export_session(w.session, xlsx)
        assert xlsx.exists()
    finally:
        viewer.close()


def test_gui_preferences_and_parameter_widget_types(tmp_path):
    from qtpy.QtCore import QSettings
    from qtpy.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QSpinBox

    from bacounter.gui.app import create_app

    settings_path = str(tmp_path / "settings.ini")
    settings = QSettings(settings_path, QSettings.Format.IniFormat)
    viewer, widget = create_app(show=True, settings=settings)
    try:
        widget.margin_spin.setValue(13.5)
        settings.sync()
        assert isinstance(widget.param_widgets["sensitivity"], QDoubleSpinBox)
        assert isinstance(widget.param_widgets["min_distance"], QSpinBox)
        bool_widget = widget._make_param_widget(
            Param("enabled", "Enabled", "bool", True), True
        )
        choice_widget = widget._make_param_widget(
            Param("mode", "Mode", "choice", 2, choices=[1, 2, 3]), 2
        )
        assert isinstance(bool_widget, QCheckBox)
        assert isinstance(choice_widget, QComboBox)
        assert choice_widget.currentData() == 2
    finally:
        viewer.close()

    settings2 = QSettings(settings_path, QSettings.Format.IniFormat)
    viewer2, widget2 = create_app(show=True, settings=settings2)
    try:
        assert widget2.margin_spin.value() == pytest.approx(13.5)
    finally:
        viewer2.close()
