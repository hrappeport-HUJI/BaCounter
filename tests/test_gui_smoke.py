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
    from bacounter.gui.app import create_app

    viewer, w = create_app(show=True)
    try:
        w.load_image(str(_synthetic_plate_png(tmp_path)))
        assert "scan" in viewer.layers

        w.on_detect()
        assert len(w.session.plates) >= 1
        assert "plates" in viewer.layers

        w.on_propose_grid()
        assert "grid" in viewer.layers
        assert len(w.grid_layer.data) == N_SPOTS
        assert w.current_plate().grid is not None

        w.on_count()
        assert "CFUs" in viewer.layers
        assert all(s.result is not None for s in w.current_plate().spots)

        # save + export round-trip through the widget's model
        from bacounter.export import export_session
        from bacounter.session import load_session, save_session

        sess_path = tmp_path / "s.bacounter.json"
        save_session(w.session, sess_path)
        assert load_session(sess_path).plates[0].grid is not None

        xlsx = tmp_path / "out.xlsx"
        export_session(w.session, xlsx)
        assert xlsx.exists()
    finally:
        viewer.close()
