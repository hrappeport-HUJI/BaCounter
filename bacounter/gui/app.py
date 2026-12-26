"""napari application entry points."""

from __future__ import annotations

from typing import Optional


def create_app(image_path: Optional[str] = None, show: bool = True, settings=None):
    """Build a napari viewer with the BaCounter dock widget.

    Returns ``(viewer, widget)`` without starting the Qt event loop, so it can
    be driven programmatically (tests, screenshots). ``settings`` optionally
    injects a ``QSettings`` instance for isolated preference testing. Use
    :func:`run_gui` for an interactive session.
    """
    import napari

    from .controller import BaCounterWidget

    viewer = napari.Viewer(title="BaCounter", show=show)
    widget = BaCounterWidget(viewer, settings=settings)
    viewer.window.add_dock_widget(widget, area="right", name="BaCounter")
    if image_path:
        widget.load_image(image_path)
    return viewer, widget


def run_gui(image_path: Optional[str] = None):
    """Launch the interactive GUI (blocks until the window closes)."""
    import napari

    viewer, _ = create_app(image_path=image_path, show=True)
    napari.run()
    return viewer
