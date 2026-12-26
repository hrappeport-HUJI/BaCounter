# BaCounter

Automated counting of colony-forming units (CFUs) in **96-spot grid** agar plates
(rectangular OmniTray / "PlateMaster" trays plated as an 8×12 array of droplet spots).

BaCounter loads a plate image, detects each plate, registers a touching 8×12 grid of
square cells, auto-counts CFUs per spot with a **swappable counting engine**, lets you
review each well and add/delete individual colony markers, **save partial work and
resume later**, and **export per-spot counts to Excel**.

## Architecture

A headless, fully-serializable processing library (`bacounter`) with a thin napari GUI
layer (`bacounter.gui`) on top. Nothing in the pipeline assumes a fixed dpi or pixel size —
the grid is derived from the plate rectangle's geometry and colony size is estimated from
the image itself, so any raster format at any resolution works.

```
bacounter/
  io.py             # load any raster; content hash; optional dpi
  model.py          # serializable dataclasses (Session is the root)
  session.py        # save/load Session <-> .bacounter.json
  plate_detect.py   # find plate rectangles (Phase 3)
  grid.py           # register 8x12 grid from plate geometry (Phase 1)
  segment.py        # color-agnostic foreground extraction (Phase 1)
  counting/         # CountingMethod ABC + registry + engines
  export.py         # Excel output (Phase 1)
  pipeline.py       # headless end-to-end orchestration
  gui/              # napari app + dock widgets (Phase 2)
```

## Install

Use an isolated virtual environment (napari pulls in Qt and a numpy-2 stack, so
keep it out of a shared conda base):

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[gui,dev]"   # library + napari GUI + test tooling
```

Headless-only (no GUI):

```bash
.venv/bin/pip install -e ".[dev]"
```

## Running the GUI

```bash
.venv/bin/bacounter gui                                   # empty, then Load image…
.venv/bin/bacounter gui example_images/PlateMaster_tbl3_1E-6016.tif
```

Workflow in the right-hand panel:

1. **Load image.**
2. **Detect plates** (dpi-aware), then adjust or add plate rectangles.
3. **Propose the 8×12 grid.** It starts centered with the saved margin. Drag the
   centre handle to translate it or a corner handle to resize it; cells remain
   square, touching, axis-aligned, and inside the plate. Changing the margin
   percentage recenters the proposal and becomes the default for future runs.
4. **Count the active plate.** Choose a registered method and adjust its generated
   parameter controls. Click or navigate to a well to inspect its markers. Use
   *Accept result* to approve the automatic count, or edit the focused well's
   `CFUs` points and choose *Apply manual edits*.
5. **Review and export.** Previous/next controls navigate wells and plates, and the
   panel reports review progress. Save a resumable session or export to Excel.

Changing a plate or grid after counting invalidates its ROIs. BaCounter asks for
confirmation before clearing that plate's counts and review state; cancelling restores
the previous geometry. Unsaved marker edits similarly offer Apply, Discard, or Cancel
before navigation.

Headless CLI:

```bash
.venv/bin/bacounter info  <image>   # print size / dpi / hash
.venv/bin/bacounter init  <image>   # create an empty .bacounter.json session
```

## Tests

```bash
.venv/bin/pytest                         # headless suite
BACOUNTER_GUI_TEST=1 .venv/bin/pytest    # also run the GUI smoke test (needs a display)
```

## Status

Under active development. The current milestone includes dpi-based OmniTray detection,
a persistent margin-driven grid of touching square cells, constrained drag editing,
generated counting controls, focused well review with protected manual results,
multi-plate review navigation, session save/load, and Excel export. Counting accuracy
refinement awaits representative scans with manual ground-truth counts; batch counting
across every plate is also future work.
