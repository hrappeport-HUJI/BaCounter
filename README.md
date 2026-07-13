# BaCounter

Automated counting of colony-forming units (CFUs) in **96-spot grid** agar plates
(rectangular OmniTray / "PlateMaster" trays plated as an 8×12 array of droplet spots).

BaCounter loads a plate image, detects each plate, registers the 8×12 grid, auto-counts
CFUs per spot with a **swappable counting engine**, lets you drill into any square to
inspect and add/delete individual colony markers, **save partial work and resume later**,
and **export per-spot counts to Excel**.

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

Workflow in the right-hand panel: **1. Load image → 2. Detect plates
(dpi-aware; adjust/add rectangles) → 3. Propose 8×12 grid (drag the 4 corner
handles to align) → 4. Count (pick a method; click any cell to zoom in and
add/delete markers on the `CFUs` layer, then *Apply manual edits*) →
5. Save session / Export to Excel.**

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

Under active development. **Iteration 1 delivered:** working napari GUI — dpi-based
plate detection using the standard SBS OmniTray footprint, proposed 8×12 grid with
draggable corners, a (swappable) watershed counting engine, click-a-cell drill-in
with add/delete CFU markers, session save/load, and Excel export. Counting accuracy
refinement and multi-plate review polish come next.
