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

```bash
pip install -e .            # headless library + CLI
pip install -e ".[gui]"     # + napari GUI
pip install -e ".[dev]"     # + test tooling
```

## Status

Under active development. See `docs`/the project plan for the phased roadmap.
Current: Phase 0 (data model, counting registry, IO, session persistence).
