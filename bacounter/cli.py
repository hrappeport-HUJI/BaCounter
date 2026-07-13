"""Command-line entry point (headless).

For now this is a thin stub that loads an image and prints its properties. It
grows into a batch runner (detect -> grid -> count -> export) in later phases.
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional

from bacounter import __version__
from bacounter.io import load_image
from bacounter.session import default_session_path, new_session, save_session
from bacounter.model import Scan


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="bacounter", description=__doc__)
    parser.add_argument("--version", action="version", version=f"bacounter {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Load an image and print its properties.")
    p_info.add_argument("image")

    p_init = sub.add_parser("init", help="Create an empty session for an image.")
    p_init.add_argument("image")
    p_init.add_argument("-o", "--output", default=None, help="Session output path.")

    p_gui = sub.add_parser("gui", help="Launch the napari GUI.")
    p_gui.add_argument("image", nargs="?", default=None, help="Optional image to open.")

    args = parser.parse_args(argv)

    if args.command == "gui":
        from bacounter.gui import run_gui

        run_gui(args.image)
        return 0

    if args.command == "info":
        img = load_image(args.image)
        print(f"path:   {img.path}")
        print(f"size:   {img.width} x {img.height} px")
        print(f"dpi:    {img.dpi if img.dpi else 'unknown'}")
        print(f"sha256: {img.sha256[:16]}…")
        return 0

    if args.command == "init":
        img = load_image(args.image)
        scan = Scan(
            path=img.path, sha256=img.sha256, width=img.width, height=img.height, dpi=img.dpi
        )
        out = args.output or default_session_path(args.image)
        save_session(new_session(scan), out)
        print(f"Created session: {out}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
