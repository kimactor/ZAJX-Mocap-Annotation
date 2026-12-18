# -*- coding: utf-8 -*-
"""Frozen entry point for the ZAJX Mocap Annotation review workspace."""
from __future__ import annotations

import os
import sys


def _ensure_streams() -> None:
    # PyInstaller windowed builds have no console streams; redirect prints to devnull.
    devnull = open(os.devnull, "w", encoding="utf-8")
    if sys.stdout is None:
        sys.stdout = devnull
    if sys.stderr is None:
        sys.stderr = devnull


def main() -> int:
    _ensure_streams()
    from zajx_mocap_annotation.mcrec.__main__ import main as mcrec_main

    return int(mcrec_main(sys.argv[1:]) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
