# -*- coding: utf-8 -*-
"""Standalone launcher: python -m labelpaw.mcrec [session_dir]."""
from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from .window import McrecReviewWindow


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    session_dir = args[0] if args else None
    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    window = McrecReviewWindow(session_dir=session_dir)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
