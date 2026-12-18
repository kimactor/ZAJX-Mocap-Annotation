# -*- coding: utf-8 -*-
"""Application logo / window icon helpers for the MCRec workspace."""
from __future__ import annotations

import os
import sys

from zajx_mocap_annotation.config.paths import get_app_root_dir


def _assets_dir() -> str:
    meipass = getattr(sys, "_MEIPASS", None)
    if getattr(sys, "frozen", False) and meipass:
        return os.path.join(meipass, "assets")
    return os.path.join(get_app_root_dir(), "assets")


def asset_path(filename: str) -> str:
    return os.path.join(_assets_dir(), filename)


def logo_path(compact: bool = False) -> str:
    compact_path = asset_path("logo-64.png")
    if compact and os.path.isfile(compact_path):
        return compact_path
    return asset_path("logo.png")


def app_icon():
    from PySide6.QtGui import QIcon

    icon = QIcon()
    for name in ("logo.ico", "logo.png", "logo-64.png"):
        path = asset_path(name)
        if os.path.isfile(path):
            icon.addFile(path)
    return icon


def logo_pixmap(size: int = 24):
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QPixmap

    pixmap = QPixmap(logo_path(compact=True))
    if pixmap.isNull():
        return QPixmap()
    return pixmap.scaled(int(size), int(size), Qt.KeepAspectRatio, Qt.SmoothTransformation)


def apply_app_branding(app) -> None:
    icon = app_icon()
    if not icon.isNull():
        app.setWindowIcon(icon)
    if os.name == "nt":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ZAJX.MocapAnnotation")
        except Exception:
            pass
