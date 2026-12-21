# -*- coding: utf-8 -*-
"""Source labels and colors for pre-annotation schemes shown in the canvas."""
from __future__ import annotations

from typing import Optional

# Keep colors distinct between the raw MCIS result and each AI scheme.
SOURCE_META: dict[str, tuple[str, str]] = {
    "mcrec": ("MCIS 原始", "#38bdf8"),
    "sapiens2": ("Sapiens2", "#f472b6"),
    "locateanything": ("LocateAnything3B", "#c084fc"),
    "yolo_detect": ("YOLO 检测", "#facc15"),
    "yolo_pose": ("YOLO 姿态", "#4ade80"),
    "rtmo": ("RTMO", "#fb7185"),
    "rtmpose": ("RTMPose", "#22d3ee"),
    "rtmw": ("RTMW", "#2dd4bf"),
    "manual": ("人工新增", "#fb923c"),
}
SOURCE_ORDER = (
    "mcrec",
    "sapiens2",
    "rtmo",
    "rtmpose",
    "rtmw",
    "locateanything",
    "yolo_detect",
    "yolo_pose",
    "manual",
)
OBJECT_COLOR = "#f59e0b"
CONFIRMED_COLOR = "#22c55e"
REJECTED_COLOR = "#6b7280"


def normalize_source(source: Optional[str]) -> str:
    value = (source or "").strip()
    if not value or value == "extra":
        return "mcrec"
    return value


def source_label(source: Optional[str]) -> str:
    key = normalize_source(source)
    meta = SOURCE_META.get(key)
    return meta[0] if meta else key


def source_color_hex(source: Optional[str], kind: str = "skeleton") -> str:
    key = normalize_source(source)
    if key == "mcrec" and kind == "object":
        return OBJECT_COLOR
    meta = SOURCE_META.get(key)
    if meta:
        return meta[1]
    return "#38bdf8" if kind == "skeleton" else OBJECT_COLOR


def source_swatch_pixmap(source: str, size: int = 12):
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QBrush, QColor, QPainter, QPixmap

    pixmap = QPixmap(int(size), int(size))
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing, True)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QBrush(QColor(source_color_hex(source))))
    margin = 1.0
    painter.drawRoundedRect(QRectF(margin, margin, size - 2 * margin, size - 2 * margin), 2.0, 2.0)
    painter.end()
    return pixmap


def source_swatch_icon(source: str, size: int = 12):
    from PySide6.QtGui import QIcon

    return QIcon(source_swatch_pixmap(source, size))
