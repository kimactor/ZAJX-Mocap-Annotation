# -*- coding: utf-8 -*-
"""Lightweight image-frame canvas for MCRec review.

Shows one camera frame with skeleton/object overlays and supports selecting,
moving, resizing, keypoint dragging, wheel zoom / pan, and manual shape tools
(rectangle, polygon, rotated box, quadrilateral). Coordinates stay in image
pixels regardless of zoom/pan.
"""
from __future__ import annotations

import copy
import math
from typing import Optional

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetrics, QImage, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QWidget

from .project import (
    KIND_OBJECT,
    KIND_SKELETON,
    STATUS_CONFIRMED,
    STATUS_LABELS,
    STATUS_PENDING,
    STATUS_REJECTED,
    ReviewItem,
)
from .skeletons import SkeletonSchema
from .sources import CONFIRMED_COLOR, REJECTED_COLOR, normalize_source, source_color_hex, source_label

HANDLE_RADIUS_PX = 8.0
CORNER_RADIUS_PX = 6.0
HIT_TOLERANCE_PX = 8.0
MIN_BOX_SIZE = 2.0
MIN_ZOOM = 1.0
MAX_ZOOM = 24.0
ZOOM_STEP = 1.25
TOOL_SELECT = "select"
TOOL_RECT = "rect"
TOOL_POLYGON = "polygon"
TOOL_ROTATED_BOX = "rotated_box"
TOOL_QUAD = "quad"
DRAW_TOOLS = (TOOL_RECT, TOOL_POLYGON, TOOL_ROTATED_BOX, TOOL_QUAD)


def _dedupe_consecutive(points: list[tuple[float, float]], eps: float = 0.5) -> list[tuple[float, float]]:
    cleaned: list[tuple[float, float]] = []
    for point in points:
        if cleaned and math.hypot(point[0] - cleaned[-1][0], point[1] - cleaned[-1][1]) <= eps:
            continue
        cleaned.append(point)
    if len(cleaned) >= 2 and math.hypot(cleaned[0][0] - cleaned[-1][0], cleaned[0][1] - cleaned[-1][1]) <= eps:
        cleaned.pop()
    return cleaned


def _bbox_of_points(points: list[tuple[float, float]]) -> list[float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return [min(xs), min(ys), max(xs), max(ys)]


class FrameCanvas(QWidget):
    selectionChanged = Signal(str)
    itemEdited = Signal(str, object)
    boxDrawn = Signal(object)
    shapeDrawn = Signal(object)
    toolChanged = Signal(str)
    zoomChanged = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(640, 420)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self._image: Optional[QImage] = None
        self._items: list[ReviewItem] = []
        self._selected_id: Optional[str] = None
        self._schema: Optional[SkeletonSchema] = None
        self._show_skeletons = True
        self._show_objects = True
        self._show_rejected = False
        self._show_raw_ghost = False
        self._hidden_sources: set[str] = set()
        self._placing_joint: Optional[tuple[str, int]] = None
        self._drag: Optional[dict] = None
        self._pan_drag: Optional[dict] = None
        self._space_down = False
        self._tool = TOOL_SELECT
        self._box_mode = False
        self._box_start: Optional[QPointF] = None
        self._box_current: Optional[QPointF] = None
        self._pending_points: list[tuple[float, float]] = []
        self._hover_image: Optional[tuple[float, float]] = None
        self._image_rect = QRectF()
        self._scale = 1.0
        self._fit_scale = 1.0
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)

    # ---------- state setters ----------
    def set_image(self, image: Optional[QImage]) -> None:
        self._image = image
        self._drag = None
        self._pan_drag = None
        self._placing_joint = None
        self._clear_draw_state()
        if self._tool != TOOL_SELECT:
            self._tool = TOOL_SELECT
            self.toolChanged.emit(TOOL_SELECT)
        self.unsetCursor()
        self.update()

    def set_items(self, items: list[ReviewItem]) -> None:
        self._items = list(items)
        ids = {item.id for item in self._items}
        if self._selected_id not in ids:
            self._selected_id = None
        if self._placing_joint and self._placing_joint[0] not in ids:
            self._placing_joint = None
        self.update()

    def set_selected(self, obs_id: Optional[str]) -> None:
        self._selected_id = obs_id or None
        self.update()

    def selected_id(self) -> Optional[str]:
        return self._selected_id

    def set_schema(self, schema: Optional[SkeletonSchema]) -> None:
        self._schema = schema
        self.update()

    def set_layers(self, show_skeletons: bool, show_objects: bool, show_rejected: bool) -> None:
        self._show_skeletons = show_skeletons
        self._show_objects = show_objects
        self._show_rejected = show_rejected
        self.update()

    def set_show_raw_ghost(self, enabled: bool) -> None:
        self._show_raw_ghost = bool(enabled)
        self.update()

    def set_hidden_sources(self, hidden_sources) -> None:
        self._hidden_sources = {normalize_source(s) for s in (hidden_sources or set())}
        self.update()

    # ---------- zoom / pan ----------
    def zoom_percent(self) -> int:
        return int(round(self._zoom * 100.0))

    def reset_view(self) -> None:
        changed = abs(self._zoom - 1.0) > 1e-9 or self._pan.x() != 0.0 or self._pan.y() != 0.0
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        if changed:
            self.update()
            self.zoomChanged.emit(self.zoom_percent())

    def zoom_by(self, factor: float, anchor: Optional[QPointF] = None) -> None:
        if self._image is None or self._image.isNull():
            return
        pos = QPointF(anchor) if anchor is not None else QPointF(self.width() / 2.0, self.height() / 2.0)
        self._zoom_at(factor, pos)

    def zoom_in(self) -> None:
        self.zoom_by(ZOOM_STEP)

    def zoom_out(self) -> None:
        self.zoom_by(1.0 / ZOOM_STEP)

    def _zoom_at(self, factor: float, pos: QPointF) -> None:
        if self._image is None or self._image.isNull() or factor <= 0:
            return
        self._update_layout()
        old_image_pt = self._to_image(pos)
        new_zoom = max(MIN_ZOOM, min(MAX_ZOOM, self._zoom * float(factor)))
        if abs(new_zoom - self._zoom) < 1e-6:
            return
        self._zoom = new_zoom
        iw, ih = self._image_size()
        new_scale = self._fit_scale * self._zoom
        self._pan = QPointF(
            pos.x() - self.width() / 2.0 - (old_image_pt.x() - iw / 2.0) * new_scale,
            pos.y() - self.height() / 2.0 - (old_image_pt.y() - ih / 2.0) * new_scale,
        )
        self._update_layout()
        self.zoomChanged.emit(self.zoom_percent())
        self.update()

    def _constrain_pan(self) -> None:
        if self._zoom <= MIN_ZOOM + 1e-9:
            self._pan = QPointF(0.0, 0.0)
            return
        iw, ih = self._image_size()
        scale = self._fit_scale * self._zoom
        disp_w, disp_h = iw * scale, ih * scale
        width, height = float(max(1, self.width())), float(max(1, self.height()))

        def constrain(value: float, view: float, disp: float) -> float:
            if disp <= view:
                limit = (view - disp) / 2.0
                return max(-limit, min(limit, value))
            limit = view / 2.0 + disp / 2.0 - 40.0
            return max(-limit, min(limit, value))

        self._pan = QPointF(
            constrain(self._pan.x(), width, disp_w),
            constrain(self._pan.y(), height, disp_h),
        )

    def wheelEvent(self, event) -> None:
        if self._image is None or self._image.isNull():
            super().wheelEvent(event)
            return
        delta = event.angleDelta().y()
        steps = 0.0
        if delta:
            steps = float(delta) / 120.0
        elif event.pixelDelta().y():
            steps = float(event.pixelDelta().y()) / 120.0
        if abs(steps) < 1e-6:
            super().wheelEvent(event)
            return
        self._zoom_at(ZOOM_STEP ** steps, event.position())
        if self._tool in DRAW_TOOLS:
            self._update_hover_from_pos(event.position())
        event.accept()

    # ---------- tools ----------
    def current_tool(self) -> str:
        return self._tool

    def begin_tool(self, tool: str) -> None:
        key = str(tool or TOOL_SELECT).strip().lower()
        if key not in (TOOL_SELECT,) + DRAW_TOOLS:
            key = TOOL_SELECT
        if key == TOOL_SELECT:
            self._placing_joint = None
            self._drag = None
        elif self._placing_joint is not None:
            self._placing_joint = None
        self._clear_draw_state()
        changed = key != self._tool
        self._tool = key
        self._box_mode = key == TOOL_RECT
        if key == TOOL_SELECT:
            self.unsetCursor()
        else:
            self.setCursor(Qt.CrossCursor)
        self.update()
        if changed:
            self.toolChanged.emit(key)

    def set_tool(self, tool: str) -> None:
        self.begin_tool(tool)

    def begin_box_draw(self) -> None:
        self.begin_tool(TOOL_RECT)

    def cancel_box_draw(self) -> None:
        self.begin_tool(TOOL_SELECT)

    def is_drawing_box(self) -> bool:
        return self._tool in DRAW_TOOLS

    def pending_point_count(self) -> int:
        return len(self._pending_points)

    def _clear_draw_state(self) -> None:
        self._box_mode = False
        self._box_start = None
        self._box_current = None
        self._pending_points = []
        self._hover_image = None

    def _finish_tool(self) -> None:
        self._clear_draw_state()
        self._tool = TOOL_SELECT
        self.unsetCursor()
        self.toolChanged.emit(TOOL_SELECT)
        self.update()

    def begin_place_joint(self, obs_id: str, joint_index: int) -> None:
        if self._tool != TOOL_SELECT:
            self.begin_tool(TOOL_SELECT)
        self._placing_joint = (obs_id, int(joint_index))
        self._drag = None
        self.setCursor(Qt.CrossCursor)
        self.update()

    def cancel_place_joint(self) -> None:
        if self._placing_joint is not None:
            self._placing_joint = None
            self.unsetCursor()
            self.update()

    def placing_joint(self) -> Optional[tuple[str, int]]:
        return self._placing_joint

    # ---------- geometry helpers ----------
    def _image_size(self) -> tuple[float, float]:
        if self._image is None or self._image.isNull():
            return 0.0, 0.0
        return float(self._image.width()), float(self._image.height())

    def _update_layout(self) -> None:
        iw, ih = self._image_size()
        if iw <= 0 or ih <= 0:
            self._image_rect = QRectF()
            self._scale = 1.0
            self._fit_scale = 1.0
            return
        margin = 10.0
        avail_w = max(1.0, self.width() - 2 * margin)
        avail_h = max(1.0, self.height() - 2 * margin)
        self._fit_scale = min(avail_w / iw, avail_h / ih)
        self._constrain_pan()
        self._scale = self._fit_scale * self._zoom
        dw, dh = iw * self._scale, ih * self._scale
        cx = self.width() / 2.0 + self._pan.x()
        cy = self.height() / 2.0 + self._pan.y()
        self._image_rect = QRectF(cx - dw / 2.0, cy - dh / 2.0, dw, dh)

    def _to_view(self, x: float, y: float) -> QPointF:
        return QPointF(self._image_rect.left() + x * self._scale, self._image_rect.top() + y * self._scale)

    def _to_image(self, pos: QPointF) -> QPointF:
        if self._scale <= 0:
            return QPointF(0, 0)
        return QPointF(
            (pos.x() - self._image_rect.left()) / self._scale,
            (pos.y() - self._image_rect.top()) / self._scale,
        )

    def _clamp_image(self, x: float, y: float) -> tuple[float, float]:
        iw, ih = self._image_size()
        return max(0.0, min(iw, x)), max(0.0, min(ih, y))

    def _inside_image(self, pos: QPointF) -> bool:
        return self._image_rect.contains(pos)

    def _image_point_from_event(self, pos: QPointF) -> tuple[float, float]:
        img_pt = self._to_image(pos)
        return self._clamp_image(img_pt.x(), img_pt.y())

    def _update_hover_from_pos(self, pos: QPointF) -> None:
        if not self._inside_image(pos):
            self._hover_image = None
        else:
            self._hover_image = self._image_point_from_event(pos)

    # ---------- visibility ----------
    def _is_base_visible(self, item: ReviewItem) -> bool:
        if item.kind == KIND_SKELETON and not self._show_skeletons:
            return False
        if item.kind == KIND_OBJECT and not self._show_objects:
            return False
        if item.status == STATUS_REJECTED and not self._show_rejected:
            return False
        return True

    def _is_visible(self, item: ReviewItem) -> bool:
        if not self._is_base_visible(item):
            return False
        if normalize_source(item.source) in self._hidden_sources:
            return False
        return True

    def _raw_fallback_available(self, item: ReviewItem) -> bool:
        """When an AI scheme is hidden, show the original MCIS skeleton as fallback."""
        if normalize_source("mcrec") in self._hidden_sources:
            return False
        if item.kind != KIND_SKELETON or item.is_extra:
            return False
        if not item.keypoints_overridden or not item.raw_keypoints:
            return False
        return True

    def _is_paintable(self, item: ReviewItem) -> bool:
        if not self._is_base_visible(item):
            return False
        source = normalize_source(item.source)
        if source in self._hidden_sources:
            return self._raw_fallback_available(item)
        return True

    # ---------- painting ----------
    def paintEvent(self, event) -> None:
        self._update_layout()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        painter.fillRect(self.rect(), QColor("#111827"))

        if self._image is None or self._image.isNull():
            painter.setPen(QColor("#94a3b8"))
            painter.setFont(QFont("Microsoft YaHei UI", 11))
            painter.drawText(self.rect(), Qt.AlignCenter, "未加载图像，请打开 MCRec 会话目录")
            self._draw_place_hint(painter)
            return

        painter.drawImage(self._image_rect, self._image)
        painter.setClipRect(self.rect())

        visible = [item for item in self._items if self._is_paintable(item)]
        visible.sort(key=lambda it: (it.id == self._selected_id, it.kind == KIND_SKELETON))
        for item in visible:
            if item.id != self._selected_id:
                self._draw_item(painter, item, selected=False)
        selected = next((item for item in visible if item.id == self._selected_id), None)
        if selected is not None and self._is_visible(selected):
            self._draw_item(painter, selected, selected=True)
        self._draw_tool_preview(painter)
        self._draw_place_hint(painter)

    def _draw_box_preview(self, painter: QPainter) -> None:
        self._draw_tool_preview(painter)

    def _draw_tool_preview(self, painter: QPainter) -> None:
        if self._tool == TOOL_SELECT:
            return
        accent = QColor("#22d3ee")
        fill = QColor(34, 211, 238, 36)
        if self._tool == TOOL_RECT:
            if self._box_start is None or self._box_current is None:
                return
            p1 = self._to_view(self._box_start.x(), self._box_start.y())
            p2 = self._to_view(self._box_current.x(), self._box_current.y())
            painter.setPen(QPen(accent, 2.0, Qt.DashLine))
            painter.setBrush(QBrush(fill))
            painter.drawRect(QRectF(p1, p2).normalized())
            return
        points = list(self._pending_points)
        hover = self._hover_image
        if self._tool == TOOL_POLYGON:
            if points:
                view_points = [self._to_view(x, y) for x, y in points]
                if hover is not None:
                    view_points.append(self._to_view(hover[0], hover[1]))
                if len(view_points) >= 2:
                    painter.setPen(QPen(accent, 2.0))
                    painter.setBrush(QBrush(fill))
                    if len(points) >= 3 and hover is None:
                        painter.drawPolygon(QPolygonF([self._to_view(x, y) for x, y in points]))
                    else:
                        for a, b in zip(view_points, view_points[1:]):
                            painter.drawLine(a, b)
                painter.setPen(QPen(QColor("#ffffff"), 1.2))
                painter.setBrush(QBrush(accent))
                for index, p in enumerate(view_points[: len(points)]):
                    radius = 4.8 if index == 0 else 3.6
                    painter.drawEllipse(p, radius, radius)
        elif self._tool == TOOL_QUAD:
            view_points = [self._to_view(x, y) for x, y in points]
            if hover is not None and len(points) < 4:
                view_points.append(self._to_view(hover[0], hover[1]))
            if len(view_points) >= 2:
                painter.setPen(QPen(accent, 2.0))
                painter.setBrush(Qt.NoBrush)
                for a, b in zip(view_points, view_points[1:]):
                    painter.drawLine(a, b)
                if len(points) == 4:
                    painter.setBrush(QBrush(fill))
                    painter.drawPolygon(QPolygonF([self._to_view(x, y) for x, y in points]))
            painter.setPen(QPen(QColor("#ffffff"), 1.2))
            painter.setBrush(QBrush(accent))
            for p in view_points[: len(points)]:
                painter.drawEllipse(p, 3.6, 3.6)
        elif self._tool == TOOL_ROTATED_BOX:
            if len(points) >= 1:
                p1 = self._to_view(*points[0])
                target = points[1] if len(points) >= 2 else hover
                if target is not None:
                    p2 = self._to_view(*target)
                    painter.setPen(QPen(accent, 2.0))
                    painter.setBrush(Qt.NoBrush)
                    painter.drawLine(p1, p2)
                    if len(points) >= 2 and hover is not None:
                        corners = self._rotated_corners(points[0], points[1], hover)
                        if corners:
                            painter.setBrush(QBrush(fill))
                            painter.drawPolygon(QPolygonF([self._to_view(x, y) for x, y in corners]))
                painter.setPen(QPen(QColor("#ffffff"), 1.2))
                painter.setBrush(QBrush(accent))
                for x, y in points:
                    painter.drawEllipse(self._to_view(x, y), 3.8, 3.8)

    @staticmethod
    def _rotated_corners(p1, p2, cursor) -> Optional[list[tuple[float, float]]]:
        vx, vy = p2[0] - p1[0], p2[1] - p1[1]
        length = math.hypot(vx, vy)
        if length < MIN_BOX_SIZE:
            return None
        nx, ny = -vy / length, vx / length
        height = (cursor[0] - p1[0]) * nx + (cursor[1] - p1[1]) * ny
        if abs(height) < MIN_BOX_SIZE:
            return None
        p3 = (p2[0] + nx * height, p2[1] + ny * height)
        p4 = (p1[0] + nx * height, p1[1] + ny * height)
        return [p1, p2, p3, p4]

    def _tool_hint_text(self) -> str:
        if self._tool == TOOL_RECT:
            return "矩形框：按住左键拖动绘制（Esc 取消）"
        if self._tool == TOOL_POLYGON:
            return (
                f"多边形：左键依次加点（已 {len(self._pending_points)} 点，≥3 点）；"
                "点起点/双击/回车/右键完成，Backspace 退点，Esc 取消"
            )
        if self._tool == TOOL_QUAD:
            return f"四边形：依次点击 4 个顶点（已 {len(self._pending_points)}/4），Esc 取消"
        if self._tool == TOOL_ROTATED_BOX:
            stage = len(self._pending_points)
            if stage == 0:
                return "旋转框：点击第 1 个角点（Esc 取消）"
            if stage == 1:
                return "旋转框：点击第 2 个点确定一条边（Esc 取消）"
            return "旋转框：移动鼠标确定宽度后点击完成，Esc 取消"
        return ""

    def _draw_top_hint(self, painter: QPainter, text: str) -> None:
        font = QFont("Microsoft YaHei UI", 10)
        font.setBold(True)
        painter.setFont(font)
        metrics = QFontMetrics(font)
        w = metrics.horizontalAdvance(text) + 24
        h = metrics.height() + 12
        rect = QRectF((self.width() - w) / 2.0, 10.0, w, h)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(QColor(14, 116, 144, 235)))
        painter.drawRoundedRect(rect, 6, 6)
        painter.setPen(QColor("#ffffff"))
        painter.drawText(rect, Qt.AlignCenter, text)

    def _status_color(self, item: ReviewItem) -> QColor:
        if item.status == STATUS_REJECTED:
            return QColor(REJECTED_COLOR)
        if item.status == STATUS_CONFIRMED:
            return QColor(CONFIRMED_COLOR)
        return QColor(source_color_hex(item.source, item.kind))

    def _item_bbox_view_polygon(self, item: ReviewItem) -> Optional[QPolygonF]:
        if (
            item.kind == KIND_OBJECT
            and item.shape in ("polygon", "rotated_box", "quad")
            and len(item.polygon) >= 3
        ):
            return QPolygonF([self._to_view(p[0], p[1]) for p in item.polygon])
        if (
            item.kind == KIND_OBJECT
            and item.raw_corners
            and len(item.raw_corners) >= 3
            and abs(item.angle_rad) > 1e-6
            and not item.bbox_overridden
        ):
            return QPolygonF([self._to_view(p[0], p[1]) for p in item.raw_corners])
        return None

    def _draw_item(self, painter: QPainter, item: ReviewItem, selected: bool) -> None:
        if normalize_source(item.source) in self._hidden_sources and self._raw_fallback_available(item):
            self._draw_raw_fallback(painter, item)
            return
        color = self._status_color(item)
        sealed = QColor("#ffffff") if selected else color
        pen = QPen(sealed, 3.0 if selected else (2.3 if item.status == STATUS_CONFIRMED else 1.8))
        if item.status == STATUS_REJECTED:
            pen.setStyle(Qt.DashLine)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)

        polygon = self._item_bbox_view_polygon(item)
        if polygon is not None:
            painter.drawPolygon(polygon)
        else:
            tl = self._to_view(item.bbox[0], item.bbox[1])
            br = self._to_view(item.bbox[2], item.bbox[3])
            rect = QRectF(tl, br).normalized()
            painter.drawRect(rect)

        if item.kind == KIND_SKELETON and self._show_raw_ghost and item.keypoints_overridden:
            self._draw_raw_ghost(painter, item)
        if item.kind == KIND_SKELETON and item.keypoints:
            self._draw_skeleton(painter, item, selected, color)

        if selected and item.status != STATUS_REJECTED:
            self._draw_corners(painter, item)

        self._draw_caption(painter, item, color, selected)

    def _draw_corners(self, painter: QPainter, item: ReviewItem) -> None:
        half = CORNER_RADIUS_PX / 2.0
        painter.setPen(QPen(QColor("#0f172a"), 1.2))
        painter.setBrush(QBrush(QColor("#e2e8f0")))
        for cx, cy in self._bbox_corners(item.bbox):
            p = self._to_view(cx, cy)
            painter.drawRect(QRectF(p.x() - half, p.y() - half, half * 2, half * 2))

    def _draw_raw_ghost(self, painter: QPainter, item: ReviewItem) -> None:
        """Draw the original MCIS keypoints (blue dashed) when current pose was overridden."""
        raw_points = item.raw_keypoints or []
        schema = self._schema
        points: dict[int, QPointF] = {}
        for index, point in enumerate(raw_points):
            if point is None:
                continue
            try:
                x, y = float(point[0]), float(point[1])
            except (TypeError, ValueError, IndexError):
                continue
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            points[index] = self._to_view(x, y)
        ghost_color = QColor(source_color_hex("mcrec", "skeleton"))
        ghost_color.setAlpha(235)
        bone_pen = QPen(ghost_color, 1.8, Qt.DashLine)
        bone_pen.setCapStyle(Qt.RoundCap)
        painter.setPen(bone_pen)
        painter.setBrush(Qt.NoBrush)
        if schema:
            for a, b in schema.edges:
                if a in points and b in points:
                    painter.drawLine(points[a], points[b])
        point_fill = QColor(ghost_color)
        point_fill.setAlpha(210)
        painter.setPen(QPen(QColor(15, 23, 42, 220), 1.2))
        painter.setBrush(QBrush(point_fill))
        for point in points.values():
            painter.drawEllipse(point, 3.3, 3.3)

    def _draw_skeleton(self, painter: QPainter, item: ReviewItem, selected: bool, color: QColor) -> None:
        keypoints = item.keypoints or []
        schema = self._schema
        points: dict[int, QPointF] = {}
        for index, point in enumerate(keypoints):
            if point is None:
                continue
            try:
                x, y = float(point[0]), float(point[1])
            except (TypeError, ValueError, IndexError):
                continue
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            points[index] = self._to_view(x, y)

        bone_color = QColor("#f8fafc") if selected else color
        if item.status == STATUS_REJECTED:
            bone_color = QColor(REJECTED_COLOR)
        width = 2.6 if selected else (2.0 if item.status == STATUS_CONFIRMED else 1.6)
        bone_pen = QPen(bone_color, width)
        if item.status == STATUS_REJECTED:
            bone_pen.setStyle(Qt.DashLine)
        bone_pen.setCapStyle(Qt.RoundCap)
        painter.setPen(bone_pen)
        if schema:
            for a, b in schema.edges:
                if a in points and b in points:
                    painter.drawLine(points[a], points[b])

        for index, p in points.items():
            fill = QColor(schema.keypoint_color(index)) if schema else QColor("#38bdf8")
            if item.status == STATUS_REJECTED:
                fill = QColor("#6b7280")
            radius = HANDLE_RADIUS_PX if selected else 4.0
            if selected:
                painter.setPen(QPen(QColor("#ffffff"), 2.0))
            else:
                painter.setPen(QPen(QColor(15, 23, 42, 220), 1.2))
            painter.setBrush(QBrush(fill))
            painter.drawEllipse(p, radius, radius)

    def _draw_raw_fallback(self, painter: QPainter, item: ReviewItem) -> None:
        """Draw the untouched MCIS result when the active AI scheme is hidden."""
        raw_bbox = item.raw_bbox or item.bbox
        color = QColor(source_color_hex("mcrec", "skeleton"))
        pen = QPen(color, 1.8)
        if item.status == STATUS_REJECTED:
            pen.setStyle(Qt.DashLine)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        tl = self._to_view(raw_bbox[0], raw_bbox[1])
        br = self._to_view(raw_bbox[2], raw_bbox[3])
        painter.drawRect(QRectF(tl, br).normalized())
        raw_points = item.raw_keypoints or []
        schema = self._schema
        points: dict[int, QPointF] = {}
        for index, point in enumerate(raw_points):
            if point is None:
                continue
            try:
                x, y = float(point[0]), float(point[1])
            except (TypeError, ValueError, IndexError):
                continue
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            points[index] = self._to_view(x, y)
        bone_pen = QPen(color, 1.6)
        bone_pen.setCapStyle(Qt.RoundCap)
        if item.status == STATUS_REJECTED:
            bone_pen.setStyle(Qt.DashLine)
        painter.setPen(bone_pen)
        if schema:
            for a, b in schema.edges:
                if a in points and b in points:
                    painter.drawLine(points[a], points[b])
        painter.setPen(QPen(QColor(15, 23, 42, 220), 1.2))
        painter.setBrush(QBrush(color))
        for p in points.values():
            painter.drawEllipse(p, 4.0, 4.0)
        self._draw_caption(painter, item, color, False, prefix_override="MCIS 原始")

    def _draw_caption(
        self,
        painter: QPainter,
        item: ReviewItem,
        color: QColor,
        selected: bool,
        prefix_override: Optional[str] = None,
    ) -> None:
        score_text = f"{item.score:.2f}" if item.score is not None else "VLM"
        title = item.title
        if item.kind == KIND_SKELETON and item.global_person_id is not None:
            title = f"{title} · 全局#{item.global_person_id}"
        shape_prefix = ""
        if item.kind == KIND_OBJECT and item.shape in ("polygon", "rotated_box", "quad"):
            shape_prefix = f"[{self.shape_label(item.shape)}] "
        if prefix_override is not None:
            prefix = f"{prefix_override} · "
        else:
            prefix = "" if normalize_source(item.source) == "mcrec" else f"{source_label(item.source)} · "
        caption = f"{prefix}{shape_prefix}{title}  {score_text}  {STATUS_LABELS.get(item.status, item.status)}"
        if item.edited:
            caption += " *"
        font = QFont("Microsoft YaHei UI", 9)
        font.setBold(selected)
        painter.setFont(font)
        metrics = QFontMetrics(font)
        text_w = metrics.horizontalAdvance(caption) + 12
        text_h = metrics.height() + 6
        tl = self._to_view(item.bbox[0], item.bbox[1])
        br = self._to_view(item.bbox[2], item.bbox[3])
        x = max(4.0, min(tl.x(), self.width() - text_w - 4.0))
        y = tl.y() - text_h - 2.0
        if y < 4.0:
            y = min(self.height() - text_h - 4.0, max(tl.y(), br.y()) + 2.0)
        rect = QRectF(x, y, text_w, text_h)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(QColor(15, 23, 42, 215)))
        painter.drawRoundedRect(rect, 4, 4)
        painter.setPen(QPen(QColor("#ffffff") if selected else color))
        painter.drawText(rect.adjusted(6, 2, -4, -2), Qt.AlignVCenter | Qt.AlignLeft, caption)

    @staticmethod
    def shape_label(shape: str) -> str:
        return {
            "box": "矩形框",
            "polygon": "多边形",
            "rotated_box": "旋转框",
            "quad": "四边形",
        }.get(shape or "box", shape or "box")

    def _draw_place_hint(self, painter: QPainter) -> None:
        if self._placing_joint:
            obs_id, joint_index = self._placing_joint
            item = next((it for it in self._items if it.id == obs_id), None)
            if item is None:
                return
            name = self._schema.keypoint_name(joint_index) if self._schema else f"关节 {joint_index}"
            self._draw_top_hint(painter, f"点击图像放置关节: {name}（Esc 取消）")
            return
        if self._tool != TOOL_SELECT:
            self._draw_top_hint(painter, self._tool_hint_text())

    # ---------- hit testing ----------
    @staticmethod
    def _bbox_corners(bbox: list[float]) -> list[tuple[float, float]]:
        x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
        return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]

    @staticmethod
    def _point_in_polygon(x: float, y: float, points: list[list[float]]) -> bool:
        inside = False
        count = len(points)
        j = count - 1
        for i in range(count):
            xi, yi = float(points[i][0]), float(points[i][1])
            xj, yj = float(points[j][0]), float(points[j][1])
            if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi):
                inside = not inside
            j = i
        return inside

    @staticmethod
    def _point_segment_distance(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
        dx, dy = bx - ax, by - ay
        denom = dx * dx + dy * dy
        if denom <= 1e-12:
            return math.hypot(px - ax, py - ay)
        t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / denom))
        return math.hypot(px - (ax + t * dx), py - (ay + t * dy))

    def _item_contains(self, item: ReviewItem, pt: QPointF, tol_img: float = 0.0) -> bool:
        if item.kind == KIND_OBJECT and item.shape in ("polygon", "rotated_box", "quad") and len(item.polygon) >= 3:
            if self._point_in_polygon(pt.x(), pt.y(), item.polygon):
                return True
            count = len(item.polygon)
            for index in range(count):
                a = item.polygon[index]
                b = item.polygon[(index + 1) % count]
                if self._point_segment_distance(pt.x(), pt.y(), a[0], a[1], b[0], b[1]) <= max(tol_img, 0.5):
                    return True
            return False
        return self._bbox_contains(item, pt)

    def _nearest_keypoint(self, item: ReviewItem, pt: QPointF, tol_img: float) -> Optional[int]:
        if item.kind != KIND_SKELETON or not item.keypoints:
            return None
        best_index, best_dist = None, tol_img
        for index, point in enumerate(item.keypoints):
            if point is None:
                continue
            dx = float(point[0]) - pt.x()
            dy = float(point[1]) - pt.y()
            dist = math.hypot(dx, dy)
            if dist <= best_dist:
                best_index, best_dist = index, dist
        return best_index

    def _nearest_corner(self, item: ReviewItem, pt: QPointF, tol_img: float) -> Optional[int]:
        best_index, best_dist = None, tol_img
        for index, (cx, cy) in enumerate(self._bbox_corners(item.bbox)):
            dist = math.hypot(cx - pt.x(), cy - pt.y())
            if dist <= best_dist:
                best_index, best_dist = index, dist
        return best_index

    def _hit_item(self, pt: QPointF, tol_img: float = 0.0) -> Optional[ReviewItem]:
        selected = next((it for it in self._items if it.id == self._selected_id), None)
        if selected is not None and self._is_visible(selected) and self._item_contains(selected, pt, tol_img):
            return selected
        for item in reversed(self._items):
            if self._is_visible(item) and self._item_contains(item, pt, tol_img):
                return item
        return None

    @staticmethod
    def _bbox_contains(item: ReviewItem, pt: QPointF) -> bool:
        x1, y1, x2, y2 = item.bbox[:4]
        return min(x1, x2) <= pt.x() <= max(x1, x2) and min(y1, y2) <= pt.y() <= max(y1, y2)

    # ---------- shape tool logic ----------
    def _finish_polygon_or_quad(self, tool: str) -> None:
        points = _dedupe_consecutive(list(self._pending_points))
        min_points = 3 if tool == TOOL_POLYGON else 4
        max_points = None if tool == TOOL_POLYGON else 4
        if len(points) < min_points:
            self.update()
            return
        if max_points is not None and len(points) > max_points:
            points = points[:max_points]
        bbox = _bbox_of_points(points)
        self._finish_tool()
        self.shapeDrawn.emit(
            {
                "shape": tool,
                "points": [[round(x, 3), round(y, 3)] for x, y in points],
                "bbox": [round(v, 3) for v in bbox],
            }
        )

    def _handle_tool_click(self, pos: QPointF) -> None:
        self._update_layout()
        if not self._inside_image(pos):
            return
        point = self._image_point_from_event(pos)
        tool = self._tool
        if tool == TOOL_RECT:
            self._box_start = QPointF(*point)
            self._box_current = QPointF(*point)
            return
        if tool == TOOL_POLYGON:
            if len(self._pending_points) >= 3:
                first_view = self._to_view(*self._pending_points[0])
                if math.hypot(pos.x() - first_view.x(), pos.y() - first_view.y()) <= 10.0:
                    self._finish_polygon_or_quad(TOOL_POLYGON)
                    return
            self._pending_points.append(point)
            self._hover_image = point
            self.update()
            return
        if tool == TOOL_QUAD:
            self._pending_points.append(point)
            self._hover_image = point
            if len(self._pending_points) >= 4:
                self._finish_polygon_or_quad(TOOL_QUAD)
            else:
                self.update()
            return
        if tool == TOOL_ROTATED_BOX:
            if len(self._pending_points) == 0:
                self._pending_points.append(point)
                self._hover_image = point
                self.update()
                return
            if len(self._pending_points) == 1:
                p1 = self._pending_points[0]
                if math.hypot(point[0] - p1[0], point[1] - p1[1]) < MIN_BOX_SIZE:
                    return
                self._pending_points.append(point)
                self._hover_image = point
                self.update()
                return
            corners = self._rotated_corners(self._pending_points[0], self._pending_points[1], point)
            if not corners:
                return
            bbox = _bbox_of_points(corners)
            self._finish_tool()
            self.shapeDrawn.emit(
                {
                    "shape": TOOL_ROTATED_BOX,
                    "points": [[round(x, 3), round(y, 3)] for x, y in corners],
                    "bbox": [round(v, 3) for v in bbox],
                }
            )

    def finish_current_shape(self) -> bool:
        if self._tool in (TOOL_POLYGON, TOOL_QUAD):
            self._finish_polygon_or_quad(self._tool)
            return True
        return False

    def remove_last_pending_point(self) -> None:
        if self._tool in (TOOL_POLYGON, TOOL_QUAD, TOOL_ROTATED_BOX) and self._pending_points:
            self._pending_points.pop()
            self.update()

    # ---------- mouse interaction ----------
    def mousePressEvent(self, event) -> None:
        if self._image is None or self._image.isNull():
            super().mousePressEvent(event)
            return
        self.setFocus(Qt.MouseFocusReason)
        self._update_layout()
        pos = event.position()
        is_pan_button = event.button() == Qt.MiddleButton or (event.button() == Qt.LeftButton and self._space_down)
        if is_pan_button:
            self._pan_drag = {"start": QPointF(pos), "origin": QPointF(self._pan)}
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return
        if event.button() == Qt.RightButton:
            if self._tool in (TOOL_POLYGON, TOOL_QUAD):
                self._finish_polygon_or_quad(self._tool)
                event.accept()
                return
            if self._tool == TOOL_ROTATED_BOX:
                self.cancel_box_draw()
                event.accept()
                return
            super().mousePressEvent(event)
            return
        if event.button() != Qt.LeftButton:
            super().mousePressEvent(event)
            return
        if self._tool != TOOL_SELECT:
            self._handle_tool_click(pos)
            return
        if not self._inside_image(pos):
            self._select(None)
            return
        img_pt = self._to_image(pos)
        ix, iy = self._clamp_image(img_pt.x(), img_pt.y())
        img_pt = QPointF(ix, iy)

        if self._placing_joint is not None:
            self._place_joint(img_pt)
            return

        tol = HIT_TOLERANCE_PX / max(self._scale, 1e-6)
        selected = next((it for it in self._items if it.id == self._selected_id and self._is_visible(it)), None)

        if selected is not None and selected.kind == KIND_SKELETON and selected.status != STATUS_REJECTED:
            kp_index = self._nearest_keypoint(selected, img_pt, tol)
            if kp_index is not None:
                self._start_drag("keypoint", selected, img_pt, keypoint_index=kp_index)
                return

        for item in reversed(self._items):
            if not self._is_visible(item) or item.status == STATUS_REJECTED:
                continue
            kp_index = self._nearest_keypoint(item, img_pt, tol)
            if kp_index is not None:
                self._select(item.id)
                self._start_drag("keypoint", item, img_pt, keypoint_index=kp_index)
                return

        if selected is not None and selected.status != STATUS_REJECTED:
            corner_index = self._nearest_corner(selected, img_pt, tol)
            if corner_index is not None:
                self._start_drag("corner", selected, img_pt, corner_index=corner_index)
                return

        hit = self._hit_item(img_pt, tol)
        if hit is not None:
            self._select(hit.id)
            if hit.status != STATUS_REJECTED:
                self._start_drag("move", hit, img_pt)
        else:
            self._select(None)

    def _start_drag(self, mode: str, item: ReviewItem, start: QPointF, keypoint_index: int = -1, corner_index: int = -1) -> None:
        self._drag = {
            "mode": mode,
            "item": item,
            "start": QPointF(start),
            "keypoint_index": keypoint_index,
            "corner_index": corner_index,
            "orig_bbox": list(item.bbox[:4]),
            "orig_keypoints": copy.deepcopy(item.keypoints),
            "orig_polygon": copy.deepcopy(item.polygon),
            "changed": False,
        }

    def mouseMoveEvent(self, event) -> None:
        if self._pan_drag is not None:
            dx = event.position().x() - self._pan_drag["start"].x()
            dy = event.position().y() - self._pan_drag["start"].y()
            self._pan = QPointF(self._pan_drag["origin"].x() + dx, self._pan_drag["origin"].y() + dy)
            self._update_layout()
            self.update()
            return
        if self._tool == TOOL_RECT and self._box_start is not None:
            self._update_layout()
            ix, iy = self._image_point_from_event(event.position())
            self._box_current = QPointF(ix, iy)
            self.update()
            return
        if self._tool in (TOOL_POLYGON, TOOL_QUAD, TOOL_ROTATED_BOX):
            self._update_layout()
            self._update_hover_from_pos(event.position())
            self.update()
            return
        if self._drag is None:
            super().mouseMoveEvent(event)
            return
        self._update_layout()
        img_pt = self._to_image(event.position())
        ix, iy = self._clamp_image(img_pt.x(), img_pt.y())
        drag = self._drag
        item: ReviewItem = drag["item"]
        xs, ys = drag["start"].x(), drag["start"].y()

        if drag["mode"] == "keypoint":
            index = drag["keypoint_index"]
            old = item.keypoints[index] if index < len(item.keypoints or []) else None
            confidence = float(old[2]) if old is not None and len(old) >= 3 else 1.0
            item.keypoints[index] = [ix, iy, confidence]
            drag["changed"] = True
        elif drag["mode"] == "corner":
            corner = drag["corner_index"]
            orig_bbox = drag["orig_bbox"]
            corners = self._bbox_corners(orig_bbox)
            anchor = corners[(corner + 2) % 4]
            nx1 = min(anchor[0], ix)
            nx2 = max(anchor[0], ix)
            ny1 = min(anchor[1], iy)
            ny2 = max(anchor[1], iy)
            if nx2 - nx1 >= MIN_BOX_SIZE and ny2 - ny1 >= MIN_BOX_SIZE:
                item.bbox = [nx1, ny1, nx2, ny2]
                if drag["orig_polygon"] and item.shape in ("polygon", "rotated_box", "quad"):
                    ox1, oy1, ox2, oy2 = orig_bbox
                    ow, oh = ox2 - ox1, oy2 - oy1
                    if ow > 1e-6 and oh > 1e-6:
                        item.polygon = [
                            [
                                nx1 + (float(px) - ox1) / ow * (nx2 - nx1),
                                ny1 + (float(py) - oy1) / oh * (ny2 - ny1),
                            ]
                            for px, py in drag["orig_polygon"]
                        ]
                drag["changed"] = True
        elif drag["mode"] == "move":
            dx = ix - xs
            dy = iy - ys
            x1, y1, x2, y2 = drag["orig_bbox"]
            iw, ih = self._image_size()
            dx = max(-x1, min(iw - x2, dx))
            dy = max(-y1, min(ih - y2, dy))
            item.bbox = [x1 + dx, y1 + dy, x2 + dx, y2 + dy]
            if drag["orig_polygon"] and item.shape in ("polygon", "rotated_box", "quad"):
                moved_poly = []
                for px, py in drag["orig_polygon"]:
                    mx, my = float(px) + dx, float(py) + dy
                    mx, my = self._clamp_image(mx, my)
                    moved_poly.append([mx, my])
                item.polygon = moved_poly
            if item.kind == KIND_SKELETON and drag["orig_keypoints"]:
                moved = []
                for point in drag["orig_keypoints"]:
                    if point is None:
                        moved.append(None)
                    else:
                        px, py = float(point[0]) + dx, float(point[1]) + dy
                        px, py = self._clamp_image(px, py)
                        moved.append([px, py, point[2] if len(point) >= 3 else 0.0])
                item.keypoints = moved
            drag["changed"] = True
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._pan_drag is not None and event.button() in (Qt.MiddleButton, Qt.LeftButton):
            self._pan_drag = None
            if self._tool == TOOL_SELECT:
                self.unsetCursor()
            elif self._tool in DRAW_TOOLS:
                self.setCursor(Qt.CrossCursor)
            return
        if self._tool == TOOL_RECT and self._box_start is not None:
            start = self._box_start
            self._update_layout()
            img_pt = self._to_image(event.position())
            ix, iy = self._clamp_image(img_pt.x(), img_pt.y())
            x1, x2 = sorted((start.x(), ix))
            y1, y2 = sorted((start.y(), iy))
            self._finish_tool()
            if x2 - x1 >= MIN_BOX_SIZE and y2 - y1 >= MIN_BOX_SIZE:
                self.boxDrawn.emit([x1, y1, x2, y2])
            else:
                self.update()
            return
        if event.button() != Qt.LeftButton:
            super().mouseReleaseEvent(event)
            return
        drag = self._drag
        self._drag = None
        if drag is None:
            super().mouseReleaseEvent(event)
            return
        if drag.get("changed"):
            item: ReviewItem = drag["item"]
            payload = {
                "bbox": list(item.bbox[:4]),
                "keypoints": copy.deepcopy(item.keypoints) if item.kind == KIND_SKELETON else None,
                "shape": item.shape,
                "polygon": copy.deepcopy(item.polygon) if item.polygon else None,
            }
            self.itemEdited.emit(item.id, payload)
        self.update()

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            if self._tool in (TOOL_POLYGON, TOOL_QUAD):
                self._finish_polygon_or_quad(self._tool)
                event.accept()
                return
        if event.key() == Qt.Key_Backspace:
            if self._tool in (TOOL_POLYGON, TOOL_QUAD, TOOL_ROTATED_BOX) and self._pending_points:
                self.remove_last_pending_point()
                event.accept()
                return
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self._space_down = True
            if self._drag is None and self._tool == TOOL_SELECT:
                self.setCursor(Qt.OpenHandCursor)
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        if event.key() == Qt.Key_Space and not event.isAutoRepeat():
            self._space_down = False
            if self._pan_drag is None:
                if self._tool == TOOL_SELECT:
                    self.unsetCursor()
                elif self._tool in DRAW_TOOLS:
                    self.setCursor(Qt.CrossCursor)
            event.accept()
            return
        super().keyReleaseEvent(event)

    def _place_joint(self, img_pt: QPointF) -> None:
        if not self._placing_joint:
            return
        obs_id, joint_index = self._placing_joint
        item = next((it for it in self._items if it.id == obs_id), None)
        self._placing_joint = None
        self.unsetCursor()
        if item is None or item.kind != KIND_SKELETON:
            self.update()
            return
        if item.keypoints is None:
            item.keypoints = []
        while len(item.keypoints) <= joint_index:
            item.keypoints.append(None)
        previous = item.keypoints[joint_index]
        confidence = float(previous[2]) if previous is not None and len(previous) >= 3 else 1.0
        item.keypoints[joint_index] = [img_pt.x(), img_pt.y(), confidence]
        payload = {
            "bbox": list(item.bbox[:4]),
            "keypoints": copy.deepcopy(item.keypoints),
            "shape": item.shape,
            "polygon": None,
        }
        self.itemEdited.emit(item.id, payload)

    def _select(self, obs_id: Optional[str]) -> None:
        obs_id = obs_id or None
        if obs_id == self._selected_id:
            return
        self._selected_id = obs_id
        self.selectionChanged.emit(obs_id or "")
        self.update()

    def mouseDoubleClickEvent(self, event) -> None:
        if self._tool in (TOOL_POLYGON, TOOL_QUAD):
            self._finish_polygon_or_quad(self._tool)
            return
        # Double click on empty space clears the active joint placement.
        if self._placing_joint is not None:
            self.cancel_place_joint()
            return
        super().mouseDoubleClickEvent(event)
