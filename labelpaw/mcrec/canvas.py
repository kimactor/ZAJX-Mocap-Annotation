# -*- coding: utf-8 -*-
"""Lightweight image-frame canvas for MCRec review.

Shows one camera frame with skeleton/object overlays and supports selecting,
moving, resizing and keypoint dragging. Coordinates stay in image pixels.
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
from .sources import REJECTED_COLOR, normalize_source, source_color_hex, source_label

HANDLE_RADIUS_PX = 8.0
CORNER_RADIUS_PX = 6.0
HIT_TOLERANCE_PX = 8.0
MIN_BOX_SIZE = 2.0


class FrameCanvas(QWidget):
    selectionChanged = Signal(str)
    itemEdited = Signal(str, object)
    boxDrawn = Signal(object)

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
        self._box_mode = False
        self._box_start: Optional[QPointF] = None
        self._box_current: Optional[QPointF] = None
        self._image_rect = QRectF()
        self._scale = 1.0

    # ---------- state setters ----------
    def set_image(self, image: Optional[QImage]) -> None:
        self._image = image
        self._drag = None
        self._placing_joint = None
        self._box_mode = False
        self._box_start = None
        self._box_current = None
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

    def begin_place_joint(self, obs_id: str, joint_index: int) -> None:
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

    def begin_box_draw(self) -> None:
        self._placing_joint = None
        self._drag = None
        self._box_mode = True
        self._box_start = None
        self._box_current = None
        self.setCursor(Qt.CrossCursor)
        self.update()

    def cancel_box_draw(self) -> None:
        if self._box_mode or self._box_start is not None:
            self._box_mode = False
            self._box_start = None
            self._box_current = None
            self.unsetCursor()
            self.update()

    def is_drawing_box(self) -> bool:
        return self._box_mode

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
            return
        margin = 10.0
        avail_w = max(1.0, self.width() - 2 * margin)
        avail_h = max(1.0, self.height() - 2 * margin)
        self._scale = min(avail_w / iw, avail_h / ih)
        dw, dh = iw * self._scale, ih * self._scale
        x0 = (self.width() - dw) / 2.0
        y0 = (self.height() - dh) / 2.0
        self._image_rect = QRectF(x0, y0, dw, dh)

    def _to_view(self, x: float, y: float) -> QPointF:
        return QPointF(self._image_rect.left() + x * self._scale, self._image_rect.top() + y * self._scale)

    def _to_image(self, pos: QPointF) -> QPointF:
        if self._scale <= 0:
            return QPointF(0, 0)
        return QPointF((pos.x() - self._image_rect.left()) / self._scale, (pos.y() - self._image_rect.top()) / self._scale)

    def _clamp_image(self, x: float, y: float) -> tuple[float, float]:
        iw, ih = self._image_size()
        return max(0.0, min(iw, x)), max(0.0, min(ih, y))

    def _inside_image(self, pos: QPointF) -> bool:
        return self._image_rect.contains(pos)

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

        visible = [item for item in self._items if self._is_paintable(item)]
        visible.sort(key=lambda it: (it.id == self._selected_id, it.kind == KIND_SKELETON))
        for item in visible:
            if item.id != self._selected_id:
                self._draw_item(painter, item, selected=False)
        selected = next((item for item in visible if item.id == self._selected_id), None)
        if selected is not None and self._is_visible(selected):
            self._draw_item(painter, selected, selected=True)
        self._draw_box_preview(painter)
        self._draw_place_hint(painter)
        if self._box_mode:
            self._draw_top_hint(painter, "按住左键拖动绘制新物体框（Esc 取消）")

    def _draw_box_preview(self, painter: QPainter) -> None:
        if not self._box_mode or self._box_start is None or self._box_current is None:
            return
        p1 = self._to_view(self._box_start.x(), self._box_start.y())
        p2 = self._to_view(self._box_current.x(), self._box_current.y())
        rect = QRectF(p1, p2).normalized()
        pen = QPen(QColor("#22d3ee"), 2.0, Qt.DashLine)
        painter.setPen(pen)
        painter.setBrush(QBrush(QColor(34, 211, 238, 40)))
        painter.drawRect(rect)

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
        return QColor(source_color_hex(item.source, item.kind))

    def _item_bbox_view_polygon(self, item: ReviewItem) -> Optional[QPolygonF]:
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
        if prefix_override is not None:
            prefix = f"{prefix_override} · "
        else:
            prefix = "" if normalize_source(item.source) == "mcrec" else f"{source_label(item.source)} · "
        caption = f"{prefix}{title}  {score_text}  {STATUS_LABELS.get(item.status, item.status)}"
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

    def _draw_place_hint(self, painter: QPainter) -> None:
        if not self._placing_joint:
            return
        obs_id, joint_index = self._placing_joint
        item = next((it for it in self._items if it.id == obs_id), None)
        if item is None:
            return
        name = self._schema.keypoint_name(joint_index) if self._schema else f"关节 {joint_index}"
        text = f"点击图像放置关节: {name}（Esc 取消）"
        font = QFont("Microsoft YaHei UI", 10)
        font.setBold(True)
        painter.setFont(font)
        metrics = QFontMetrics(font)
        w = metrics.horizontalAdvance(text) + 24
        h = metrics.height() + 12
        rect = QRectF((self.width() - w) / 2.0, 10.0, w, h)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QBrush(QColor(14, 116, 144, 230)))
        painter.drawRoundedRect(rect, 6, 6)
        painter.setPen(QColor("#ffffff"))
        painter.drawText(rect, Qt.AlignCenter, text)

    # ---------- hit testing ----------
    @staticmethod
    def _bbox_corners(bbox: list[float]) -> list[tuple[float, float]]:
        x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
        return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]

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

    def _hit_item(self, pt: QPointF) -> Optional[ReviewItem]:
        selected = next((it for it in self._items if it.id == self._selected_id), None)
        if selected is not None and self._is_visible(selected) and self._bbox_contains(selected, pt):
            return selected
        for item in reversed(self._items):
            if self._is_visible(item) and self._bbox_contains(item, pt):
                return item
        return None

    @staticmethod
    def _bbox_contains(item: ReviewItem, pt: QPointF) -> bool:
        x1, y1, x2, y2 = item.bbox[:4]
        return min(x1, x2) <= pt.x() <= max(x1, x2) and min(y1, y2) <= pt.y() <= max(y1, y2)

    # ---------- mouse interaction ----------
    def mousePressEvent(self, event) -> None:
        if event.button() != Qt.LeftButton or self._image is None or self._image.isNull():
            super().mousePressEvent(event)
            return
        self._update_layout()
        pos = event.position()
        if self._box_mode:
            if not self._inside_image(pos):
                return
            img_pt = self._to_image(pos)
            ix, iy = self._clamp_image(img_pt.x(), img_pt.y())
            self._box_start = QPointF(ix, iy)
            self._box_current = QPointF(ix, iy)
            self.update()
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

        hit = self._hit_item(img_pt)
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
            "changed": False,
        }

    def mouseMoveEvent(self, event) -> None:
        if self._box_mode and self._box_start is not None:
            self._update_layout()
            img_pt = self._to_image(event.position())
            ix, iy = self._clamp_image(img_pt.x(), img_pt.y())
            self._box_current = QPointF(ix, iy)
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
            corners = self._bbox_corners(drag["orig_bbox"])
            anchor = corners[(corner + 2) % 4]
            nx1 = min(anchor[0], ix)
            nx2 = max(anchor[0], ix)
            ny1 = min(anchor[1], iy)
            ny2 = max(anchor[1], iy)
            if nx2 - nx1 >= MIN_BOX_SIZE and ny2 - ny1 >= MIN_BOX_SIZE:
                item.bbox = [nx1, ny1, nx2, ny2]
                drag["changed"] = True
        elif drag["mode"] == "move":
            dx = ix - xs
            dy = iy - ys
            x1, y1, x2, y2 = drag["orig_bbox"]
            iw, ih = self._image_size()
            dx = max(-x1, min(iw - x2, dx))
            dy = max(-y1, min(ih - y2, dy))
            item.bbox = [x1 + dx, y1 + dy, x2 + dx, y2 + dy]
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
        if self._box_mode:
            start = self._box_start
            self._box_mode = False
            self._box_start = None
            self._box_current = None
            self.unsetCursor()
            if start is not None:
                self._update_layout()
                img_pt = self._to_image(event.position())
                ix, iy = self._clamp_image(img_pt.x(), img_pt.y())
                x1, x2 = sorted((start.x(), ix))
                y1, y2 = sorted((start.y(), iy))
                self.update()
                if x2 - x1 >= 2.0 and y2 - y1 >= 2.0:
                    self.boxDrawn.emit([x1, y1, x2, y2])
                    return
            self.update()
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
            }
            self.itemEdited.emit(item.id, payload)
        self.update()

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
        payload = {"bbox": list(item.bbox[:4]), "keypoints": copy.deepcopy(item.keypoints)}
        self.itemEdited.emit(item.id, payload)

    def _select(self, obs_id: Optional[str]) -> None:
        obs_id = obs_id or None
        if obs_id == self._selected_id:
            return
        self._selected_id = obs_id
        self.selectionChanged.emit(obs_id or "")
        self.update()

    def mouseDoubleClickEvent(self, event) -> None:
        # Double click on empty space clears the active joint placement.
        if self._placing_joint is not None:
            self.cancel_place_joint()
            return
        super().mouseDoubleClickEvent(event)
