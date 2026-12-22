# -*- coding: utf-8 -*-
"""Similar-box search for bulk-rejecting repeated same-position false positives.

The on-site recording tracker repeatedly reports the same background spot
(ceiling lamp, glare, bracket) as a lantern in a fixed camera view. After a
human rejects a few of these, the remaining pending boxes at the same spot and
similar size can be rejected in one batch. Only same-camera object boxes are
matched; confirmed/rejected boxes are never modified by the batch.
"""
from __future__ import annotations

from typing import Iterable, Optional

from .project import KIND_OBJECT, OverlayProject, items_for_camera
from .session import MCRecSession

DEFAULT_IOU = 0.5
DEFAULT_CENTER_TOLERANCE = 0.03
DEFAULT_SIZE_RATIO = 1.8


def _xyxy(bbox) -> Optional[tuple[float, float, float, float]]:
    try:
        x1, y1, x2, y2 = (float(v) for v in list(bbox)[:4])
    except (TypeError, ValueError):
        return None
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    if x2 - x1 <= 0 or y2 - y1 <= 0:
        return None
    return x1, y1, x2, y2


def boxes_similar(
    bbox_a,
    bbox_b,
    image_width: float,
    image_height: float,
    *,
    iou_threshold: float = DEFAULT_IOU,
    center_tolerance: float = DEFAULT_CENTER_TOLERANCE,
    size_ratio_limit: float = DEFAULT_SIZE_RATIO,
) -> bool:
    """True when two boxes in the same camera view describe the same fixed spot.

    Similar = width/height ratios within ``size_ratio_limit`` AND
    (IoU >= ``iou_threshold`` OR normalized center distance <= ``center_tolerance``).
    """
    a = _xyxy(bbox_a)
    b = _xyxy(bbox_b)
    if a is None or b is None:
        return False
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    aw, ah = ax2 - ax1, ay2 - ay1
    bw, bh = bx2 - bx1, by2 - by1
    wr = aw / bw
    hr = ah / bh
    if wr > size_ratio_limit or wr < 1.0 / size_ratio_limit:
        return False
    if hr > size_ratio_limit or hr < 1.0 / size_ratio_limit:
        return False
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    iou = inter / max(1e-9, aw * ah + bw * bh - inter)
    if iou >= iou_threshold:
        return True
    if image_width <= 0 or image_height <= 0:
        return False
    dx = ((ax1 + ax2) - (bx1 + bx2)) / 2.0 / float(image_width)
    dy = ((ay1 + ay2) - (by1 + by2)) / 2.0 / float(image_height)
    return (dx * dx + dy * dy) ** 0.5 <= center_tolerance


def find_similar_objects(
    session: MCRecSession,
    project: OverlayProject,
    cam_id: int,
    bbox,
    *,
    statuses: Optional[Iterable[str]] = None,
    skip_ids: Optional[Iterable[str]] = None,
    iou_threshold: float = DEFAULT_IOU,
    center_tolerance: float = DEFAULT_CENTER_TOLERANCE,
    size_ratio_limit: float = DEFAULT_SIZE_RATIO,
) -> list[dict]:
    """All object boxes in ``cam_id`` (all frames) similar to ``bbox``.

    Returns dicts with id/frame_index/cam_id/bbox/status/title in frame order.
    ``statuses`` optionally restricts to given statuses (None = any status).
    """
    if session is None or project is None or cam_id not in session.cameras:
        return []
    status_filter = set(statuses) if statuses is not None else None
    skip = set(skip_ids or ())
    width = float(session.image_width or 640)
    height = float(session.image_height or 512)
    matches: list[dict] = []
    for frame_index in range(int(session.total_frames)):
        try:
            bundle = session.load_frame(frame_index)
        except (IndexError, OSError, ValueError):
            continue
        for item in items_for_camera(bundle, cam_id, project):
            if item.kind != KIND_OBJECT or item.id in skip:
                continue
            if status_filter is not None and item.status not in status_filter:
                continue
            if boxes_similar(
                bbox,
                item.bbox,
                width,
                height,
                iou_threshold=iou_threshold,
                center_tolerance=center_tolerance,
                size_ratio_limit=size_ratio_limit,
            ):
                matches.append(
                    {
                        "id": item.id,
                        "frame_index": int(frame_index),
                        "cam_id": int(cam_id),
                        "bbox": list(item.bbox),
                        "status": item.status,
                        "title": item.title,
                    }
                )
    return matches
