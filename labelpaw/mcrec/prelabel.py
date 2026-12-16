# -*- coding: utf-8 -*-
"""Shared overlay updates for AI pre-annotation (single-frame and batch)."""
from __future__ import annotations

import copy
import math
from typing import Optional

from .project import (
    KIND_OBJECT,
    KIND_SKELETON,
    STATUS_PENDING,
    OverlayProject,
    ReviewItem,
    pad_keypoints,
)


def prepare_sapiens2_request(items: list[ReviewItem]) -> tuple[list[dict], dict[str, dict]]:
    """Collect pending skeleton targets and the snapshot needed to apply results."""
    pending = [it for it in items if it.kind == KIND_SKELETON and it.status == STATUS_PENDING]
    instances: list[dict] = []
    snapshot: dict[str, dict] = {}
    for item in pending:
        bbox = [float(v) for v in item.bbox[:4]]
        instances.append({"id": item.id, "bbox": bbox})
        snapshot[item.id] = {
            "bbox": list(bbox),
            "raw_bbox": list(item.raw_bbox[:4]),
            "raw_keypoints": copy.deepcopy(item.raw_keypoints),
            "is_extra": item.is_extra,
        }
    return instances, snapshot


def _clean_keypoints(raw_points) -> list[Optional[list[float]]]:
    clean: list[Optional[list[float]]] = []
    for point in raw_points or []:
        if point is None:
            clean.append(None)
            continue
        try:
            x, y = float(point[0]), float(point[1])
            confidence = float(point[2]) if len(point) >= 3 else 1.0
        except (TypeError, ValueError, IndexError):
            clean.append(None)
            continue
        clean.append([x, y, confidence])
    return clean


def apply_sapiens2_result(project: OverlayProject, snapshot: dict, result) -> tuple[int, int]:
    """Apply Sapiens2 keypoints to pending skeletons only.

    Returns ``(applied, skipped)``. Confirmed, rejected or already-removed
    targets are skipped so human decisions are never overwritten.
    """
    if not isinstance(result, dict):
        raise ValueError("Sapiens2 返回格式无效")
    instances = result.get("instances") or []
    applied = 0
    skipped = 0
    for instance in instances:
        if not isinstance(instance, dict):
            continue
        obs_id = str(instance.get("id") or "")
        info = snapshot.get(obs_id)
        raw_points = instance.get("keypoints") or []
        if info is None or not raw_points:
            continue
        if project.get_status(obs_id) != STATUS_PENDING:
            skipped += 1
            continue
        clean_points = _clean_keypoints(raw_points)
        if not any(point is not None for point in clean_points):
            skipped += 1
            continue
        raw_for_compare = None
        if not info["is_extra"]:
            raw_for_compare = pad_keypoints(info["raw_keypoints"], len(clean_points))
        project.apply_geometry(
            obs_id,
            info["raw_bbox"],
            raw_for_compare,
            info["bbox"],
            clean_points,
            raw_has_keypoints=True,
            source="sapiens2",
        )
        applied += 1
    return applied, skipped


def apply_locateanything_result(
    project: OverlayProject,
    result,
    frame_index: int,
    cam_id: int,
    categories: list[str],
) -> tuple[int, int]:
    """Add LocateAnything boxes as pending object extras.

    Previous unconfirmed LocateAnything extras for this frame/camera are
    removed first; confirmed extras are kept. Returns ``(added, removed)``.
    """
    if not isinstance(result, dict):
        raise ValueError("LocateAnything 返回格式无效")
    boxes = result.get("boxes") or []
    removed = project.remove_extras(
        frame_index, cam_id, source="locateanything", keep_confirmed=True, kind=KIND_OBJECT
    )
    label_index: dict[str, int] = {}
    label_names: dict[int, str] = {}
    for index, category in enumerate(categories):
        key = category.casefold()
        if key not in label_index:
            label_index[key] = index
            label_names[index] = category
    next_index = len(categories)
    added = 0
    for box in boxes:
        if not isinstance(box, dict):
            continue
        raw_bbox = box.get("bbox")
        if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) < 4:
            continue
        try:
            x1, y1, x2, y2 = [float(v) for v in raw_bbox[:4]]
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
            continue
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        if x2 - x1 <= 0.5 or y2 - y1 <= 0.5:
            continue
        label_text = str(box.get("label") or "").strip() or "object"
        key = label_text.casefold()
        index = label_index.get(key)
        if index is None:
            index = next_index
            next_index += 1
            label_index[key] = index
            label_names[index] = label_text
        project.add_extra(
            KIND_OBJECT,
            frame_index,
            cam_id,
            [x1, y1, x2, y2],
            label=index,
            label_name=label_names.get(index, label_text),
            score=None,
            source="locateanything",
        )
        added += 1
    return added, removed


def categories_from_text(raw: str) -> list[str]:
    import re

    return [part.strip() for part in re.split(r"</c>|[,，、]", raw or "") if part.strip()]


def default_batch_frame_range(current: int, total_frames: int, span: int = 30) -> tuple[int, int]:
    """Reasonable default range: current frame plus the next ``span - 1`` frames."""
    if total_frames <= 0:
        return 0, 0
    start = max(0, min(int(current), total_frames - 1))
    end = min(total_frames - 1, start + max(1, int(span)) - 1)
    return start, end
