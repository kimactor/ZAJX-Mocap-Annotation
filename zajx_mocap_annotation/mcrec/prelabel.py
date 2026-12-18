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


def prepare_sapiens2_request(
    items: list[ReviewItem], project: Optional[OverlayProject] = None
) -> tuple[list[dict], dict[str, dict]]:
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
            "rev": project.item_revision(item.id) if project is not None else None,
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


def apply_sapiens2_result(
    project: OverlayProject, snapshot: dict, result, source: str = "sapiens2"
) -> tuple[int, int]:
    """Apply top-down pose keypoints to pending skeletons only.

    Also used for RTMPose / RTMW workers via ``source``. Returns
    ``(applied, skipped)``. Confirmed, rejected or already-removed targets are
    skipped so human decisions are never overwritten.
    """
    if not isinstance(result, dict):
        raise ValueError("姿态模型返回格式无效")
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
        if info.get("is_extra") and not project.is_extra(obs_id):
            skipped += 1
            continue
        snapshot_rev = info.get("rev")
        if snapshot_rev is not None and project.item_revision(obs_id) != snapshot_rev:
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
            source=source,
        )
        applied += 1
    return applied, skipped


def prepare_rtmo_snapshot(
    items: list[ReviewItem], project: Optional[OverlayProject] = None
) -> dict[str, dict]:
    """Snapshot pending raw skeleton targets for matching RTMO detections."""
    snapshot: dict[str, dict] = {}
    for item in items:
        if item.kind != KIND_SKELETON or item.status != STATUS_PENDING or item.is_extra:
            continue
        bbox = [float(v) for v in item.bbox[:4]]
        snapshot[item.id] = {
            "bbox": list(bbox),
            "raw_bbox": list(item.raw_bbox[:4]),
            "raw_keypoints": copy.deepcopy(item.raw_keypoints),
            "is_extra": False,
            "rev": project.item_revision(item.id) if project is not None else None,
        }
    return snapshot


def _bbox_iou(a: list[float], b: list[float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def apply_rtmo_result(
    project: OverlayProject,
    snapshot: dict,
    result,
    frame_index: int,
    cam_id: int,
) -> tuple[int, int, int, int]:
    """Apply RTMO one-stage detections.

    Detections matching pending raw skeletons update those skeletons (source
    ``rtmo``); unmatched detections become new pending skeleton extras.
    Returns ``(updated, added_extras, removed_old_extras, skipped_targets)``.
    """
    if not isinstance(result, dict):
        raise ValueError("RTMO 返回格式无效")
    removed = project.remove_extras(frame_index, cam_id, source="rtmo", keep_confirmed=True, kind=KIND_SKELETON)
    detections: list[tuple[list[float], list[Optional[list[float]]], Optional[float]]] = []
    for det in result.get("detections") or []:
        if not isinstance(det, dict):
            continue
        bbox = _normalize_box(det.get("bbox"))
        if bbox is None:
            continue
        clean_box = _clean_keypoints(det.get("keypoints") or [])
        clean_box = pad_keypoints(clean_box, 17)[:17]
        if not any(p is not None and float(p[2]) > 0 for p in clean_box):
            continue
        detections.append((bbox, clean_box, _optional_score(det.get("score"))))

    used: set[int] = set()
    updated = 0
    skipped = 0
    for obs_id, info in snapshot.items():
        if project.get_status(obs_id) != STATUS_PENDING:
            skipped += 1
            continue
        snapshot_rev = info.get("rev")
        if snapshot_rev is not None and project.item_revision(obs_id) != snapshot_rev:
            skipped += 1
            continue
        target_bbox = info["bbox"]
        best_index = -1
        best_iou = 0.0
        for index, (det_bbox, _kp, _score) in enumerate(detections):
            if index in used:
                continue
            iou = _bbox_iou(target_bbox, det_bbox)
            if iou > best_iou:
                best_iou = iou
                best_index = index
        if best_index < 0 or best_iou < 0.2:
            # Fallback: unmatched target with similar center inside box.
            tx = (target_bbox[0] + target_bbox[2]) * 0.5
            ty = (target_bbox[1] + target_bbox[3]) * 0.5
            for index, (det_bbox, _kp, _score) in enumerate(detections):
                if index in used:
                    continue
                if det_bbox[0] <= tx <= det_bbox[2] and det_bbox[1] <= ty <= det_bbox[3]:
                    best_index = index
                    break
        if best_index < 0:
            continue
        used.add(best_index)
        _det_bbox, clean_points, _score = detections[best_index]
        raw_for_compare = pad_keypoints(info["raw_keypoints"], len(clean_points))
        project.apply_geometry(
            obs_id,
            info["raw_bbox"],
            raw_for_compare,
            info["bbox"],
            clean_points,
            raw_has_keypoints=True,
            source="rtmo",
        )
        updated += 1

    added = 0
    for index, (det_bbox, clean_points, det_score) in enumerate(detections):
        if index in used:
            continue
        valid_scores = [float(p[2]) for p in clean_points if p is not None and float(p[2]) > 0]
        score = det_score if det_score is not None else (sum(valid_scores) / len(valid_scores) if valid_scores else None)
        seq = int(project.data.get("next_extra_seq", 1))
        project.add_extra(
            KIND_SKELETON,
            frame_index,
            cam_id,
            det_bbox,
            keypoints=clean_points,
            label=0,
            label_name="person",
            score=score,
            source="rtmo",
            title=f"person RTMO #{seq}",
        )
        added += 1
    return updated, added, removed, skipped


def _normalize_box(raw_bbox) -> Optional[list[float]]:
    if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) < 4:
        return None
    try:
        x1, y1, x2, y2 = [float(v) for v in raw_bbox[:4]]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    if x2 - x1 <= 0.5 or y2 - y1 <= 0.5:
        return None
    return [x1, y1, x2, y2]


def _optional_score(value) -> Optional[float]:
    if value is None:
        return None
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(score):
        return None
    return score


def apply_detection_extras(
    project: OverlayProject,
    boxes: list,
    frame_index: int,
    cam_id: int,
    source: str,
    categories: Optional[list[str]] = None,
) -> tuple[int, int]:
    """Replace unconfirmed object extras of one source with new boxes.

    ``categories`` preserves LocateAnything's query-order label indices;
    without it (YOLO detection) the model's ``class_id``/``label`` are used.
    """
    removed = project.remove_extras(frame_index, cam_id, source=source, keep_confirmed=True, kind=KIND_OBJECT)
    label_index: dict[str, int] = {}
    label_names: dict[int, str] = {}
    if categories is not None:
        for index, category in enumerate(categories):
            key = category.casefold()
            if key not in label_index:
                label_index[key] = index
                label_names[index] = category
    next_index = len(categories) if categories is not None else 0
    added = 0
    for box in boxes or []:
        if not isinstance(box, dict):
            continue
        bbox = _normalize_box(box.get("bbox"))
        if bbox is None:
            continue
        label_text = str(box.get("label") or "").strip() or "object"
        if categories is not None:
            key = label_text.casefold()
            index = label_index.get(key)
            if index is None:
                index = next_index
                next_index += 1
                label_index[key] = index
                label_names[index] = label_text
            name = label_names.get(index, label_text)
        else:
            try:
                index = int(box.get("class_id", 0))
            except (TypeError, ValueError):
                index = 0
            name = label_text
            label_names.setdefault(index, name)
        project.add_extra(
            KIND_OBJECT,
            frame_index,
            cam_id,
            bbox,
            label=index,
            label_name=name,
            score=_optional_score(box.get("confidence")),
            source=source,
        )
        added += 1
    return added, removed


def apply_locateanything_result(
    project: OverlayProject,
    result,
    frame_index: int,
    cam_id: int,
    categories: list[str],
) -> tuple[int, int]:
    """Add LocateAnything boxes as pending object extras (replacing prior unconfirmed ones)."""
    if not isinstance(result, dict):
        raise ValueError("LocateAnything 返回格式无效")
    return apply_detection_extras(project, result.get("boxes") or [], frame_index, cam_id, "locateanything", categories)


def apply_yolo_detect_result(project: OverlayProject, result, frame_index: int, cam_id: int) -> tuple[int, int]:
    if not isinstance(result, dict):
        raise ValueError("YOLO 检测返回格式无效")
    return apply_detection_extras(project, result.get("boxes") or [], frame_index, cam_id, "yolo_detect")


def apply_yolo_pose_result(project: OverlayProject, result, frame_index: int, cam_id: int) -> tuple[int, int, int]:
    """Replace unconfirmed YOLO pose skeleton extras with new pose suggestions."""
    if not isinstance(result, dict):
        raise ValueError("YOLO 姿态返回格式无效")
    detections = result.get("detections") or []
    removed = project.remove_extras(frame_index, cam_id, source="yolo_pose", keep_confirmed=True, kind=KIND_SKELETON)
    added = 0
    skipped = 0
    for det in detections:
        if not isinstance(det, dict):
            skipped += 1
            continue
        bbox = _normalize_box(det.get("bbox"))
        if bbox is None:
            skipped += 1
            continue
        clean_points = _clean_keypoints(det.get("keypoints") or [])
        if not any(point is not None and float(point[2]) > 0 for point in clean_points):
            skipped += 1
            continue
        try:
            label = int(det.get("class_id", 0))
        except (TypeError, ValueError):
            label = 0
        label_name = str(det.get("label") or "person")
        project.add_extra(
            KIND_SKELETON,
            frame_index,
            cam_id,
            bbox,
            keypoints=clean_points,
            label=label,
            label_name=label_name,
            score=_optional_score(det.get("confidence")),
            source="yolo_pose",
        )
        added += 1
    return added, removed, skipped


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
