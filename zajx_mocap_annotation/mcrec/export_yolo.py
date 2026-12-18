# -*- coding: utf-8 -*-
"""Export human-confirmed MCRec labels to YOLO detection / pose datasets.

Only overlay items with status ``confirmed`` are exported. Pending and
rejected prelabels are ignored. Splits are made by frame index (all cameras of
one frame stay on the same side) using a chronological holdout to avoid
adjacent-frame leakage.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Optional

from .project import (
    KIND_OBJECT,
    KIND_SKELETON,
    STATUS_CONFIRMED,
    OverlayProject,
    ReviewItem,
    items_for_camera,
    pad_keypoints,
)
from .session import MCRecSession
from .skeletons import SkeletonSchema

COCO17_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]
COCO17_FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
EXPORT_TASKS = ("detect", "pose")
_MANAGED_NAMES = ("images", "labels", "data.yaml", "data-pose.yaml")


class ExportError(RuntimeError):
    """Raised when a YOLO export cannot be completed."""


@dataclass
class ExportResult:
    task: str
    out_dir: str
    yaml_path: str
    train_images: int
    val_images: int
    instances: int
    class_names: list[str] = field(default_factory=list)
    kpt_shape: Optional[list[int]] = None
    skipped_items: int = 0
    missing_images: int = 0
    exported_frames: int = 0
    val_frames: int = 0
    val_ratio: float = 0.0
    label_map: dict[str, int] = field(default_factory=dict)


@dataclass
class _TargetGroup:
    frame_index: int
    cam_id: int
    image_path: str
    items: list[ReviewItem]


@dataclass
class _ExportEntry:
    frame_index: int
    cam_id: int
    image_path: str
    rows: list[str]
    split: str = "train"


def _normalize_task(task: str) -> str:
    value = (task or "").strip().lower()
    if value in ("detect", "detection", "det"):
        return "detect"
    if value in ("pose", "keypoints", "keypoint", "kpt"):
        return "pose"
    raise ExportError(f"不支持的 YOLO 导出任务: {task}")


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _normalize_bbox(bbox: list[float], width: float, height: float) -> Optional[tuple[float, float, float, float]]:
    if bbox is None or len(bbox) < 4 or width <= 0 or height <= 0:
        return None
    x1, x2 = sorted((float(bbox[0]), float(bbox[2])))
    y1, y2 = sorted((float(bbox[1]), float(bbox[3])))
    if not all(math.isfinite(v) for v in (x1, x2, y1, y2)):
        return None
    x1 = max(0.0, min(width, x1))
    x2 = max(0.0, min(width, x2))
    y1 = max(0.0, min(height, y1))
    y2 = max(0.0, min(height, y2))
    w = (x2 - x1) / width
    h = (y2 - y1) / height
    if w <= 1e-6 or h <= 1e-6:
        return None
    cx = (x1 + x2) / 2.0 / width
    cy = (y1 + y2) / 2.0 / height
    return _clamp01(cx), _clamp01(cy), _clamp01(w), _clamp01(h)


def _format_bbox(bbox: list[float], width: float, height: float) -> Optional[str]:
    normalized = _normalize_bbox(bbox, width, height)
    if normalized is None:
        return None
    cx, cy, w, h = normalized
    return f"{cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def _class_id_from_label(label, fallback: int = 0) -> Optional[int]:
    if label is None:
        return fallback
    try:
        value = float(label)
    except (TypeError, ValueError):
        return None
    if value < 0 or int(value) != value:
        return None
    return int(value)


def _format_keypoints(keypoints: list, kpt_count: int, width: float, height: float, visible_threshold: float) -> tuple[str, int]:
    padded = pad_keypoints(keypoints, kpt_count)[:kpt_count]
    tokens: list[str] = []
    present = 0
    for point in padded:
        if point is None:
            tokens.extend(("0.000000", "0.000000", "0"))
            continue
        try:
            x = float(point[0])
            y = float(point[1])
            confidence = float(point[2]) if len(point) >= 3 else 0.0
        except (TypeError, ValueError, IndexError):
            tokens.extend(("0.000000", "0.000000", "0"))
            continue
        if confidence <= 0.0 or not all(math.isfinite(v) for v in (x, y, confidence)):
            tokens.extend(("0.000000", "0.000000", "0"))
            continue
        nx = _clamp01(x / width)
        ny = _clamp01(y / height)
        visibility = 2 if confidence >= visible_threshold else 1
        tokens.extend((f"{nx:.6f}", f"{ny:.6f}", str(visibility)))
        present += 1
    return " ".join(tokens), present


def _prepare_out_dir(out_dir: str, overwrite: bool) -> None:
    out_dir = os.path.abspath(out_dir)
    if os.path.isdir(out_dir) and os.listdir(out_dir):
        if not overwrite:
            raise ExportError(f"导出目录非空: {out_dir}（如需覆盖请确认）")
        foreign = [name for name in os.listdir(out_dir) if name not in _MANAGED_NAMES]
        if foreign:
            raise ExportError(f"导出目录包含非本工具生成的文件，拒绝覆盖: {', '.join(foreign[:5])}")
        for name in ("images", "labels"):
            path = os.path.join(out_dir, name)
            if os.path.isdir(path):
                shutil.rmtree(path)
            elif os.path.isfile(path):
                os.remove(path)
        for name in ("data.yaml", "data-pose.yaml"):
            path = os.path.join(out_dir, name)
            if os.path.isfile(path):
                os.remove(path)
    elif os.path.isfile(out_dir):
        raise ExportError(f"导出目标不是目录: {out_dir}")
    os.makedirs(out_dir, exist_ok=True)


def _collect_groups(
    session: MCRecSession,
    project: OverlayProject,
    task: str,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> list[_TargetGroup]:
    groups: list[_TargetGroup] = []
    total = max(1, session.total_frames)
    for frame_index in range(session.total_frames):
        if progress_cb and frame_index % 50 == 0:
            progress_cb(frame_index, total, f"扫描已确认标注: 帧 {frame_index}/{session.total_frames}")
        frame = session.load_frame(frame_index)
        for cam_id in session.cameras:
            selected: list[ReviewItem] = []
            for item in items_for_camera(frame, cam_id, project):
                if item.status != STATUS_CONFIRMED:
                    continue
                if task == "detect" and item.kind == KIND_OBJECT:
                    selected.append(item)
                elif task == "pose" and item.kind == KIND_SKELETON:
                    selected.append(item)
            if selected:
                groups.append(
                    _TargetGroup(
                        frame_index=frame_index,
                        cam_id=cam_id,
                        image_path=session.image_path(cam_id, frame_index),
                        items=selected,
                    )
                )
    return groups


def _build_entries(
    groups: list[_TargetGroup],
    task: str,
    schema: Optional[SkeletonSchema],
    width: float,
    height: float,
    visible_threshold: float,
) -> tuple[list[_ExportEntry], list[str], dict[str, int], Optional[int], int, int]:
    entries: list[_ExportEntry] = []
    skipped = 0
    missing_images = 0
    label_map: dict[str, int] = {}
    kpt_count: Optional[int] = None
    pending_entries: list[tuple[_TargetGroup, list[tuple[str, str]]]] = []

    if task == "pose":
        kpt_count = schema.kpt_count if schema else 0
        for group in groups:
            for item in group.items:
                kpt_count = max(kpt_count, len(item.keypoints or []))
        kpt_count = kpt_count or 17

    for group in groups:
        rows: list[str] = []
        if task == "detect":
            raw_rows: list[tuple[str, str]] = []
            for item in group.items:
                class_name = (item.class_name or "").strip()
                if not class_name:
                    raw_class = _class_id_from_label(item.raw_label, fallback=None)
                    if raw_class is None:
                        skipped += 1
                        continue
                    class_name = f"class_{raw_class}"
                bbox_text = _format_bbox(item.bbox, width, height)
                if bbox_text is None:
                    skipped += 1
                    continue
                raw_rows.append((class_name, bbox_text))
            if not raw_rows:
                continue
            pending_entries.append((group, raw_rows))
        else:
            for item in group.items:
                bbox_text = _format_bbox(item.bbox, width, height)
                if bbox_text is None:
                    skipped += 1
                    continue
                kp_text, present = _format_keypoints(
                    item.keypoints or [], int(kpt_count), width, height, visible_threshold
                )
                if present == 0:
                    skipped += 1
                    continue
                rows.append(f"0 {bbox_text} {kp_text}")
            if not rows:
                continue
            if not os.path.isfile(group.image_path):
                missing_images += 1
                continue
            entries.append(_ExportEntry(group.frame_index, group.cam_id, group.image_path, rows))

    if task == "detect":
        # Merge classes by display name so raw labels, manual renames and model
        # extras with the same class name share one YOLO class id.
        class_names = sorted(
            {name for _, raw_rows in pending_entries for name, _ in raw_rows},
            key=lambda value: (value.casefold(), value),
        )
        label_map = {name: index for index, name in enumerate(class_names)}
        for group, raw_rows in pending_entries:
            if not os.path.isfile(group.image_path):
                missing_images += 1
                continue
            rows = [f"{label_map[name]} {bbox_text}" for name, bbox_text in raw_rows]
            entries.append(_ExportEntry(group.frame_index, group.cam_id, group.image_path, rows))
    else:
        class_names = ["person"]

    return entries, class_names, label_map, kpt_count, skipped, missing_images


def _apply_split(entries: list[_ExportEntry], val_ratio: float) -> int:
    frame_ids = sorted({entry.frame_index for entry in entries})
    val_frames: set[int] = set()
    if val_ratio > 0 and len(frame_ids) >= 2:
        ratio = min(max(float(val_ratio), 0.0), 0.9)
        n_val = max(1, int(round(len(frame_ids) * ratio)))
        n_val = min(n_val, len(frame_ids) - 1)
        val_frames = set(frame_ids[-n_val:])
    for entry in entries:
        entry.split = "val" if entry.frame_index in val_frames else "train"
    return len(val_frames)


_YAML_PLAIN_RE = re.compile(r"^[A-Za-z0-9_\u0080-\uffff][A-Za-z0-9_.\-\u0080-\uffff ]*$")


def _yaml_class_name(name: str) -> str:
    """Emit plain YAML scalars for normal names and JSON-quote unsafe ones."""
    if _YAML_PLAIN_RE.match(name) and name.strip() == name:
        return name
    return json.dumps(name, ensure_ascii=False)


def _write_yaml(
    out_dir: str,
    task: str,
    class_names: list[str],
    kpt_count: int,
    add_flip_idx: bool,
) -> str:
    filename = "data.yaml" if task == "detect" else "data-pose.yaml"
    yaml_path = os.path.join(out_dir, filename)
    images_train = os.path.join(out_dir, "images", "train").replace("\\", "/")
    images_val = os.path.join(out_dir, "images", "val").replace("\\", "/")
    lines = [
        "# Generated by ZAJX Mocap Annotation MCRec review export",
        f"# created_at: {datetime.now().isoformat(timespec='seconds')}",
        f"train: {images_train}",
        f"val: {images_val}",
        f"nc: {len(class_names)}",
        "names:",
    ]
    for index, name in enumerate(class_names):
        lines.append(f"  {index}: {_yaml_class_name(name)}")
    if task == "pose":
        lines.append(f"kpt_shape: [{kpt_count}, 3]")
        if add_flip_idx:
            lines.append(f"flip_idx: {COCO17_FLIP_IDX}")
    with open(yaml_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    return yaml_path


def export_yolo_dataset(
    session: MCRecSession,
    project: OverlayProject,
    out_dir: str,
    task: str,
    schema: Optional[SkeletonSchema] = None,
    val_ratio: float = 0.2,
    visible_threshold: float = 0.5,
    overwrite: bool = False,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> ExportResult:
    """Export confirmed skeleton/object labels as a YOLO dataset.

    ``task`` is ``"detect"`` (confirmed objects) or ``"pose"`` (confirmed
    skeletons). Images and labels are written under ``images/{train,val}`` and
    ``labels/{train,val}`` together with ``data.yaml`` / ``data-pose.yaml``.
    """
    if not isinstance(project, OverlayProject):
        raise ExportError("无效的校对项目")
    task = _normalize_task(task)
    out_dir = os.path.abspath(out_dir)
    width, height = float(session.image_width), float(session.image_height)
    if width <= 0 or height <= 0:
        raise ExportError("会话缺少有效的图像宽高信息 (image_width/image_height)")

    groups = _collect_groups(session, project, task, progress_cb)
    entries, class_names, label_map, kpt_count, skipped, missing_images = _build_entries(
        groups, task, schema, width, height, visible_threshold
    )
    if not entries:
        raise ExportError("没有可导出的已确认标注。请先在骨架或物体上点击“确认”。")

    _prepare_out_dir(out_dir, overwrite)
    val_frame_count = _apply_split(entries, val_ratio)
    for split in ("train", "val"):
        os.makedirs(os.path.join(out_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "labels", split), exist_ok=True)

    total = max(1, len(entries))
    train_images = 0
    val_images = 0
    instances = 0
    for index, entry in enumerate(entries):
        if progress_cb:
            progress_cb(index, total, f"写 YOLO 数据集: {index + 1}/{total}")
        ext = os.path.splitext(entry.image_path)[1].lower() or f".{session.image_format}"
        stem = f"frame_{entry.frame_index:06d}_cam{entry.cam_id}"
        image_dst = os.path.join(out_dir, "images", entry.split, stem + ext)
        label_dst = os.path.join(out_dir, "labels", entry.split, stem + ".txt")
        try:
            shutil.copyfile(entry.image_path, image_dst)
            with open(label_dst, "w", encoding="utf-8", newline="\n") as f:
                f.write("\n".join(entry.rows) + "\n")
        except OSError as exc:
            raise ExportError(f"写入导出文件失败: {exc}") from exc
        if entry.split == "val":
            val_images += 1
        else:
            train_images += 1
        instances += len(entry.rows)

    add_flip_idx = bool(
        task == "pose"
        and kpt_count == 17
        and schema is not None
        and [kp.name for kp in schema.keypoints] == COCO17_NAMES
    )
    yaml_path = _write_yaml(out_dir, task, class_names, kpt_count or 0, add_flip_idx)
    if progress_cb:
        progress_cb(total, total, "YOLO 数据集导出完成")

    return ExportResult(
        task=task,
        out_dir=out_dir,
        yaml_path=yaml_path,
        train_images=train_images,
        val_images=val_images,
        instances=instances,
        class_names=class_names,
        kpt_shape=[kpt_count, 3] if task == "pose" and kpt_count else None,
        skipped_items=skipped,
        missing_images=missing_images,
        exported_frames=len({entry.frame_index for entry in entries}),
        val_frames=val_frame_count,
        val_ratio=float(val_ratio),
        label_map=label_map,
    )
