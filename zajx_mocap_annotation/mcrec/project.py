# -*- coding: utf-8 -*-
"""Overlay project storage and resolved review items.

Raw MCRec model results stay untouched; human review state and geometry
corrections live in this overlay project and are written atomically.
"""
from __future__ import annotations

import copy
import json
import math
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

from .session import FrameBundle, MCRecSession

STATUS_PENDING = "pending"
STATUS_CONFIRMED = "confirmed"
STATUS_REJECTED = "rejected"
VALID_STATUSES = (STATUS_PENDING, STATUS_CONFIRMED, STATUS_REJECTED)
STATUS_LABELS = {
    STATUS_PENDING: "待确认",
    STATUS_CONFIRMED: "已确认",
    STATUS_REJECTED: "已弃用",
}

KIND_SKELETON = "skeleton"
KIND_OBJECT = "object"

PROJECT_VERSION = 1


class ProjectFormatError(ValueError):
    """Raised when an overlay project file is malformed."""


def skeleton_obs_id(frame_index: int, cam_id: int, person_id: Any, raw_index: int) -> str:
    return f"sk:{frame_index}:{cam_id}:{person_id}:{raw_index}"


def object_obs_id(frame_index: int, cam_id: int, track_id: Any, raw_index: int) -> str:
    return f"obj:{frame_index}:{cam_id}:{track_id}:{raw_index}"


def _round_bbox(bbox: list[float]) -> list[float]:
    return [round(float(v), 3) for v in bbox[:4]]


def _round_keypoints(keypoints: list[Optional[list[float]]]) -> list[Optional[list[float]]]:
    rounded: list[Optional[list[float]]] = []
    for point in keypoints:
        if point is None:
            rounded.append(None)
        else:
            rounded.append([round(float(point[0]), 3), round(float(point[1]), 3), round(float(point[2]), 4)])
    return rounded


def _round_polygon(points: list[Any]) -> list[list[float]]:
    rounded: list[list[float]] = []
    for point in points or []:
        if point is None:
            continue
        try:
            x, y = float(point[0]), float(point[1])
        except (TypeError, ValueError, IndexError):
            continue
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        rounded.append([round(x, 3), round(y, 3)])
    return rounded


def _same_bbox(a: Optional[list[float]], b: Optional[list[float]]) -> bool:
    if a is None or b is None or len(a) < 4 or len(b) < 4:
        return a is b or (a in (None, []) and b in (None, []))
    return all(abs(float(x) - float(y)) <= 0.0015 for x, y in zip(a[:4], b[:4]))


def _same_keypoints(a: Optional[list[Any]], b: Optional[list[Any]]) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None or len(a) != len(b):
        return False
    for pa, pb in zip(a, b):
        if pa is None and pb is None:
            continue
        if pa is None or pb is None:
            return False
        if abs(float(pa[0]) - float(pb[0])) > 0.0015 or abs(float(pa[1]) - float(pb[1])) > 0.0015:
            return False
    return True


def pad_keypoints(keypoints: Optional[list[Any]], size: int) -> list[Optional[list[float]]]:
    """Pad keypoints with ``None`` markers up to a schema's joint count."""
    points = [list(p) if p is not None else None for p in (keypoints or [])]
    while len(points) < size:
        points.append(None)
    return points


@dataclass
class ReviewItem:
    """A single resolved observation (skeleton or object) for one camera view."""

    id: str
    kind: str
    frame_index: int
    cam_id: int
    title: str
    bbox: list[float]
    raw_bbox: list[float]
    keypoints: Optional[list[Optional[list[float]]]] = None
    raw_keypoints: Optional[list[Optional[list[float]]]] = None
    score: Optional[float] = 0.0
    raw_label: Any = None
    local_id: Any = None
    angle_rad: float = 0.0
    raw_corners: list[list[float]] = field(default_factory=list)
    status: str = STATUS_PENDING
    edited: bool = False
    bbox_overridden: bool = False
    keypoints_overridden: bool = False
    class_name: Optional[str] = None
    source: str = "mcrec"
    is_extra: bool = False
    global_person_id: Any = None
    shape: str = "box"
    polygon: list[list[float]] = field(default_factory=list)

    @property
    def is_skeleton(self) -> bool:
        return self.kind == KIND_SKELETON

    @property
    def is_object(self) -> bool:
        return self.kind == KIND_OBJECT


class OverlayProject:
    """Human review overlay for one MCRec session."""

    def __init__(self, path: str, session_info: Optional[dict] = None):
        self.path = os.path.abspath(path)
        self.data: dict = {
            "version": PROJECT_VERSION,
            "session": copy.deepcopy(session_info) if session_info else {},
            "ui_state": {},
            "items": {},
            "extras": {},
            "batch_done": {},
            "actions": [],
            "next_action_seq": 1,
            "revision": 0,
            "next_extra_seq": 1,
        }
        if os.path.isfile(self.path):
            self._load()
        elif session_info:
            self.data["session"] = copy.deepcopy(session_info)

    def _load(self) -> None:
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError) as exc:
            raise ProjectFormatError(f"无法读取校对项目: {exc}") from exc
        if (
            not isinstance(data, dict)
            or not isinstance(data.get("items", {}), dict)
            or not isinstance(data.get("extras", {}), dict)
        ):
            raise ProjectFormatError("校对项目文件结构无效")
        self.data = data
        self.data.setdefault("version", PROJECT_VERSION)
        self.data.setdefault("session", {})
        self.data.setdefault("ui_state", {})
        self.data.setdefault("items", {})
        self.data.setdefault("extras", {})
        self.data.setdefault("batch_done", {})
        if not isinstance(self.data.get("actions"), list):
            self.data["actions"] = []
        self.data.setdefault("next_action_seq", 1 + len(self.data["actions"]))
        self.data.setdefault("revision", 0)
        self.data.setdefault("next_extra_seq", 1 + len(self.data["extras"]))

    @property
    def items(self) -> dict:
        return self.data["items"]

    @property
    def extras(self) -> dict:
        return self.data["extras"]

    @property
    def ui_state(self) -> dict:
        return self.data.setdefault("ui_state", {})

    @property
    def actions(self) -> list:
        return self.data.setdefault("actions", [])

    def add_action(self, class_name: str, cam_id: int, person_id: Any, start_frame: int, end_frame: int) -> dict:
        """Add an action clip over a raw skeleton track for DTW training/eval."""
        name = (class_name or "").strip()
        if not name:
            raise ValueError("动作类别不能为空")
        start, end = int(start_frame), int(end_frame)
        if start < 0 or end < start:
            raise ValueError("动作片段帧范围无效")
        seq = int(self.data.get("next_action_seq", 1))
        self.data["next_action_seq"] = seq + 1
        now = datetime.now().isoformat(timespec="seconds")
        action = {
            "id": f"action:{seq}",
            "class_name": name,
            "cam_id": int(cam_id),
            "person_id": person_id,
            "start_frame": start,
            "end_frame": end,
            "created_at": now,
            "updated_at": now,
        }
        self.actions.append(action)
        self._bump_revision()
        return action

    def remove_action(self, action_id: str) -> bool:
        before = len(self.actions)
        self.data["actions"] = [action for action in self.actions if action.get("id") != action_id]
        if len(self.data["actions"]) != before:
            self._bump_revision()
            return True
        return False

    def is_extra(self, obs_id: str) -> bool:
        return obs_id in self.extras

    def _bump_revision(self, entry: Optional[dict] = None) -> int:
        revision = int(self.data.get("revision", 0)) + 1
        self.data["revision"] = revision
        if entry is not None:
            entry["rev"] = revision
        return revision

    def item_revision(self, obs_id: str) -> int:
        if obs_id in self.extras:
            return int(self.extras[obs_id].get("rev", 0))
        entry = self.get_entry(obs_id)
        return int(entry.get("rev", 0)) if entry else 0

    def get_entry(self, obs_id: str) -> Optional[dict]:
        entry = self.items.get(obs_id)
        return entry if isinstance(entry, dict) else None

    def get_status(self, obs_id: str) -> str:
        if obs_id in self.extras:
            status = self.extras[obs_id].get("status")
            return status if status in VALID_STATUSES else STATUS_PENDING
        entry = self.get_entry(obs_id)
        status = entry.get("status") if entry else None
        return status if status in VALID_STATUSES else STATUS_PENDING

    def _prune(self, obs_id: str, entry: dict) -> None:
        has_override = (
            entry.get("bbox") is not None
            or entry.get("keypoints") is not None
            or entry.get("label_name") is not None
        )
        if entry.get("status", STATUS_PENDING) == STATUS_PENDING and not has_override:
            self.items.pop(obs_id, None)
        else:
            self.items[obs_id] = entry

    def apply_class_name(self, obs_id: str, name: str) -> None:
        """Set/clear a human or model class-name override for an object target."""
        clean = (name or "").strip()
        timestamp = datetime.now().isoformat(timespec="seconds")
        if obs_id in self.extras:
            entry = copy.deepcopy(self.extras[obs_id])
            entry["label_name"] = clean or entry.get("label_name")
            entry["updated_at"] = timestamp
            self._bump_revision(entry)
            self.extras[obs_id] = entry
            return
        entry = copy.deepcopy(self.get_entry(obs_id) or {})
        if clean:
            entry["label_name"] = clean
        else:
            entry.pop("label_name", None)
        entry["updated_at"] = timestamp
        self._bump_revision(entry)
        self._prune(obs_id, entry)

    def apply_status(self, obs_id: str, status: str) -> None:
        if status not in VALID_STATUSES:
            raise ValueError(f"unknown status: {status}")
        timestamp = datetime.now().isoformat(timespec="seconds")
        if obs_id in self.extras:
            entry = copy.deepcopy(self.extras[obs_id])
            entry["status"] = status
            entry["updated_at"] = timestamp
            self._bump_revision(entry)
            self.extras[obs_id] = entry
            return
        entry = copy.deepcopy(self.get_entry(obs_id) or {})
        entry["status"] = status
        entry["updated_at"] = timestamp
        self._bump_revision(entry)
        self._prune(obs_id, entry)

    def apply_geometry(
        self,
        obs_id: str,
        raw_bbox: Optional[list[float]],
        raw_keypoints: Optional[list[Any]],
        bbox: Optional[list[float]],
        keypoints: Optional[list[Any]],
        raw_has_keypoints: bool = True,
        source: Optional[str] = None,
    ) -> None:
        """Store geometry only where it differs from the raw model result."""
        if obs_id in self.extras:
            entry = copy.deepcopy(self.extras[obs_id])
            changed = not _same_bbox(bbox, entry.get("bbox"))
            if entry.get("kind") == KIND_SKELETON:
                changed = changed or not _same_keypoints(keypoints, entry.get("keypoints"))
            entry["bbox"] = _round_bbox(bbox or entry.get("bbox") or [0.0, 0.0, 0.0, 0.0])
            if entry.get("kind") == KIND_SKELETON:
                entry["keypoints"] = _round_keypoints(keypoints or [])
            entry["edited"] = bool(entry.get("edited")) or changed
            if source:
                entry["source"] = source
            entry["updated_at"] = datetime.now().isoformat(timespec="seconds")
            self._bump_revision(entry)
            self.extras[obs_id] = entry
            return

        entry = copy.deepcopy(self.get_entry(obs_id) or {})
        bbox_override = None if _same_bbox(bbox, raw_bbox) else _round_bbox(bbox or [])
        if keypoints is None and raw_keypoints is None:
            keypoints_override = None
        elif not raw_has_keypoints and keypoints is None:
            keypoints_override = None
        elif _same_keypoints(keypoints, raw_keypoints):
            keypoints_override = None
        else:
            keypoints_override = _round_keypoints(keypoints or [])

        if bbox_override is None:
            entry.pop("bbox", None)
        else:
            entry["bbox"] = bbox_override
        if keypoints_override is None:
            entry.pop("keypoints", None)
        else:
            entry["keypoints"] = keypoints_override

        entry["edited"] = bbox_override is not None or keypoints_override is not None
        entry["status"] = entry.get("status", STATUS_PENDING)
        if source:
            entry["source"] = source
        entry["updated_at"] = datetime.now().isoformat(timespec="seconds")
        self._bump_revision(entry)
        self._prune(obs_id, entry)

    def add_extra(
        self,
        kind: str,
        frame_index: int,
        cam_id: int,
        bbox: list[float],
        keypoints: Optional[list[Any]] = None,
        label: Any = None,
        label_name: Optional[str] = None,
        score: Optional[float] = None,
        source: str = "",
        title: Optional[str] = None,
        shape: str = "box",
        polygon: Optional[list[Any]] = None,
    ) -> str:
        """Add a model/human-created detection that has no raw MCRec observation."""
        if kind not in (KIND_OBJECT, KIND_SKELETON):
            raise ValueError(f"unknown extra kind: {kind}")
        shape_key = str(shape or "box").strip().lower()
        if shape_key not in ("box", "polygon", "rotated_box", "quad"):
            shape_key = "box"
        polygon_points = _round_polygon(polygon or [])
        if shape_key != "box" and len(polygon_points) < 3:
            raise ValueError("non-rectangle shape requires at least 3 points")
        seq = int(self.data.get("next_extra_seq", 1))
        self.data["next_extra_seq"] = seq + 1
        extra_id = f"extra:{kind}:{int(frame_index)}:{int(cam_id)}:{seq}"
        now = datetime.now().isoformat(timespec="seconds")
        entry = {
            "kind": kind,
            "frame_index": int(frame_index),
            "cam_id": int(cam_id),
            "bbox": _round_bbox(bbox),
            "shape": shape_key,
            "polygon": polygon_points if shape_key != "box" else None,
            "keypoints": _round_keypoints(keypoints) if kind == KIND_SKELETON and keypoints is not None else None,
            "label": label,
            "label_name": label_name,
            "score": score,
            "source": source,
            "status": STATUS_PENDING,
            "edited": False,
            "local_id": seq,
            "title": title,
            "created_at": now,
            "updated_at": now,
        }
        self._bump_revision(entry)
        self.extras[extra_id] = entry
        return extra_id

    def apply_extra_shape(
        self,
        obs_id: str,
        bbox: list[float],
        polygon: Optional[list[Any]] = None,
        shape: Optional[str] = None,
    ) -> None:
        """Update geometry of a manual polygon/rotated/quad (or box) extra."""
        if obs_id not in self.extras:
            return
        entry = copy.deepcopy(self.extras[obs_id])
        entry["bbox"] = _round_bbox(bbox)
        if shape:
            entry["shape"] = str(shape)
        if polygon is not None:
            entry["polygon"] = _round_polygon(polygon)
        entry["edited"] = True
        entry["updated_at"] = datetime.now().isoformat(timespec="seconds")
        self._bump_revision(entry)
        self.extras[obs_id] = entry

    def remove_extras(
        self,
        frame_index: int,
        cam_id: int,
        source: Optional[str] = None,
        keep_confirmed: bool = True,
        kind: Optional[str] = None,
    ) -> int:
        """Remove extra detections for a frame/camera, keeping confirmed ones by default."""
        removed = 0
        for extra_id in list(self.extras.keys()):
            entry = self.extras.get(extra_id) or {}
            if int(entry.get("frame_index", -1)) != int(frame_index) or int(entry.get("cam_id", -1)) != int(cam_id):
                continue
            if source is not None and entry.get("source") != source:
                continue
            if kind is not None and entry.get("kind") != kind:
                continue
            if keep_confirmed and entry.get("status") == STATUS_CONFIRMED:
                continue
            self.extras.pop(extra_id, None)
            removed += 1
        if removed:
            self._bump_revision()
        return removed

    def remove_extra(self, obs_id: str) -> bool:
        removed = self.extras.pop(obs_id, None) is not None
        if removed:
            self._bump_revision()
        return removed

    def reset_item(self, obs_id: str) -> None:
        if obs_id in self.extras:
            self.apply_status(obs_id, STATUS_PENDING)
            return
        self.items.pop(obs_id, None)

    def set_ui_state(self, **values: Any) -> None:
        self.ui_state.update(values)

    @staticmethod
    def batch_task_key(frame_index: int, cam_id: int) -> str:
        return f"{int(frame_index)}:{int(cam_id)}"

    def batch_done_keys(self, provider: str) -> set[str]:
        done = self.data.setdefault("batch_done", {})
        return set(done.get(provider, []) or [])

    def mark_batch_done(self, provider: str, frame_index: int, cam_id: int) -> None:
        done = self.data.setdefault("batch_done", {})
        keys = set(done.get(provider, []) or [])
        keys.add(self.batch_task_key(frame_index, cam_id))
        done[provider] = sorted(keys)

    def save(self) -> None:
        folder = os.path.dirname(self.path)
        if folder:
            os.makedirs(folder, exist_ok=True)
        tmp_path = self.path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, self.path)


def session_info(session: MCRecSession) -> dict:
    return {
        "name": session.name,
        "root": session.root,
        "total_frames": session.total_frames,
        "cameras": list(session.cameras),
        "topology": session.topology,
        "software_version": session.software_version,
    }


def _global_person_ids(frame: FrameBundle, cam_id: int) -> dict[Any, Any]:
    """Map per-camera 2D person_id -> MCIS 3D global person_id via camera_links."""
    mapping: dict[Any, Any] = {}
    for skeleton in frame.skeletons_3d:
        links = skeleton.camera_links or []
        if 0 <= cam_id < len(links):
            local_id = links[cam_id]
            try:
                if int(local_id) < 0:
                    continue
            except (TypeError, ValueError):
                pass
            mapping[local_id] = skeleton.person_id
    return mapping


def items_for_camera(frame: FrameBundle, cam_id: int, project: Optional[OverlayProject] = None) -> list[ReviewItem]:
    """Resolve raw detections with overlay edits/status for one camera."""
    items: list[ReviewItem] = []
    frame_index = frame.frame_index
    global_ids = _global_person_ids(frame, cam_id)

    for det in frame.poses_by_cam.get(cam_id, []):
        obs_id = skeleton_obs_id(frame_index, cam_id, det.person_id, det.raw_index)
        entry = project.get_entry(obs_id) if project else None
        raw_bbox = list(det.bbox)
        raw_kps = [list(p) if p is not None else None for p in det.keypoints]
        bbox = list(entry["bbox"]) if entry and entry.get("bbox") is not None else list(raw_bbox)
        if entry and entry.get("keypoints") is not None:
            keypoints = [list(p) if p is not None else None for p in entry["keypoints"]]
        else:
            keypoints = [list(p) if p is not None else None for p in raw_kps]
        confidences = [p[2] for p in keypoints if p is not None]
        score = sum(confidences) / len(confidences) if confidences else 0.0
        items.append(
            ReviewItem(
                id=obs_id,
                kind=KIND_SKELETON,
                frame_index=frame_index,
                cam_id=cam_id,
                title=f"person {det.person_id}",
                bbox=bbox,
                raw_bbox=raw_bbox,
                keypoints=keypoints,
                raw_keypoints=raw_kps,
                score=score,
                local_id=det.person_id,
                status=(entry.get("status") if entry else STATUS_PENDING) or STATUS_PENDING,
                edited=bool(entry.get("edited")) if entry else False,
                bbox_overridden=bool(entry and entry.get("bbox") is not None),
                keypoints_overridden=bool(entry and entry.get("keypoints") is not None),
                source=str(entry.get("source") or "mcrec") if entry else "mcrec",
                global_person_id=global_ids.get(det.person_id),
            )
        )

    for det in frame.objects_by_cam.get(cam_id, []):
        obs_id = object_obs_id(frame_index, cam_id, det.track_id, det.raw_index)
        entry = project.get_entry(obs_id) if project else None
        raw_bbox = list(det.aabb)
        bbox = list(entry["bbox"]) if entry and entry.get("bbox") is not None else list(raw_bbox)
        class_name = entry.get("label_name") if entry else None
        if not isinstance(class_name, str):
            fallback = det.raw.get("label_name") if isinstance(det.raw, dict) else None
            class_name = fallback if isinstance(fallback, str) else None
        if isinstance(class_name, str):
            class_name = class_name.strip() or None
        else:
            class_name = None
        display_label = class_name if class_name else det.label
        items.append(
            ReviewItem(
                id=obs_id,
                kind=KIND_OBJECT,
                frame_index=frame_index,
                cam_id=cam_id,
                title=f"object {display_label} #{det.track_id}",
                bbox=bbox,
                raw_bbox=raw_bbox,
                keypoints=None,
                raw_keypoints=None,
                score=float(det.confidence),
                raw_label=det.label,
                local_id=det.track_id,
                angle_rad=det.angle_rad,
                raw_corners=[list(c) for c in det.corners],
                status=(entry.get("status") if entry else STATUS_PENDING) or STATUS_PENDING,
                edited=bool(entry.get("edited")) if entry else False,
                bbox_overridden=bool(entry and entry.get("bbox") is not None),
                class_name=class_name,
                source=str(entry.get("source") or "mcrec") if entry else "mcrec",
            )
        )

    if project is not None:
        for extra_id, entry in project.extras.items():
            if int(entry.get("frame_index", -1)) != frame_index or int(entry.get("cam_id", -1)) != cam_id:
                continue
            kind = entry.get("kind")
            if kind not in (KIND_OBJECT, KIND_SKELETON):
                continue
            raw_bbox = list(entry.get("bbox") or [0.0, 0.0, 0.0, 0.0])
            class_name = entry.get("label_name")
            local_id = entry.get("local_id")
            if kind == KIND_SKELETON:
                raw_kps = [list(p) if p is not None else None for p in (entry.get("keypoints") or [])]
                keypoints: Optional[list[Optional[list[float]]]] = [list(p) if p is not None else None for p in raw_kps]
                title = str(entry.get("title") or f"person {local_id}")
                score = entry.get("score")
            else:
                raw_kps = None
                keypoints = None
                display_label = class_name if class_name not in (None, "") else entry.get("label")
                title = str(entry.get("title") or f"object {display_label} #{local_id}")
                score = entry.get("score")
            items.append(
                ReviewItem(
                    id=extra_id,
                    kind=kind,
                    frame_index=frame_index,
                    cam_id=cam_id,
                    title=title,
                    bbox=list(raw_bbox),
                    raw_bbox=list(raw_bbox),
                    keypoints=keypoints,
                    raw_keypoints=raw_kps,
                    score=float(score) if score is not None else None,
                    raw_label=entry.get("label"),
                    local_id=local_id,
                    angle_rad=0.0,
                    raw_corners=[],
                    status=str(entry.get("status") or STATUS_PENDING),
                    edited=bool(entry.get("edited")),
                    bbox_overridden=False,
                    keypoints_overridden=False,
                    class_name=str(class_name) if class_name not in (None, "") else None,
                    source=str(entry.get("source") or "extra"),
                    is_extra=True,
                    shape=str(entry.get("shape") or "box"),
                    polygon=[[float(v) for v in p[:2]] for p in (entry.get("polygon") or []) if isinstance(p, (list, tuple)) and len(p) >= 2],
                )
            )

    return items


def frame_status_counts(items: list[ReviewItem]) -> dict[str, int]:
    counts = {STATUS_PENDING: 0, STATUS_CONFIRMED: 0, STATUS_REJECTED: 0}
    for item in items:
        counts[item.status] = counts.get(item.status, 0) + 1
    return counts
