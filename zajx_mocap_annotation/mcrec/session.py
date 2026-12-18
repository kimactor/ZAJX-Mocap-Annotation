# -*- coding: utf-8 -*-
"""Read-only access to MCRec multi-camera recording directories.

A session contains synchronized image frames for several cameras and per-frame
model output (``skeleton/frame_XXXXXX.json`` and optional
``object/frame_XXXXXX.json``). Raw files are never modified here.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Optional


class MCRecFormatError(ValueError):
    """Raised when a directory is not a readable MCRec recording."""


@dataclass
class PoseDetection:
    person_id: Any
    bbox: list[float]
    keypoints: list[Optional[list[float]]]
    raw_index: int = 0
    raw: dict = field(default_factory=dict, repr=False)


@dataclass
class ObjectDetection:
    track_id: Any
    label: Any
    confidence: float
    aabb: list[float]
    angle_rad: float = 0.0
    corners: list[list[float]] = field(default_factory=list)
    width: float = 0.0
    height: float = 0.0
    raw_index: int = 0
    raw: dict = field(default_factory=dict, repr=False)


@dataclass
class Skeleton3D:
    person_id: Any
    joints: list[dict]
    camera_links: list[Any] = field(default_factory=list)
    raw: dict = field(default_factory=dict, repr=False)


@dataclass
class Object3D:
    track_id: Any = None
    raw: dict = field(default_factory=dict, repr=False)


@dataclass
class SourceFrame:
    cam_id: int
    frame_id: Any
    timestamp: Any


@dataclass
class FrameBundle:
    frame_index: int
    poses_by_cam: dict[int, list[PoseDetection]] = field(default_factory=dict)
    skeletons_3d: list[Skeleton3D] = field(default_factory=list)
    objects_by_cam: dict[int, list[ObjectDetection]] = field(default_factory=dict)
    objects_3d: list[Object3D] = field(default_factory=list)
    reconstruction_status: str = ""
    object_status: str = ""
    detected_person_count: int = 0
    detected_object_count: int = 0
    source_frames: dict[int, SourceFrame] = field(default_factory=dict)
    has_skeleton_file: bool = False
    has_object_file: bool = False


def _read_json(path: str) -> Optional[dict]:
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _normalize_keypoints(raw_points: Any) -> list[Optional[list[float]]]:
    points: list[Optional[list[float]]] = []
    if not isinstance(raw_points, list):
        return points
    for item in raw_points:
        if isinstance(item, dict):
            x, y = item.get("x"), item.get("y")
            if x is None or y is None or not math.isfinite(_as_float(x, float("nan"))) or not math.isfinite(_as_float(y, float("nan"))):
                points.append(None)
                continue
            points.append([float(x), float(y), _as_float(item.get("c", item.get("confidence", 0.0)))])
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            x, y = item[0], item[1]
            if x is None or y is None:
                points.append(None)
                continue
            c = item[2] if len(item) >= 3 else 0.0
            points.append([float(x), float(y), _as_float(c)])
        else:
            points.append(None)
    return points


def _normalize_bbox(raw: Any) -> list[float]:
    if isinstance(raw, (list, tuple)) and len(raw) >= 4:
        return [float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3])]
    return [0.0, 0.0, 0.0, 0.0]


def _normalize_corners(raw: Any) -> list[list[float]]:
    corners: list[list[float]] = []
    if not isinstance(raw, (list, tuple)):
        return corners
    for pt in raw:
        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
            corners.append([float(pt[0]), float(pt[1])])
        elif isinstance(pt, dict) and "x" in pt and "y" in pt:
            corners.append([float(pt["x"]), float(pt["y"])])
    return corners


def _parse_poses(data: dict) -> dict[int, list[PoseDetection]]:
    result: dict[int, list[PoseDetection]] = {}
    for group in data.get("poses_2d") or []:
        if not isinstance(group, dict):
            continue
        cam_id = int(group.get("cam_id", -1))
        detections: list[PoseDetection] = []
        for idx, det in enumerate(group.get("detections") or []):
            if not isinstance(det, dict):
                continue
            keypoints = _normalize_keypoints(det.get("keypoints"))
            # Keep the raw length even if every point is missing.
            if not keypoints and isinstance(det.get("keypoints"), list):
                keypoints = [None] * len(det["keypoints"])
            detections.append(
                PoseDetection(
                    person_id=det.get("person_id", -1),
                    bbox=_normalize_bbox(det.get("bbox")),
                    keypoints=keypoints,
                    raw_index=idx,
                    raw=det,
                )
            )
        result[cam_id] = detections
    return result


def _parse_skeletons_3d(data: dict) -> list[Skeleton3D]:
    result: list[Skeleton3D] = []
    for det in data.get("skeletons_3d") or []:
        if not isinstance(det, dict):
            continue
        joints = [j for j in (det.get("joints") or []) if isinstance(j, dict)]
        result.append(
            Skeleton3D(
                person_id=det.get("person_id", -1),
                joints=joints,
                camera_links=list(det.get("camera_links") or []),
                raw=det,
            )
        )
    return result


def _parse_objects(data: dict) -> dict[int, list[ObjectDetection]]:
    result: dict[int, list[ObjectDetection]] = {}
    for group in data.get("objects_2d") or []:
        if not isinstance(group, dict):
            continue
        cam_id = int(group.get("cam_id", -1))
        detections: list[ObjectDetection] = []
        for idx, det in enumerate(group.get("detections") or []):
            if not isinstance(det, dict):
                continue
            detections.append(
                ObjectDetection(
                    track_id=det.get("track_id", -1),
                    label=det.get("label", 0),
                    confidence=_as_float(det.get("confidence", 0.0)),
                    aabb=_normalize_bbox(det.get("aabb", det.get("bbox"))),
                    angle_rad=_as_float(det.get("angle_rad", 0.0)),
                    corners=_normalize_corners(det.get("corners")),
                    width=_as_float(det.get("width", _normalize_bbox(det.get("aabb"))[2] - _normalize_bbox(det.get("aabb"))[0])),
                    height=_as_float(det.get("height", _normalize_bbox(det.get("aabb"))[3] - _normalize_bbox(det.get("aabb"))[1])),
                    raw_index=idx,
                    raw=det,
                )
            )
        result[cam_id] = detections
    return result


def _parse_objects_3d(data: dict) -> list[Object3D]:
    return [
        Object3D(track_id=det.get("track_id"), raw=det)
        for det in (data.get("objects_3d") or [])
        if isinstance(det, dict)
    ]


def _parse_source_frames(data: dict) -> dict[int, SourceFrame]:
    result: dict[int, SourceFrame] = {}
    for item in data.get("source_frames") or []:
        if not isinstance(item, dict):
            continue
        cam_id = int(item.get("cam_id", -1))
        result[cam_id] = SourceFrame(
            cam_id=cam_id,
            frame_id=item.get("frame_id"),
            timestamp=item.get("timestamp"),
        )
    return result


class MCRecSession:
    """Lazy reader for one ``MCRec_*`` session directory."""

    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        meta_path = os.path.join(self.root, "recording_meta.json")
        meta = _read_json(meta_path)
        if meta is None:
            raise MCRecFormatError(f"不是有效的 MCRec 会话目录（缺少 recording_meta.json）: {self.root}")
        self.meta: dict = meta

        camera_dirs = []
        for name in os.listdir(self.root):
            match = re.fullmatch(r"cam_(\d+)", name)
            if match and os.path.isdir(os.path.join(self.root, name)):
                camera_dirs.append(int(match.group(1)))
        self.cameras: list[int] = sorted(camera_dirs)
        if not self.cameras:
            raise MCRecFormatError(f"会话目录中没有 cam_* 相机目录: {self.root}")

        self.image_format: str = str(meta.get("image_format") or "png").lower().lstrip(".")
        self.image_width: int = int(meta.get("image_width") or 0)
        self.image_height: int = int(meta.get("image_height") or 0)
        self.topology = meta.get("topology")
        self.software_version: str = str(meta.get("software_version") or "")
        self.recording_date: str = str(meta.get("recording_date") or "")
        self.camera_serials: list = list(meta.get("camera_serials") or [])
        self.record_object: bool = bool(meta.get("record_object", False))
        self.record_skeleton: bool = bool(meta.get("record_skeleton", False))

        if meta.get("total_frames") is not None:
            self.total_frames = int(meta["total_frames"])
        else:
            self.total_frames = self._count_frames()
        self.skeleton_dir = os.path.join(self.root, "skeleton")
        self.object_dir = os.path.join(self.root, "object")

    def _count_frames(self) -> int:
        cam0 = os.path.join(self.root, f"cam_{self.cameras[0]}")
        pattern = re.compile(r"^\d{6}\." + re.escape(self.image_format) + r"$", re.IGNORECASE)
        return sum(1 for name in os.listdir(cam0) if pattern.match(name))

    @property
    def name(self) -> str:
        return os.path.basename(self.root.rstrip("\\/"))

    def camera_dir(self, cam_id: int) -> str:
        return os.path.join(self.root, f"cam_{cam_id}")

    def image_path(self, cam_id: int, frame_index: int) -> str:
        return os.path.join(self.camera_dir(cam_id), f"{frame_index:06d}.{self.image_format}")

    def skeleton_json_path(self, frame_index: int) -> str:
        return os.path.join(self.skeleton_dir, f"frame_{frame_index:06d}.json")

    def object_json_path(self, frame_index: int) -> str:
        return os.path.join(self.object_dir, f"frame_{frame_index:06d}.json")

    def load_skeleton_json(self, frame_index: int) -> Optional[dict]:
        return _read_json(self.skeleton_json_path(frame_index))

    def load_object_json(self, frame_index: int) -> Optional[dict]:
        return _read_json(self.object_json_path(frame_index))

    @lru_cache(maxsize=16)
    def load_frame(self, frame_index: int) -> FrameBundle:
        """Load and normalize skeleton/object results for one frame index."""
        if frame_index < 0 or frame_index >= self.total_frames:
            raise IndexError(f"frame_index out of range: {frame_index}")

        bundle = FrameBundle(frame_index=frame_index)
        for cam_id in self.cameras:
            bundle.poses_by_cam[cam_id] = []
            bundle.objects_by_cam[cam_id] = []

        sk_data = self.load_skeleton_json(frame_index)
        if sk_data is not None:
            bundle.has_skeleton_file = True
            for cam_id, detections in _parse_poses(sk_data).items():
                bundle.poses_by_cam[cam_id] = detections
            bundle.skeletons_3d = _parse_skeletons_3d(sk_data)
            bundle.reconstruction_status = str(sk_data.get("reconstruction_status") or "")
            bundle.detected_person_count = int(sk_data.get("detected_person_count") or 0)
            bundle.source_frames = _parse_source_frames(sk_data)

        obj_data = self.load_object_json(frame_index)
        if obj_data is not None:
            bundle.has_object_file = True
            for cam_id, detections in _parse_objects(obj_data).items():
                bundle.objects_by_cam[cam_id] = detections
            bundle.objects_3d = _parse_objects_3d(obj_data)
            bundle.object_status = str(obj_data.get("object_status") or "")
            bundle.detected_object_count = int(obj_data.get("detected_object_count") or 0)

        return bundle

    def frame_counts(self, frame_index: int, cam_id: int) -> tuple[int, int]:
        frame = self.load_frame(frame_index)
        return (
            len(frame.poses_by_cam.get(cam_id, [])),
            len(frame.objects_by_cam.get(cam_id, [])),
        )


def default_project_path(session_dir: str) -> str:
    """Return the default overlay path for a session (outside the raw directory)."""
    from zajx_mocap_annotation.config.paths import get_app_root_dir

    root = get_app_root_dir()
    folder = os.path.join(root, "runs", "mcrec_projects")
    abs_dir = os.path.abspath(session_dir)
    stem = re.sub(r"[^0-9A-Za-z_.-]+", "_", os.path.basename(abs_dir.rstrip("\\/"))) or "session"
    digest = hashlib.sha1(os.path.normcase(abs_dir).encode("utf-8")).hexdigest()[:8]
    return os.path.join(folder, f"{stem}_{digest}.zajx_mocap_annotation.json")
