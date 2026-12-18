# -*- coding: utf-8 -*-
"""Skeleton schema definitions for MCRec review.

Schemas are plain JSON files. Built-in schemas live in
``zajx_mocap_annotation/config/skeletons``; user schemas in ``<app_root>/runs/skeletons``.
A user schema with the same ``id`` overrides the built-in one.
"""
from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, field

from zajx_mocap_annotation.config.paths import get_app_root_dir

_FALLBACK_COLORS = [
    "#40A9FF", "#73D13D", "#FFA940", "#F759AB",
    "#9254DE", "#36CFC9", "#FFD666", "#FF7A45",
]


@dataclass(frozen=True)
class KeypointDef:
    name: str
    display_name: str = ""
    color: str = "#40A9FF"

    @property
    def label(self) -> str:
        return self.display_name or self.name


@dataclass
class SkeletonSchema:
    id: str
    name: str
    keypoints: list[KeypointDef]
    edges: list[tuple[int, int]] = field(default_factory=list)
    description: str = ""
    source_path: str = ""
    schema_version: int = 1

    @property
    def kpt_count(self) -> int:
        return len(self.keypoints)

    def keypoint_name(self, index: int) -> str:
        if 0 <= index < len(self.keypoints):
            return self.keypoints[index].label
        return f"关节 {index}"

    def keypoint_color(self, index: int) -> str:
        if 0 <= index < len(self.keypoints):
            return self.keypoints[index].color
        return _FALLBACK_COLORS[index % len(_FALLBACK_COLORS)]


def builtin_schema_dir() -> str:
    candidates = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(os.path.join(meipass, "zajx_mocap_annotation", "config", "skeletons"))
    candidates.append(os.path.join(get_app_root_dir(), "zajx_mocap_annotation", "config", "skeletons"))
    for folder in candidates:
        if os.path.isdir(folder):
            return folder
    return candidates[-1]


def default_user_skeleton_dir() -> str:
    return os.path.join(get_app_root_dir(), "runs", "skeletons")


def _normalize_color(value: object, index: int) -> str:
    text = str(value or "").strip()
    if re.fullmatch(r"#[0-9A-Fa-f]{6}", text):
        return text.upper()
    return _FALLBACK_COLORS[index % len(_FALLBACK_COLORS)]


def parse_schema(data: dict, source_path: str = "", fallback_id: str = "") -> SkeletonSchema:
    if not isinstance(data, dict):
        raise ValueError("骨架定义必须是 JSON 对象")
    raw_keypoints = data.get("keypoints")
    if not isinstance(raw_keypoints, list) or not raw_keypoints:
        raise ValueError("骨架定义缺少非空的 keypoints 数组")
    keypoints: list[KeypointDef] = []
    for index, raw in enumerate(raw_keypoints):
        if isinstance(raw, str):
            raw = {"name": raw}
        if not isinstance(raw, dict):
            raise ValueError(f"第 {index} 个关键点定义无效")
        name = str(raw.get("name") or f"kp_{index}")
        keypoints.append(
            KeypointDef(
                name=name,
                display_name=str(raw.get("display_name") or raw.get("label") or ""),
                color=_normalize_color(raw.get("color"), index),
            )
        )

    edges: list[tuple[int, int]] = []
    for edge in data.get("edges") or []:
        if not isinstance(edge, (list, tuple)) or len(edge) != 2:
            continue
        try:
            a, b = int(edge[0]), int(edge[1])
        except (TypeError, ValueError):
            continue
        if 0 <= a < len(keypoints) and 0 <= b < len(keypoints) and a != b:
            edges.append((a, b))

    schema_id = str(data.get("id") or fallback_id or os.path.splitext(os.path.basename(source_path))[0]).strip()
    if not schema_id:
        raise ValueError("骨架定义缺少 id")
    return SkeletonSchema(
        id=schema_id,
        name=str(data.get("name") or schema_id),
        keypoints=keypoints,
        edges=edges,
        description=str(data.get("description") or ""),
        source_path=source_path,
        schema_version=int(data.get("schema_version") or 1),
    )


def load_schema_file(path: str) -> SkeletonSchema:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return parse_schema(data, source_path=path)


def load_schemas(user_dir: str | None = None) -> dict[str, SkeletonSchema]:
    """Load built-in schemas, then overlay user schemas from ``user_dir``."""
    schemas: dict[str, SkeletonSchema] = {}
    for folder in (builtin_schema_dir(), user_dir or default_user_skeleton_dir()):
        if not folder or not os.path.isdir(folder):
            continue
        for filename in sorted(os.listdir(folder)):
            if not filename.lower().endswith(".json"):
                continue
            path = os.path.join(folder, filename)
            try:
                schema = load_schema_file(path)
            except (OSError, ValueError, json.JSONDecodeError):
                continue
            schemas[schema.id] = schema
    return schemas
