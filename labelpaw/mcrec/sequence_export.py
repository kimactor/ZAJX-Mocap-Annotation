# -*- coding: utf-8 -*-
"""Export confirmed MCRec skeleton tracks as temporal sequences.

Only confirmed, raw MCIS skeleton observations (``sk:...`` ids) are linked
across frames by ``(camera_id, person_id)``. Model-added per-frame extras have
no cross-frame track id and are not exported as sequences.
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Optional

from .project import (
    KIND_SKELETON,
    STATUS_CONFIRMED,
    OverlayProject,
    items_for_camera,
    pad_keypoints,
)
from .session import MCRecSession


def export_skeleton_sequences(
    session: MCRecSession,
    project: OverlayProject,
    out_path: Optional[str] = None,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    cameras: Optional[list[int]] = None,
    kpt_count: int = 0,
    min_frames: int = 2,
) -> dict:
    """Collect confirmed raw skeleton tracks into a JSON-serializable dataset."""
    total = session.total_frames
    if total <= 0:
        return {"version": 1, "sequences": [], "kpt_count": int(kpt_count), "frame_range": [0, 0], "cameras": []}
    end = total - 1 if end_frame is None else int(end_frame)
    start = max(0, int(start_frame))
    end = min(total - 1, end)
    if start > end:
        raise ValueError("帧范围无效")
    selected_cameras = sorted(set(int(c) for c in (cameras if cameras is not None else session.cameras)))
    for cam_id in selected_cameras:
        if cam_id not in session.cameras:
            raise ValueError(f"相机不存在: {cam_id}")

    tracks: dict[tuple[int, object], dict] = {}
    max_k = int(kpt_count)
    for frame_index in range(start, end + 1):
        frame = session.load_frame(frame_index)
        for cam_id in selected_cameras:
            for item in items_for_camera(frame, cam_id, project):
                if item.kind != KIND_SKELETON or item.status != STATUS_CONFIRMED or item.is_extra:
                    continue
                key = (cam_id, item.local_id)
                track = tracks.setdefault(key, {"camera_id": cam_id, "person_id": item.local_id, "frames": [], "keypoints": []})
                keypoints = [list(p) if p is not None else None for p in (item.keypoints or [])]
                max_k = max(max_k, len(keypoints))
                track["frames"].append(frame_index)
                track["keypoints"].append(keypoints)

    sequences: list[dict] = []
    for key in sorted(tracks.keys(), key=lambda value: (value[0], str(value[1]))):
        track = tracks[key]
        if len(track["frames"]) < max(1, int(min_frames)):
            continue
        if max_k <= 0:
            continue
        padded = []
        for frame_kps in track["keypoints"]:
            padded.append(pad_keypoints(frame_kps, max_k))
        sequences.append(
            {
                "camera_id": track["camera_id"],
                "person_id": track["person_id"],
                "frames": track["frames"],
                "keypoints": padded,
                "kpt_count": max_k,
                "length": len(track["frames"]),
            }
        )

    payload = {
        "version": 1,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "session": session.name,
        "frame_range": [start, end],
        "cameras": selected_cameras,
        "kpt_count": max_k,
        "sequences": sequences,
    }
    if out_path:
        folder = os.path.dirname(os.path.abspath(out_path))
        if folder:
            os.makedirs(folder, exist_ok=True)
        tmp_path = out_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, ensure_ascii=False)
        os.replace(tmp_path, out_path)
    return payload
