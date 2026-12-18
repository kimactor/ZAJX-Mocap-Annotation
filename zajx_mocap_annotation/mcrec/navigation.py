# -*- coding: utf-8 -*-
"""Frame navigation helpers: 'has data' checks across all cameras."""
from __future__ import annotations

from typing import Optional

from .project import STATUS_REJECTED, OverlayProject
from .session import FrameBundle, MCRecSession


def extras_for_frame(project: Optional[OverlayProject], frame_index: int, cam_id: Optional[int] = None) -> list[dict]:
    if project is None:
        return []
    result = []
    for entry in project.extras.values():
        if int(entry.get("frame_index", -1)) != int(frame_index):
            continue
        if cam_id is not None and int(entry.get("cam_id", -1)) != int(cam_id):
            continue
        if entry.get("status") == STATUS_REJECTED:
            continue
        result.append(entry)
    return result


def frame_has_raw_data(frame: FrameBundle) -> bool:
    return any(frame.poses_by_cam.values()) or any(frame.objects_by_cam.values())


def frame_has_data(session: MCRecSession, project: Optional[OverlayProject], frame_index: int) -> bool:
    """True when any camera of the frame has raw prelabel data or non-rejected extras."""
    if extras_for_frame(project, frame_index):
        return True
    try:
        frame = session.load_frame(frame_index)
    except (IndexError, OSError, ValueError):
        return False
    return frame_has_raw_data(frame)


def camera_has_data(session: MCRecSession, project: Optional[OverlayProject], frame_index: int, cam_id: int) -> bool:
    if extras_for_frame(project, frame_index, cam_id):
        return True
    try:
        frame = session.load_frame(frame_index)
    except (IndexError, OSError, ValueError):
        return False
    return bool(frame.poses_by_cam.get(cam_id)) or bool(frame.objects_by_cam.get(cam_id))


def first_camera_with_data(
    session: MCRecSession,
    project: Optional[OverlayProject],
    frame_index: int,
    cameras: Optional[list[int]] = None,
) -> Optional[int]:
    for cam_id in cameras or session.cameras:
        if camera_has_data(session, project, frame_index, cam_id):
            return cam_id
    return None


def find_first_data_frame(session: MCRecSession, project: Optional[OverlayProject], start_frame: int = 0) -> Optional[int]:
    start = max(0, int(start_frame))
    for frame_index in range(start, session.total_frames):
        if frame_has_data(session, project, frame_index):
            return frame_index
    return None


def find_next_data_frame(
    session: MCRecSession, project: Optional[OverlayProject], current_frame: int, wrap: bool = False
) -> Optional[int]:
    for frame_index in range(int(current_frame) + 1, session.total_frames):
        if frame_has_data(session, project, frame_index):
            return frame_index
    if wrap:
        for frame_index in range(0, min(int(current_frame), session.total_frames)):
            if frame_has_data(session, project, frame_index):
                return frame_index
    return None


def find_prev_data_frame(
    session: MCRecSession, project: Optional[OverlayProject], current_frame: int, wrap: bool = False
) -> Optional[int]:
    for frame_index in range(min(int(current_frame) - 1, session.total_frames - 1), -1, -1):
        if frame_has_data(session, project, frame_index):
            return frame_index
    if wrap:
        for frame_index in range(session.total_frames - 1, int(current_frame), -1):
            if frame_has_data(session, project, frame_index):
                return frame_index
    return None
