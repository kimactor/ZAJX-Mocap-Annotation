# -*- coding: utf-8 -*-
"""Frame navigation helpers: 'has data' checks across all cameras."""
from __future__ import annotations

from typing import Callable, Optional

from .project import (
    STATUS_CONFIRMED,
    STATUS_PENDING,
    STATUS_REJECTED,
    OverlayProject,
    items_for_camera,
)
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


def _scan_view_pending(
    session: MCRecSession,
    project: Optional[OverlayProject],
    frame_index: int,
    cam_id: int,
    visible: Optional[Callable] = None,
) -> tuple[int, int, int, int]:
    """Count one camera/frame view: (visible pending, hidden pending, confirmed, rejected)."""
    if project is None:
        return 0, 0, 0, 0
    try:
        frame = session.load_frame(int(frame_index))
    except (IndexError, OSError, ValueError):
        return 0, 0, 0, 0
    pending = hidden = confirmed = rejected = 0
    for item in items_for_camera(frame, cam_id, project):
        if item.status == STATUS_PENDING:
            if visible is None or visible(item):
                pending += 1
            else:
                hidden += 1
        elif item.status == STATUS_CONFIRMED:
            confirmed += 1
        elif item.status == STATUS_REJECTED:
            rejected += 1
    return pending, hidden, confirmed, rejected


def find_first_pending_view(
    session: MCRecSession,
    project: Optional[OverlayProject],
    visible: Optional[Callable] = None,
) -> tuple[Optional[tuple[int, int]], int, int, int]:
    """First view with visible pending items in camera-major review order.

    Order B: stay in one camera walking frames ascending, then the next camera.
    Returns ``((cam_id, frame_index), confirmed, rejected, hidden_pending)``;
    ``view`` is None when no view has visible pending items, in which case the
    totals cover the whole session.
    """
    cams = list(session.cameras)
    frames = int(session.total_frames)
    confirmed = rejected = hidden = 0
    for cam_id in cams:
        for frame_index in range(frames):
            pending, hidden_view, conf_view, rej_view = _scan_view_pending(
                session, project, frame_index, cam_id, visible
            )
            if pending:
                return (cam_id, frame_index), 0, 0, 0
            hidden += hidden_view
            confirmed += conf_view
            rejected += rej_view
    return None, confirmed, rejected, hidden


def find_next_pending_view(
    session: MCRecSession,
    project: Optional[OverlayProject],
    cam_id: int,
    frame_index: int,
    visible: Optional[Callable] = None,
) -> tuple[Optional[tuple[int, int]], int, int, int]:
    """Next view with visible pending items after ``(cam_id, frame_index)``.

    Camera-major order with wrap-around: remaining frames of the same camera,
    then following cameras, then the earliest views again. Returns
    ``((cam_id, frame_index), confirmed, rejected, hidden_pending)``; totals are
    populated only when ``view`` is None (whole-session scan, excluding the
    already-finished start view from the pending check but including its totals).
    """
    cams = list(session.cameras)
    frames = int(session.total_frames)
    total = len(cams) * frames
    if total <= 0 or cam_id not in cams:
        return None, 0, 0, 0
    start = cams.index(cam_id) * frames + max(0, min(frames - 1, int(frame_index)))
    confirmed = rejected = hidden = 0
    for offset in range(1, total):
        pos = (start + offset) % total
        view_cam = cams[pos // frames]
        view_frame = pos % frames
        pending, hidden_view, conf_view, rej_view = _scan_view_pending(
            session, project, view_frame, view_cam, visible
        )
        if pending:
            return (view_cam, view_frame), 0, 0, 0
        hidden += hidden_view
        confirmed += conf_view
        rejected += rej_view
    _pending, hidden_start, conf_start, rej_start = _scan_view_pending(
        session, project, frame_index, cam_id, visible
    )
    return None, confirmed + conf_start, rejected + rej_start, hidden + hidden_start
