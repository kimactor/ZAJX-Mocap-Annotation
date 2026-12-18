# -*- coding: utf-8 -*-
"""MCRec multi-camera session support for ZAJX Mocap Annotation."""
from .session import (
    FrameBundle,
    MCRecFormatError,
    MCRecSession,
    Object3D,
    ObjectDetection,
    PoseDetection,
    Skeleton3D,
    SourceFrame,
    default_project_path,
)
from .skeletons import SkeletonSchema, default_user_skeleton_dir, load_schemas

__all__ = [
    "FrameBundle",
    "MCRecFormatError",
    "MCRecSession",
    "Object3D",
    "ObjectDetection",
    "PoseDetection",
    "Skeleton3D",
    "SourceFrame",
    "default_project_path",
    "SkeletonSchema",
    "default_user_skeleton_dir",
    "load_schemas",
]
