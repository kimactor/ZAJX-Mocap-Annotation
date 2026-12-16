# -*- coding: utf-8 -*-
"""Bridge between MCRec overlay action clips and the DTW engine."""
from __future__ import annotations

import json
import os
from typing import Any, Optional

from .dtw import DtwClassifier
from .project import (
    KIND_SKELETON,
    STATUS_CONFIRMED,
    OverlayProject,
    items_for_camera,
    pad_keypoints,
)
from .session import MCRecSession


def extract_clip_sequence(
    session: MCRecSession,
    project: OverlayProject,
    clip: dict,
    kpt_count: int = 0,
) -> tuple[list[int], list[list], int]:
    """Collect confirmed raw skeleton keypoints for one action clip's track."""
    cam_id = int(clip["cam_id"])
    person_id = clip["person_id"]
    start = max(0, int(clip["start_frame"]))
    end = min(session.total_frames - 1, int(clip["end_frame"]))
    if start > end:
        return [], [], int(kpt_count)
    frames: list[int] = []
    keypoints: list[list] = []
    max_k = int(kpt_count)
    for frame_index in range(start, end + 1):
        frame = session.load_frame(frame_index)
        for item in items_for_camera(frame, cam_id, project):
            if item.kind != KIND_SKELETON or item.status != STATUS_CONFIRMED or item.is_extra:
                continue
            if str(item.local_id) != str(person_id):
                continue
            kps = [list(p) if p is not None else None for p in (item.keypoints or [])]
            max_k = max(max_k, len(kps))
            frames.append(frame_index)
            keypoints.append(kps)
            break
    if frames and max_k > 0:
        keypoints = [pad_keypoints(kps, max_k) for kps in keypoints]
    return frames, keypoints, max_k


def build_dtw_bundle(
    session: MCRecSession,
    project: OverlayProject,
    clips: list[dict],
    kpt_count: int,
    band_ratio: float = 0.25,
    min_confidence: float = 0.05,
    calibrate: bool = True,
    quantile: float = 0.95,
    scale: float = 1.2,
    min_frames: int = 2,
) -> dict:
    """Build a DTW classifier from overlay action clips plus leave-one-out metrics."""
    if not clips:
        raise ValueError("没有动作片段可训练")
    sequences: list[list] = []
    labels: list[str] = []
    used: list[dict] = []
    skipped: list[dict] = []
    sequence_k = int(kpt_count)
    for clip in clips:
        frames, keypoints, sequence_k = extract_clip_sequence(session, project, clip, sequence_k)
        if len(frames) < max(1, int(min_frames)):
            skipped.append(
                {
                    "clip_id": clip.get("id"),
                    "class_name": clip.get("class_name"),
                    "cam_id": clip.get("cam_id"),
                    "person_id": clip.get("person_id"),
                    "reason": f"已确认骨架帧数不足（{len(frames)} < {max(1, int(min_frames))}）",
                }
            )
            continue
        sequences.append(keypoints)
        labels.append(str(clip["class_name"]))
        used.append(
            {
                "clip_id": clip.get("id"),
                "class_name": str(clip["class_name"]),
                "cam_id": int(clip["cam_id"]),
                "person_id": clip.get("person_id"),
                "frames": len(frames),
                "first_frame": frames[0],
                "last_frame": frames[-1],
            }
        )
    if not sequences:
        raise ValueError("没有满足条件的已确认骨架片段（每个片段至少需要 2 帧已确认骨架）")

    classifier = DtwClassifier(band_ratio=float(band_ratio), min_confidence=float(min_confidence)).fit(sequences, labels)
    threshold = classifier.calibrate_threshold(quantile=float(quantile), scale=float(scale)) if calibrate else None

    loo: Optional[dict] = None
    if len(sequences) >= 2:
        predicted_labels = sorted(set(labels), key=lambda s: (s.casefold(), s)) + ["unknown"]
        confusion = {truth: {pred: 0 for pred in predicted_labels} for truth in sorted(set(labels))}
        correct = 0
        rejected = 0
        details = []
        for index in range(len(sequences)):
            remaining = [j for j in range(len(sequences)) if j != index]
            fold = DtwClassifier(band_ratio=float(band_ratio), min_confidence=float(min_confidence)).fit(
                [sequences[j] for j in remaining], [labels[j] for j in remaining]
            )
            if calibrate:
                fold.calibrate_threshold(quantile=float(quantile), scale=float(scale))
            result = fold.predict(sequences[index])
            truth = labels[index]
            pred = result["label"]
            confusion.setdefault(truth, {key: 0 for key in predicted_labels})
            confusion[truth][pred] = confusion[truth].get(pred, 0) + 1
            if pred == truth:
                correct += 1
            if result["rejected"]:
                rejected += 1
            details.append(
                {
                    "clip_index": index,
                    "truth": truth,
                    "predicted": pred,
                    "distance": result["best_distance"],
                    "rejected": result["rejected"],
                    "frames": used[index]["frames"],
                }
            )
        loo = {
            "total": len(details),
            "correct": correct,
            "accuracy": correct / len(details) if details else 0.0,
            "rejected": rejected,
            "confusion": confusion,
            "details": details,
        }

    return {
        "classifier": classifier,
        "threshold": threshold,
        "calibrated_threshold": threshold,
        "loo": loo,
        "used": used,
        "skipped": skipped,
        "kpt_count": sequence_k,
        "config": {
            "band_ratio": float(band_ratio),
            "min_confidence": float(min_confidence),
            "calibrate": bool(calibrate),
            "quantile": float(quantile),
            "scale": float(scale),
        },
    }


def save_dtw_bundle(
    path: str,
    bundle: dict,
    meta: Optional[dict[str, Any]] = None,
) -> str:
    """Save classifier + metadata as a standalone JSON bundle."""
    classifier: DtwClassifier = bundle["classifier"]
    payload = classifier.to_dict()
    payload["meta"] = {
        "kind": "mcrec_dtw_bundle",
        **(meta or {}),
        "kpt_count": bundle.get("kpt_count"),
        "reject_threshold": bundle.get("threshold"),
        "config": bundle.get("config"),
        "used_clips": bundle.get("used", []),
        "skipped_clips": bundle.get("skipped", []),
        "loo": bundle.get("loo"),
    }
    folder = os.path.dirname(os.path.abspath(path))
    if folder:
        os.makedirs(folder, exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, ensure_ascii=False)
    os.replace(tmp_path, path)
    return path
