# -*- coding: utf-8 -*-
"""CPU ONNX worker for RTMO / RTMPose / RTMW pose models.

Runs with onnxruntime + rtmlib installed in the shared runtime addon; never
allocates GPU memory so it cannot disturb a concurrent training job.

Requests:
  RTMO:   {"id": "...", "image_path": "..."}
  Others: {"id": "...", "image_path": "...", "instances": [{"id","bbox"}]}
Responses:
  RTMO:   {"image_size": [w,h], "detections": [{"bbox","keypoints","score"}]}
  Others: {"image_size": [w,h], "instances": [{"id","bbox","keypoints"}]}
Keypoints are COCO-17 ``[x, y, score]`` entries.
"""
from __future__ import annotations

import argparse
import os
import time

import cv2
import numpy as np

from worker_common import run_jsonl_worker

PROVIDER = "rtm"
COCO17_COUNT = 17


def _input_size_from_session(tool, default: tuple[int, int]) -> tuple[int, int]:
    try:
        shape = tool.session.get_inputs()[0].shape
        if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
            height, width = int(shape[2]), int(shape[3])
            if height > 0 and width > 0:
                return width, height
    except Exception:
        pass
    return default


def _load_runtime(args) -> dict:
    provider = str(args.provider).strip().lower()
    if provider not in ("rtmo", "rtmpose", "rtmw"):
        raise ValueError(f"unsupported RTM pose provider: {provider}")
    model_path = os.path.abspath(args.model)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"RTM pose ONNX model not found: {model_path}")
    started = time.time()
    if provider == "rtmo":
        from rtmlib import RTMO

        tool = RTMO(
            onnx_model=model_path,
            model_input_size=(640, 640),
            backend="onnxruntime",
            device="cpu",
        )
        input_size = _input_size_from_session(tool, (640, 640))
        tool.model_input_size = input_size
    else:
        from rtmlib import RTMPose

        tool = RTMPose(
            onnx_model=model_path,
            model_input_size=(192, 256),
            backend="onnxruntime",
            device="cpu",
        )
        input_size = _input_size_from_session(tool, (192, 256))
        tool.model_input_size = input_size
    load_seconds = round(time.time() - started, 2)
    return {
        "provider": provider,
        "tool": tool,
        "input_size": input_size,
        "info": {
            "provider": provider,
            "model": model_path,
            "device": "cpu",
            "input_size": list(input_size),
            "load_seconds": load_seconds,
        },
    }


def _points_from_row(keypoints_row, scores_row, count: int = COCO17_COUNT) -> list:
    points = []
    for index in range(count):
        try:
            x = float(keypoints_row[index][0])
            y = float(keypoints_row[index][1])
            score = float(scores_row[index]) if index < len(scores_row) else 0.0
        except (TypeError, ValueError, IndexError):
            points.append(None)
            continue
        if not (np.isfinite(x) and np.isfinite(y)):
            points.append(None)
            continue
        points.append([round(x, 2), round(y, 2), round(max(0.0, min(1.0, score)), 4)])
    return points


def _predict_rtmo(runtime: dict, image: np.ndarray) -> dict:
    height, width = image.shape[:2]
    keypoints, scores = runtime["tool"](image)
    keypoints = np.asarray(keypoints, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    if keypoints.ndim == 2:
        keypoints = keypoints[None, ...]
    if scores.ndim == 1:
        scores = scores[None, ...]
    detections = []
    for index in range(keypoints.shape[0]):
        kp_row = keypoints[index]
        sc_row = scores[index]
        if float(np.max(sc_row[:COCO17_COUNT])) <= 0.0:
            continue
        points = _points_from_row(kp_row, sc_row)
        valid = [p for p in points if p is not None and p[2] > 0.05]
        if not valid:
            continue
        xs = [p[0] for p in valid]
        ys = [p[1] for p in valid]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        pad_x = max(2.0, (x2 - x1) * 0.05)
        pad_y = max(2.0, (y2 - y1) * 0.05)
        bbox = [
            round(max(0.0, x1 - pad_x), 2),
            round(max(0.0, y1 - pad_y), 2),
            round(min(float(width), x2 + pad_x), 2),
            round(min(float(height), y2 + pad_y), 2),
        ]
        mean_score = float(np.mean([p[2] for p in points if p is not None]))
        detections.append(
            {
                "bbox": bbox,
                "keypoints": points,
                "score": round(max(0.0, min(1.0, mean_score)), 4),
            }
        )
    return {"image_size": [width, height], "detections": detections}


def _predict_topdown(runtime: dict, image: np.ndarray, instances: list) -> dict:
    height, width = image.shape[:2]
    instances = list(instances or [])
    if not instances:
        return {"image_size": [width, height], "instances": []}
    bboxes = []
    for instance in instances:
        try:
            bbox = [float(v) for v in instance.get("bbox", [])[:4]]
        except (TypeError, ValueError, IndexError):
            bbox = []
        if len(bbox) < 4 or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            bbox = [0.0, 0.0, float(width), float(height)]
        bboxes.append(bbox)
    keypoints, scores = runtime["tool"](image, bboxes)
    keypoints = np.asarray(keypoints, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    results = []
    for index, instance in enumerate(instances):
        if index < keypoints.shape[0]:
            kp_row = keypoints[index]
            sc_row = scores[index] if index < scores.shape[0] else np.zeros(COCO17_COUNT, dtype=np.float32)
            points = _points_from_row(kp_row, sc_row)
        else:
            points = [None] * COCO17_COUNT
        results.append(
            {
                "id": instance.get("id"),
                "bbox": bboxes[index],
                "keypoints": points,
            }
        )
    return {"image_size": [width, height], "instances": results}


def _predict(runtime: dict, request: dict) -> dict:
    image_path = request.get("image_path")
    if not image_path or not os.path.isfile(image_path):
        raise FileNotFoundError(f"image not found: {image_path}")
    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"failed to decode image: {image_path}")
    if runtime["provider"] == "rtmo":
        return _predict_rtmo(runtime, image)
    return _predict_topdown(runtime, image, request.get("instances") or [])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", required=True, choices=("rtmo", "rtmpose", "rtmw"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    return run_jsonl_worker(PROVIDER, lambda: _load_runtime(args), _predict)


if __name__ == "__main__":
    raise SystemExit(main())
