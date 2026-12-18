# -*- coding: utf-8 -*-
"""GPU-first (CPU fallback) ONNX worker for RTMO / RTMPose / RTMW pose models.

Uses onnxruntime-gpu + rtmlib from the shared runtime addon. Requests CUDA
when the configured device is cuda:* and CUDA is usable, otherwise falls back
to CPU. The model process is stopped after single-frame/batch runs to release
VRAM; the app checks free VRAM before starting.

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
import importlib.util
import os
import time

import cv2
import numpy as np

from worker_common import run_jsonl_worker

PROVIDER = "rtm"
COCO17_COUNT = 17
_DLL_DIR_HANDLES = []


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


def _prepare_dll_paths() -> None:
    """Expose CUDA/cuDNN DLLs bundled with the shared runtime's torch package."""
    try:
        spec = importlib.util.find_spec("torch")
    except Exception:
        spec = None
    if spec is None or not spec.origin:
        return
    torch_lib = os.path.join(os.path.dirname(spec.origin), "lib")
    if not os.path.isdir(torch_lib):
        return
    if os.name == "nt":
        os.environ["PATH"] = torch_lib + os.pathsep + os.environ.get("PATH", "")
        try:
            _DLL_DIR_HANDLES.append(os.add_dll_directory(torch_lib))
        except (OSError, AttributeError):
            pass


def _build_tool(provider: str, model_path: str, device: str):
    default_size = (640, 640) if provider == "rtmo" else (192, 256)
    if provider == "rtmo":
        from rtmlib import RTMO

        tool = RTMO(
            onnx_model=model_path,
            model_input_size=default_size,
            backend="onnxruntime",
            device=device,
        )
    else:
        from rtmlib import RTMPose

        tool = RTMPose(
            onnx_model=model_path,
            model_input_size=default_size,
            backend="onnxruntime",
            device=device,
        )
    input_size = _input_size_from_session(tool, default_size)
    tool.model_input_size = input_size
    return tool, input_size


def _load_runtime(args) -> dict:
    provider = str(args.provider).strip().lower()
    if provider not in ("rtmo", "rtmpose", "rtmw"):
        raise ValueError(f"unsupported RTM pose provider: {provider}")
    model_path = os.path.abspath(args.model)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"RTM pose ONNX model not found: {model_path}")
    _prepare_dll_paths()
    requested_device = str(args.device or "cuda:0").strip() or "cuda:0"
    if requested_device.lower() == "cuda":
        requested_device = "cuda:0"
    actual_device = "cpu"
    fallback_reason = ""
    started = time.time()
    if requested_device.lower().startswith("cuda"):
        try:
            import onnxruntime as ort

            if "CUDAExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("CUDAExecutionProvider not available")
            tool, input_size = _build_tool(provider, model_path, requested_device)
            active_providers = []
            try:
                active_providers = list(tool.session.get_providers())
            except Exception:
                pass
            if not any(str(name).startswith("CUDAExecutionProvider") for name in active_providers):
                raise RuntimeError("CUDAExecutionProvider was not activated")
            actual_device = requested_device
        except Exception as exc:
            message = str(exc)
            if "out of memory" in message.lower():
                raise RuntimeError(f"CUDA out of memory while loading RTM model: {message}") from exc
            fallback_reason = f"{type(exc).__name__}: {message}"
            tool, input_size = _build_tool(provider, model_path, "cpu")
            actual_device = "cpu"
    else:
        tool, input_size = _build_tool(provider, model_path, "cpu")
        actual_device = "cpu"
    load_seconds = round(time.time() - started, 2)
    info = {
        "provider": provider,
        "model": model_path,
        "device": actual_device,
        "requested_device": requested_device,
        "input_size": list(input_size),
        "load_seconds": load_seconds,
    }
    if fallback_reason:
        info["cuda_fallback_reason"] = fallback_reason[:300]
    return {
        "provider": provider,
        "tool": tool,
        "input_size": input_size,
        "info": info,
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
