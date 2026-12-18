# -*- coding: utf-8 -*-
"""External Ultralytics YOLO worker for detect/pose pre-annotation.

Run with a Python environment containing ultralytics (and torch). Reads
JSON-lines requests with ``image_path``; returns normalized boxes or pose
detections in image pixels.
"""
from __future__ import annotations

import argparse
import os
import time

from worker_common import run_jsonl_worker


def _to_list(tensor_or_list):
    if hasattr(tensor_or_list, "detach"):
        return tensor_or_list.detach().float().cpu().numpy().tolist()
    return tensor_or_list


def _load_runtime(args) -> dict:
    from ultralytics import YOLO

    model_path = os.path.abspath(args.model)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"YOLO weights not found: {model_path}")
    started = time.time()
    model = YOLO(model_path)
    actual_task = str(getattr(model, "task", "") or "").strip().lower()
    if actual_task != args.task:
        raise ValueError(
            f"YOLO 权重任务类型不匹配: 权重是 {actual_task or '未知'}，配置为 {args.task}。"
            "请在“模型配置”中为 YOLO 选择本地权重，或下载安装官方 YOLO 模型。"
        )
    names = {int(k): str(v) for k, v in (getattr(model, "names", {}) or {}).items()}
    load_seconds = round(time.time() - started, 2)
    return {
        "model": model,
        "task": args.task,
        "names": names,
        "device": args.device,
        "conf": args.conf,
        "imgsz": args.imgsz,
        "info": {
            "weights": model_path,
            "task": args.task,
            "names": names,
            "device": args.device,
            "load_seconds": load_seconds,
        },
    }


def _predict(runtime: dict, request: dict) -> dict:
    image_path = request.get("image_path")
    if not image_path or not os.path.isfile(image_path):
        raise FileNotFoundError(f"image not found: {image_path}")
    conf = float(request.get("conf", runtime["conf"]))
    imgsz = int(request.get("imgsz", runtime["imgsz"]))
    model = runtime["model"]
    task = runtime["task"]
    results = model.predict(source=image_path, conf=conf, imgsz=imgsz, device=runtime["device"], verbose=False)
    if not results:
        return {"task": task, "image_size": [], "boxes": [] if task == "detect" else [], "detections": [] if task == "pose" else []}
    result = results[0]
    names = {int(k): str(v) for k, v in (getattr(result, "names", None) or runtime["names"]).items()}
    orig_shape = getattr(result, "orig_shape", None)
    image_size = [int(orig_shape[1]), int(orig_shape[0])] if orig_shape else []

    boxes_obj = getattr(result, "boxes", None)
    if task == "detect":
        boxes: list[dict] = []
        if boxes_obj is not None and len(boxes_obj) > 0:
            xyxy = _to_list(boxes_obj.xyxy)
            confs = _to_list(boxes_obj.conf)
            classes = _to_list(boxes_obj.cls)
            for coords, score, class_id in zip(xyxy, confs, classes):
                cid = int(round(float(class_id)))
                boxes.append(
                    {
                        "label": names.get(cid, f"class_{cid}"),
                        "class_id": cid,
                        "confidence": round(float(score), 4),
                        "bbox": [round(float(v), 2) for v in coords[:4]],
                    }
                )
        return {"task": "detect", "image_size": image_size, "boxes": boxes}

    detections: list[dict] = []
    if boxes_obj is not None and len(boxes_obj) > 0:
        xyxy = _to_list(boxes_obj.xyxy)
        confs = _to_list(boxes_obj.conf)
        classes = _to_list(boxes_obj.cls)
        keypoints_obj = getattr(result, "keypoints", None)
        kp_data = _to_list(keypoints_obj.data) if (keypoints_obj is not None and hasattr(keypoints_obj, "data")) else []
        for index, (coords, score, class_id) in enumerate(zip(xyxy, confs, classes)):
            cid = int(round(float(class_id)))
            kps: list[list[float]] = []
            if index < len(kp_data):
                for point in kp_data[index]:
                    if point is None or len(point) < 2:
                        kps.append(None)
                    else:
                        kps.append(
                            [
                                round(float(point[0]), 2),
                                round(float(point[1]), 2),
                                round(float(point[2]) if len(point) > 2 else 1.0, 4),
                            ]
                        )
            detections.append(
                {
                    "label": names.get(cid, f"class_{cid}"),
                    "class_id": cid,
                    "confidence": round(float(score), 4),
                    "bbox": [round(float(v), 2) for v in coords[:4]],
                    "keypoints": kps,
                }
            )
    return {"task": "pose", "image_size": image_size, "detections": detections}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--task", choices=["detect", "pose"], required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()
    return run_jsonl_worker("yolo_" + args.task, lambda: _load_runtime(args), _predict)


if __name__ == "__main__":
    raise SystemExit(main())
