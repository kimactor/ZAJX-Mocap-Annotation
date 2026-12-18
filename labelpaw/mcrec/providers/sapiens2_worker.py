# -*- coding: utf-8 -*-
"""External Sapiens2 pose worker (run with the sapiens2 conda environment).

Reads JSON-lines requests from stdin, writes JSON-lines responses to stdout.
Request:  {"id": "...", "image_path": "...", "instances": [{"id": "...", "bbox": [x1,y1,x2,y2]}]}
Response: {"id": "...", "ok": true, "result": {"image_size": [w,h], "instances": [{"id","bbox","keypoints"}]}}
Only the first 17 keypoints (COCO order) of the 308-keypoint Sapiens2 output are returned.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time

import cv2
import numpy as np
import torch

from worker_common import run_jsonl_worker

PROVIDER = "sapiens2"
COCO17_COUNT = 17
MAX_BATCH = 4


def _variant_from_checkpoint(path: str) -> str:
    name = os.path.basename(path).lower()
    match = re.search(r"sapiens2_(0\.4b|0\.8b|1b|5b)", name)
    return match.group(1) if match else "0.8b"


def _to_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        return value.detach().float().cpu().numpy()
    return np.asarray(value, dtype=np.float32)


def _load_runtime(args) -> dict:
    import sapiens

    if not os.path.isfile(args.model):
        raise FileNotFoundError(f"Sapiens2 checkpoint not found: {args.model}")
    sapiens_package = os.path.dirname(os.path.abspath(sapiens.__file__))
    sapiens_repo = os.path.dirname(sapiens_package)
    pose_root = os.path.join(sapiens_package, "pose")
    os.chdir(pose_root)
    if sapiens_repo not in sys.path:
        sys.path.insert(0, sapiens_repo)

    from sapiens.pose.datasets import UDPHeatmap, parse_pose_metainfo
    from sapiens.pose.models import init_model

    variant = _variant_from_checkpoint(args.model)
    config = os.path.join(
        pose_root,
        "configs",
        "keypoints308",
        "shutterstock_goliath_3po",
        f"sapiens2_{variant}_keypoints308_shutterstock_goliath_3po-1024x768.py",
    )
    if not os.path.isfile(config):
        raise FileNotFoundError(f"Sapiens2 config not found for variant {variant}: {config}")

    started = time.time()
    model = init_model(config, os.path.abspath(args.model), device=args.device)
    model.pose_metainfo = parse_pose_metainfo(dict(from_file=os.path.join(pose_root, "configs", "_base_", "keypoints308.py")))
    if model.cfg.num_keypoints != 308:
        raise ValueError(f"unsupported Sapiens2 keypoint count: {model.cfg.num_keypoints}")
    codec_type = model.cfg.codec.pop("type")
    if codec_type != "UDPHeatmap":
        raise ValueError(f"unsupported Sapiens2 codec: {codec_type}")
    model.codec = UDPHeatmap(**model.cfg.codec)
    model.eval()
    flip_test = bool(model.cfg.val_cfg is not None and model.cfg.val_cfg.get("flip_test", False))
    flip_indices = list(model.pose_metainfo["flip_indices"])
    load_seconds = round(time.time() - started, 2)
    # 1B/5B in fp32 are close to the 16 GB VRAM limit with multi-person crops.
    max_batch = 1 if variant in ("1b", "5b") else MAX_BATCH
    return {
        "model": model,
        "device": args.device,
        "variant": variant,
        "flip_test": flip_test,
        "flip_indices": flip_indices,
        "max_batch": max_batch,
        "info": {
            "variant": variant,
            "checkpoint": os.path.abspath(args.model),
            "device": args.device,
            "load_seconds": load_seconds,
            "flip_test": flip_test,
        },
    }


def _predict(runtime: dict, request: dict) -> dict:
    image_path = request.get("image_path")
    instances = request.get("instances") or []
    if not image_path or not os.path.isfile(image_path):
        raise FileNotFoundError(f"image not found: {image_path}")
    if not instances:
        return {"image_size": [], "instances": []}

    image = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"failed to decode image: {image_path}")
    height, width = image.shape[:2]
    model = runtime["model"]
    results = []
    batch_size = max(1, int(runtime.get("max_batch", MAX_BATCH)))

    for start in range(0, len(instances), batch_size):
        chunk = instances[start:start + batch_size]
        inputs_list = []
        samples_list = []
        for instance in chunk:
            bbox = np.asarray(instance.get("bbox"), dtype=np.float32).reshape(1, 4)
            data_info = dict(img=image)
            data_info["bbox"] = bbox
            data_info["bbox_score"] = np.ones(1, dtype=np.float32)
            data = model.pipeline(data_info)
            data = model.data_preprocessor(data)
            inputs_list.append(data["inputs"])
            samples_list.append(data["data_samples"])

        inputs = torch.cat(inputs_list, dim=0)
        with torch.inference_mode():
            pred = model(inputs)
            if runtime["flip_test"]:
                pred_flipped = model(inputs.flip(-1)).flip(-1)
                flip_indices = runtime["flip_indices"]
                if len(flip_indices) != pred_flipped.shape[1]:
                    raise ValueError("Sapiens2 flip_indices do not match keypoint count")
                pred_flipped = pred_flipped[:, flip_indices]
                pred = (pred + pred_flipped) / 2.0
        pred_np = pred.float().cpu().numpy()

        for index, sample in enumerate(samples_list):
            keypoints, scores = model.codec.decode(pred_np[index])
            meta = sample["meta"]
            input_size = _to_numpy(meta["input_size"])
            bbox_center = _to_numpy(meta["bbox_center"])
            bbox_scale = _to_numpy(meta["bbox_scale"])
            keypoints = _to_numpy(keypoints)
            scores = _to_numpy(scores).reshape(-1)
            keypoints = keypoints.reshape(-1, 2)
            keypoints = keypoints / input_size.reshape(-1, 2)[0] * bbox_scale.reshape(-1, 2)[0] + bbox_center.reshape(-1, 2)[0] - 0.5 * bbox_scale.reshape(-1, 2)[0]

            coco = []
            for kp_index in range(COCO17_COUNT):
                if kp_index < len(keypoints):
                    x, y = keypoints[kp_index]
                    score = float(scores[kp_index]) if kp_index < len(scores) else 0.0
                    score = max(0.0, min(1.0, score))
                    coco.append([round(float(x), 2), round(float(y), 2), round(score, 4)])
                else:
                    coco.append(None)
            instance = chunk[index]
            results.append(
                {
                    "id": instance.get("id"),
                    "bbox": [round(float(v), 2) for v in np.asarray(instance.get("bbox"), dtype=float).reshape(-1)[:4]],
                    "keypoints": coco,
                }
            )
    return {"image_size": [width, height], "instances": results}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    return run_jsonl_worker(PROVIDER, lambda: _load_runtime(args), _predict)


if __name__ == "__main__":
    raise SystemExit(main())
