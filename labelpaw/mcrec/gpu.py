# -*- coding: utf-8 -*-
"""Lightweight GPU memory preflight to avoid competing with training jobs."""
from __future__ import annotations

import os
import subprocess
from typing import Optional

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0

PROVIDER_VRAM_REQUIREMENT_MB = {
    "sapiens2": 6500,
    "locateanything": 7200,
    "yolo_detect": 900,
    "yolo_pose": 900,
    "rtmo": 2048,
    "rtmpose": 2048,
    "rtmw": 2560,
}
PROVIDER_LABELS = {
    "sapiens2": "Sapiens2 Pose 1B",
    "locateanything": "LocateAnything3B",
    "yolo_detect": "YOLO 检测",
    "yolo_pose": "YOLO 姿态",
    "rtmo": "RTMO 姿态",
    "rtmpose": "RTMPose 姿态",
    "rtmw": "RTMW 姿态",
}


def _device_index(device: str) -> Optional[int]:
    text = (device or "").strip().lower()
    if not text.startswith("cuda"):
        return None
    if ":" in text:
        try:
            return max(0, int(text.split(":", 1)[1]))
        except ValueError:
            return 0
    return 0


def query_free_vram_mb(device: str = "cuda:0") -> Optional[int]:
    """Return free GPU memory in MiB via nvidia-smi, or None if unavailable."""
    index = _device_index(device)
    if index is None:
        return None
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=4,
            creationflags=CREATE_NO_WINDOW,
        )
    except Exception:
        return None
    if result.returncode != 0:
        return None
    rows: list[tuple[int, int, int]] = []
    for line in (result.stdout or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            rows.append((int(parts[0]), int(float(parts[1])), int(float(parts[2]))))
        except ValueError:
            continue
    if not rows:
        return None
    for gpu_index, free_mb, _total_mb in rows:
        if gpu_index == index:
            return free_mb
    return rows[0][1]


def check_vram_before_load(device: str, provider: str, required_mb: Optional[int] = None) -> str:
    """Return a warning string if free VRAM is below the provider requirement."""
    if provider not in PROVIDER_VRAM_REQUIREMENT_MB and required_mb is None:
        return ""
    if _device_index(device) is None:
        return ""
    need = int(required_mb if required_mb is not None else PROVIDER_VRAM_REQUIREMENT_MB[provider])
    free = query_free_vram_mb(device)
    if free is None or free >= need:
        return ""
    label = PROVIDER_LABELS.get(provider, provider)
    return (
        f"当前 GPU 空闲显存约 {free / 1024:.1f} GB，低于 {label} 所需的安全余量约 {need / 1024:.1f} GB。\n"
        "为避免占用显存影响正在进行的训练/其他 GPU 任务，本次未启动该模型。\n"
        "可先释放显存或等待训练结束后重试；也可把“推理设备”改成 cpu（RTM 姿态模型支持 CPU 运行，不占显存）。"
    )


def check_vram_for_providers(device: str, providers: list[str]) -> str:
    """Batch preflight: ensure free VRAM covers the most demanding selected GPU model."""
    relevant = [p for p in providers if p in PROVIDER_VRAM_REQUIREMENT_MB]
    if not relevant or _device_index(device) is None:
        return ""
    need_provider = max(relevant, key=lambda p: PROVIDER_VRAM_REQUIREMENT_MB[p])
    need = PROVIDER_VRAM_REQUIREMENT_MB[need_provider]
    free = query_free_vram_mb(device)
    if free is None or free >= need:
        return ""
    labels = " / ".join(PROVIDER_LABELS.get(p, p) for p in dict.fromkeys(relevant))
    return (
        f"当前 GPU 空闲显存约 {free / 1024:.1f} GB，低于本次批量预标注所需的安全余量约 {need / 1024:.1f} GB"
        f"（{labels}）。\n为避免占用显存影响正在进行的训练/其他 GPU 任务，本次批量预标注未启动。\n"
        "可先释放显存或等待训练结束后重试；也可在“模型配置”把推理设备改为 cpu，或只选择不占显存的 CPU 模型。"
    )
