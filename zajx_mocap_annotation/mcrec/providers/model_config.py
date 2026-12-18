# -*- coding: utf-8 -*-
"""Persistent model/runtime settings for MCRec AI pre-annotation."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field

from zajx_mocap_annotation.config.paths import get_app_root_dir

ENV_CONFIG_PATH = "ZAJX_MOCAP_MODEL_CONFIG"


@dataclass
class ModelSettings:
    sapiens2_checkpoint: str = ""
    sapiens2_python: str = ""
    locateanything_model_dir: str = ""
    locateanything_python: str = ""
    yolo_python: str = ""
    yolo_detect_weights: str = ""
    yolo_pose_weights: str = ""
    rtmo_model_path: str = ""
    rtmpose_model_path: str = ""
    rtmw_model_path: str = ""
    rtm_python: str = ""
    yolo_conf: float = 0.25
    device: str = "cuda:0"
    config_path: str = field(default="", repr=False, compare=False)

    def to_dict(self) -> dict:
        data = asdict(self)
        data.pop("config_path", None)
        return data


def default_settings_path() -> str:
    env_path = os.environ.get(ENV_CONFIG_PATH, "").strip()
    if env_path:
        return env_path
    return os.path.join(get_app_root_dir(), "runs", "mcrec_models.json")


def find_env_python(env_names: tuple[str, ...] = ("sapiens2",)) -> str:
    """Locate a conda environment interpreter under common install roots."""
    home = os.path.expanduser("~")
    roots = [
        os.path.join(home, "miniconda3"),
        os.path.join(home, "anaconda3"),
        os.path.join(home, "miniforge3"),
        os.path.join(home, "mambaforge"),
    ]
    for root in roots:
        for env_name in env_names:
            if os.name == "nt":
                candidate = os.path.join(root, "envs", env_name, "python.exe")
            else:
                candidate = os.path.join(root, "envs", env_name, "bin", "python")
            if os.path.isfile(candidate):
                return candidate
    return ""


def default_model_settings() -> ModelSettings:
    models_dir = os.path.join(get_app_root_dir(), "models")
    checkpoint = os.path.join(models_dir, "sapiens2-pose-1b", "sapiens2_1b_pose.safetensors")
    env_python = find_env_python(("sapiens2", "locateanything"))
    yolo_python = find_env_python(("sapiens2", "ultralytics", "yolo")) or env_python
    return ModelSettings(
        sapiens2_checkpoint=checkpoint,
        sapiens2_python=env_python,
        locateanything_model_dir=os.path.join(models_dir, "LocateAnything3B"),
        locateanything_python=env_python,
        yolo_python=yolo_python,
        yolo_detect_weights="",
        yolo_pose_weights="",
        yolo_conf=0.25,
        device="cuda:0",
    )


def load_model_settings(path: str | None = None) -> ModelSettings:
    config_path = path or default_settings_path()
    settings = default_model_settings()
    settings.config_path = config_path
    if os.path.isfile(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                for key in (
                    "sapiens2_checkpoint",
                    "sapiens2_python",
                    "locateanything_model_dir",
                    "locateanything_python",
                    "yolo_python",
                    "yolo_detect_weights",
                    "yolo_pose_weights",
                    "rtmo_model_path",
                    "rtmpose_model_path",
                    "rtmw_model_path",
                    "rtm_python",
                    "device",
                ):
                    value = data.get(key)
                    if isinstance(value, str) and value.strip():
                        setattr(settings, key, value.strip())
                conf_value = data.get("yolo_conf")
                if isinstance(conf_value, (int, float)) and 0.0 < float(conf_value) < 1.0:
                    settings.yolo_conf = float(conf_value)
        except (OSError, ValueError):
            pass
    return settings


def save_model_settings(settings: ModelSettings, path: str | None = None) -> str:
    config_path = path or settings.config_path or default_settings_path()
    settings.config_path = config_path
    folder = os.path.dirname(config_path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    tmp_path = config_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(settings.to_dict(), f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, config_path)
    return config_path
