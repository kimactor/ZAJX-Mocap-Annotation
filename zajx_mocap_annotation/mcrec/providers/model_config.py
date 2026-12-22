# -*- coding: utf-8 -*-
"""Persistent model/runtime settings for MCRec AI pre-annotation."""
from __future__ import annotations

import base64
import ctypes
import json
import os
from dataclasses import asdict, dataclass, field

from zajx_mocap_annotation.config.paths import get_app_root_dir

ENV_CONFIG_PATH = "ZAJX_MOCAP_MODEL_CONFIG"
_DPAPI_PREFIX = "dpapi:"


class _DataBlob(ctypes.Structure):
    _fields_ = [("cbData", ctypes.c_uint32), ("pbData", ctypes.POINTER(ctypes.c_char))]


def _dpapi_transform(data: bytes, protect: bool) -> bytes:
    """Run CryptProtectData / CryptUnprotectData for the current Windows user."""
    if os.name != "nt":
        raise OSError("Windows DPAPI is required to encrypt or decrypt secrets")
    from ctypes import wintypes

    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    crypt = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
    crypt.argtypes = [
        ctypes.POINTER(_DataBlob),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(_DataBlob),
    ]
    crypt.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p

    buffer = ctypes.create_string_buffer(data, len(data))
    in_blob = _DataBlob(len(data), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_char)))
    out_blob = _DataBlob()
    if not crypt(ctypes.byref(in_blob), None, None, None, None, 0x1, ctypes.byref(out_blob)):
        raise OSError(f"DPAPI {'encrypt' if protect else 'decrypt'} failed (WinError {ctypes.get_last_error()})")
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(ctypes.cast(out_blob.pbData, ctypes.c_void_p))


def protect_secret(value: str) -> str:
    """Encrypt a secret for the current Windows user; returns a ``dpapi:`` token."""
    text = (value or "").strip()
    if not text:
        return ""
    raw = _dpapi_transform(text.encode("utf-8"), True)
    return _DPAPI_PREFIX + base64.b64encode(raw).decode("ascii")


def unprotect_secret(token: str) -> str:
    """Decrypt a ``dpapi:`` token; returns "" when missing, corrupt or another user's."""
    text = (token or "").strip()
    if not text.startswith(_DPAPI_PREFIX) or os.name != "nt":
        return ""
    try:
        raw = base64.b64decode(text[len(_DPAPI_PREFIX):], validate=True)
    except ValueError:
        return ""
    if not raw:
        return ""
    try:
        return _dpapi_transform(raw, False).decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return ""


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
    # LAN VLM (e.g. Qwen4-VL) endpoint for box pre-review; the API key stays in
    # memory and is only persisted DPAPI-encrypted as vlm_api_key_enc.
    vlm_base_url: str = ""
    vlm_model: str = ""
    vlm_api_key: str = ""
    vlm_concurrency: int = 1
    vlm_timeout: float = 60.0
    config_path: str = field(default="", repr=False, compare=False)

    def to_dict(self) -> dict:
        data = asdict(self)
        data.pop("config_path", None)
        secret = data.pop("vlm_api_key", "")
        data["vlm_api_key_enc"] = protect_secret(secret)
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
                    "vlm_base_url",
                    "vlm_model",
                ):
                    value = data.get(key)
                    if isinstance(value, str) and value.strip():
                        setattr(settings, key, value.strip())
                conf_value = data.get("yolo_conf")
                if isinstance(conf_value, (int, float)) and 0.0 < float(conf_value) < 1.0:
                    settings.yolo_conf = float(conf_value)
                concurrency = data.get("vlm_concurrency")
                if isinstance(concurrency, (int, float)) and not isinstance(concurrency, bool):
                    settings.vlm_concurrency = max(1, min(64, int(concurrency)))
                timeout = data.get("vlm_timeout")
                if isinstance(timeout, (int, float)) and not isinstance(timeout, bool) and float(timeout) > 0:
                    settings.vlm_timeout = float(timeout)
                token = data.get("vlm_api_key_enc")
                if isinstance(token, str) and token.strip():
                    settings.vlm_api_key = unprotect_secret(token)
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
