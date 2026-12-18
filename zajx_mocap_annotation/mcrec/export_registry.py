# -*- coding: utf-8 -*-
"""Registry of recent MCRec YOLO exports, shared with TrainingPlatform."""
from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Optional

from zajx_mocap_annotation.config.paths import get_app_root_dir


def registry_path() -> str:
    return os.path.join(get_app_root_dir(), "runs", "mcrec_exports.json")


def load_export_registry(path: Optional[str] = None) -> dict:
    target = path or registry_path()
    data = {"version": 1, "exports": {}}
    if os.path.isfile(target):
        try:
            with open(target, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict) and isinstance(loaded.get("exports"), dict):
                data = loaded
                data.setdefault("version", 1)
        except (OSError, ValueError):
            pass
    return data


def record_export(result, session_name: str, schema_id: str = "", path: Optional[str] = None) -> str:
    target = path or registry_path()
    data = load_export_registry(target)
    now = datetime.now().isoformat(timespec="seconds")
    data["exports"][result.task] = {
        "task": result.task,
        "session": session_name,
        "schema_id": schema_id,
        "dataset_dir": result.out_dir,
        "yaml_path": result.yaml_path,
        "train_images": int(result.train_images),
        "val_images": int(result.val_images),
        "instances": int(result.instances),
        "class_names": list(result.class_names or []),
        "kpt_shape": list(result.kpt_shape) if result.kpt_shape else None,
        "updated_at": now,
    }
    data["updated_at"] = now
    folder = os.path.dirname(os.path.abspath(target))
    if folder:
        os.makedirs(folder, exist_ok=True)
    tmp_path = target + ".tmp"
    with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, target)
    return target


def recent_exports(path: Optional[str] = None) -> list[dict]:
    """Return valid recent exports, newest first."""
    data = load_export_registry(path)
    entries = []
    for entry in data["exports"].values():
        if not isinstance(entry, dict):
            continue
        dataset_dir = str(entry.get("dataset_dir") or "")
        yaml_path = str(entry.get("yaml_path") or "")
        if dataset_dir and os.path.isdir(dataset_dir) and os.path.isfile(yaml_path):
            entries.append(entry)
    entries.sort(key=lambda item: str(item.get("updated_at") or ""), reverse=True)
    return entries
