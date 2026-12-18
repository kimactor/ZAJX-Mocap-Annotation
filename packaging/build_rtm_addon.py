# -*- coding: utf-8 -*-
"""Build the bundled RTM pose CPU/GPU ONNX addon zip.

The zip is large (~215 MB) and intentionally not stored in Git; run this
script before PyInstaller if `packaging/vendor/rtm-py312-win64.zip` is missing.

Usage:
  C:\\Users\\max\\miniconda3\\envs\\label\\python.exe packaging\\build_rtm_addon.py
Optional env:
  PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import zipfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WHEEL_DIR = os.path.join(ROOT, "build", "rtm-addon-wheels")
STAGE_DIR = os.path.join(ROOT, "build", "rtm-addon-stage")
OUT_ZIP = os.path.join(ROOT, "packaging", "vendor", "rtm-py312-win64.zip")
REQUIREMENTS = (
    "onnxruntime-gpu==1.22.0",
    "rtmlib==0.0.16",
    "coloredlogs==15.0.1",
    "humanfriendly==10.1",
    "flatbuffers==26.12.11",
    "pyreadline3==3.5.6",
)
PACKAGES = ("onnxruntime", "rtmlib", "coloredlogs", "humanfriendly", "flatbuffers", "pyreadline3")
ONNXRUNTIME_GPU_WHEEL_SHA256 = "89cfd71e1ba17a4668e8770e344f22cde64bfd70b2ad3d03b8a390d4414b5995"


def _download_wheels() -> None:
    os.makedirs(WHEEL_DIR, exist_ok=True)
    wheel = os.path.join(WHEEL_DIR, "onnxruntime_gpu-1.22.0-cp312-cp312-win_amd64.whl")
    pure_packages = ("rtmlib", "coloredlogs", "humanfriendly", "flatbuffers", "pyreadline3")
    have_all = os.path.isfile(wheel) and all(
        any(
            name.startswith(package + "-") and name.endswith(".whl")
            for name in os.listdir(WHEEL_DIR)
        )
        for package in pure_packages
    )
    if not have_all:
        cmd = [
            sys.executable,
            "-m",
            "pip",
            "download",
            "--no-deps",
            "--only-binary=:all:",
            "--python-version",
            "3.12",
            "--platform",
            "win_amd64",
            "--implementation",
            "cp",
            "--abi",
            "cp312",
            "--dest",
            WHEEL_DIR,
            *REQUIREMENTS,
        ]
        subprocess.run(cmd, check=True)
    if not os.path.isfile(wheel):
        raise SystemExit(f"missing wheel: {wheel}")
    digest = hashlib.sha256()
    with open(wheel, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != ONNXRUNTIME_GPU_WHEEL_SHA256:
        raise SystemExit("onnxruntime-gpu wheel SHA256 mismatch")


def _build_zip() -> tuple[int, str]:
    if os.path.isdir(STAGE_DIR):
        import shutil

        shutil.rmtree(STAGE_DIR)
    os.makedirs(STAGE_DIR, exist_ok=True)
    for name in os.listdir(WHEEL_DIR):
        if not name.endswith(".whl"):
            continue
        with zipfile.ZipFile(os.path.join(WHEEL_DIR, name)) as zf:
            zf.extractall(STAGE_DIR)
    os.makedirs(os.path.dirname(OUT_ZIP), exist_ok=True)
    tmp = OUT_ZIP + ".tmp"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for pkg in PACKAGES:
            pkg_dir = os.path.join(STAGE_DIR, pkg)
            if not os.path.isdir(pkg_dir):
                raise SystemExit(f"missing package in wheels: {pkg}")
            for root, dirs, files in os.walk(pkg_dir):
                dirs[:] = [d for d in dirs if d != "__pycache__"]
                for fname in files:
                    if fname.endswith((".pyc", ".pyo")):
                        continue
                    src = os.path.join(root, fname)
                    rel = os.path.relpath(src, pkg_dir)
                    arc = os.path.join("Lib", "site-packages", pkg, rel).replace("\\", "/")
                    zf.write(src, arc)
    os.replace(tmp, OUT_ZIP)
    digest = hashlib.sha256()
    with open(OUT_ZIP, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return os.path.getsize(OUT_ZIP), digest.hexdigest()


def _update_metadata(size: int, sha: str) -> None:
    catalog_path = os.path.join(ROOT, "zajx_mocap_annotation", "mcrec", "rtm_catalog.py")
    if os.path.isfile(catalog_path):
        text = open(catalog_path, "r", encoding="utf-8").read()
        head, sep, tail = text.partition("RTM_ADDON = ")
        if sep:
            tail = re.sub(r"'size': \d+", f"'size': {size}", tail, count=1)
            tail = re.sub(r"'sha256': '[0-9a-f]+'", f"'sha256': '{sha}'", tail, count=1)
            open(catalog_path, "w", encoding="utf-8", newline="\n").write(head + sep + tail)
    manifest_path = os.path.join(ROOT, "packaging", "runtime-release", "runtime_manifest.json")
    if os.path.isfile(manifest_path):
        data = json.load(open(manifest_path, "r", encoding="utf-8"))
        addon = (data.get("addons") or {}).get("rtm")
        if isinstance(addon, dict):
            addon["size"] = size
            addon["sha256"] = sha
            open(manifest_path, "w", encoding="utf-8", newline="\n").write(
                json.dumps(data, ensure_ascii=False, indent=2) + "\n"
            )


def main() -> int:
    _download_wheels()
    size, sha = _build_zip()
    _update_metadata(size, sha)
    print(f"built {OUT_ZIP}\nsize={size}\nsha256={sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
