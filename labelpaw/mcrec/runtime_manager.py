# -*- coding: utf-8 -*-
"""Portable base runtime and per-model bundle manager for MCRec.

Design:
- One shared immutable base runtime (Python + torch + common libraries).
- Each model bundle lives in ``data/bundles/<id>`` with its own weights/model
  files, private venv (inherits base via --system-site-packages) and caches.
- Bundle installs are transactional: download to staging, verify size/sha256,
  create venv, run worker self-check, then atomically move into place. Any
  failure removes the staging directory and leaves other bundles/base intact.
- Uninstall removes only the bundle directory.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime
from typing import Callable, Optional

from labelpaw.config.paths import get_app_root_dir

RUNTIME_REPO_ID = "Maxjin/labelpaw-runtime-base"
# Pinned commit containing runtime zip, runtime_manifest.json and bundles_manifest.json.
RUNTIME_REVISION = "0b99360570b7cabafa3926a83af13087ba221e60"
RUNTIME_ID = "py312-torch271-cu128"
RUNTIME_MANIFEST_NAME = "runtime_manifest.json"
BUNDLES_MANIFEST_NAME = "bundles_manifest.json"
MODELSCOPE_URL_TEMPLATE = "https://modelscope.cn/models/{repo_id}/resolve/{revision}/{path}"
CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
CHUNK_SIZE = 1024 * 1024
LARGE_FILE_NOTICE_S = 0.5
CATALOG_BUNDLE_IDS = ("sapiens2-pose-1b", "locateanything3b", "yolo11s-detect", "yolo11s-pose")


class RuntimeManagerError(RuntimeError):
    """Base runtime or model bundle operation failed."""


class RuntimeCancelled(RuntimeManagerError):
    """User cancelled an install/download operation."""


def default_data_dir() -> str:
    return os.path.join(get_app_root_dir(), "data")


def _safe_name(name: str) -> str:
    return "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in str(name)).strip("._") or "bundle"


def sha256_file(path: str, cancel_check: Optional[Callable[[], bool]] = None) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            if cancel_check and cancel_check():
                raise RuntimeCancelled("已取消")
            chunk = f.read(CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


class RuntimeManager:
    def __init__(
        self,
        data_dir: Optional[str] = None,
        repo_id: str = RUNTIME_REPO_ID,
        revision: str = RUNTIME_REVISION,
        url_template: str = MODELSCOPE_URL_TEMPLATE,
        venv_factory: Optional[Callable[[str, str, str], str]] = None,
        selftest_runner: Optional[Callable[[str, str, str], None]] = None,
        runtime_probe: Optional[Callable[[str], bool]] = None,
        device: str = "cuda:0",
    ):
        self.data_dir = os.path.abspath(data_dir or default_data_dir())
        self.repo_id = repo_id
        self.revision = revision
        self.url_template = url_template
        self.device = device
        self._venv_factory = venv_factory
        self._selftest_runner = selftest_runner
        self._runtime_probe = runtime_probe

    # ---------- paths ----------
    @property
    def runtime_root(self) -> str:
        return os.path.join(self.data_dir, "runtime-base", RUNTIME_ID)

    @property
    def bundles_root(self) -> str:
        return os.path.join(self.data_dir, "bundles")

    @property
    def downloads_root(self) -> str:
        return os.path.join(self.data_dir, "cache", "downloads")

    @property
    def base_python(self) -> str:
        return os.path.join(self.runtime_root, "python.exe")

    def bundle_dir(self, bundle_id: str) -> str:
        return os.path.join(self.bundles_root, _safe_name(bundle_id))

    def bundle_manifest_path(self, bundle_id: str) -> str:
        return os.path.join(self.bundle_dir(bundle_id), "manifest.json")

    def bundle_python(self, bundle_id: str) -> str:
        return os.path.join(self.bundle_dir(bundle_id), "venv", "Scripts", "python.exe")

    def bundle_installed(self, bundle_id: str) -> bool:
        manifest = self.bundle_manifest_path(bundle_id)
        if not os.path.isfile(manifest):
            return False
        if not os.path.isfile(self.bundle_python(bundle_id)):
            return False
        return True

    def base_installed(self) -> bool:
        marker = os.path.join(self.runtime_root, ".labelpaw_runtime.json")
        return os.path.isfile(self.base_python) and os.path.isfile(marker)

    # ---------- URLs / manifests ----------
    def file_url(self, repo_id: str, revision: str, path: str) -> str:
        return self.url_template.format(
            repo_id=repo_id.strip("/"),
            revision=urllib.parse.quote(revision, safe=""),
            path=urllib.parse.quote(path.lstrip("/"), safe="/"),
        )

    def _fetch_json(self, name: str, repo_id: Optional[str] = None, revision: Optional[str] = None) -> dict:
        url = self.file_url(repo_id or self.repo_id, revision or self.revision, name)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "LabelPaw/1.0"}), timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            raise RuntimeManagerError(f"读取清单失败 {url}: {exc}") from exc

    def runtime_manifest(self) -> dict:
        return self._fetch_json(RUNTIME_MANIFEST_NAME)

    def bundles_manifest(self) -> dict:
        return self._fetch_json(BUNDLES_MANIFEST_NAME)

    def _emit(self, cb, done: int, total: int, message: str) -> None:
        if cb is not None:
            try:
                cb(int(done), int(max(0, total)), str(message))
            except Exception:
                pass

    @staticmethod
    def _check_cancel(cancel_check) -> None:
        if cancel_check and cancel_check():
            raise RuntimeCancelled("已取消")

    # ---------- download helper ----------
    def _download_verified(
        self,
        url: str,
        dest: str,
        size: Optional[int],
        sha256: Optional[str],
        progress: Callable[[int, str], None],
        cancel_check=None,
        label: str = "",
    ) -> None:
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        part = dest + ".part"
        expected_size = int(size) if size else None
        if os.path.isfile(dest):
            if (expected_size is None or os.path.getsize(dest) == expected_size) and (
                not sha256 or sha256_file(dest, cancel_check).lower() == sha256.lower()
            ):
                progress(expected_size or os.path.getsize(dest), label)
                return
            os.remove(dest)
        # If a complete partial exists, verify and promote without network.
        if os.path.isfile(part) and expected_size is not None and os.path.getsize(part) == expected_size:
            if not sha256 or sha256_file(part, cancel_check).lower() == sha256.lower():
                os.replace(part, dest)
                progress(expected_size, label)
                return
        existing = os.path.getsize(part) if os.path.isfile(part) else 0
        if expected_size is not None and existing > expected_size:
            os.remove(part)
            existing = 0
        headers = {"User-Agent": "LabelPaw/1.0"}
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
        try:
            resp = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120)
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and existing > 0:
                os.remove(part)
                existing = 0
                resp = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "LabelPaw/1.0"}), timeout=120)
            else:
                raise RuntimeManagerError(f"下载失败 {label} ({exc.code}): {url}") from exc
        except Exception as exc:
            raise RuntimeManagerError(f"下载失败 {label}: {exc}") from exc
        with resp:
            status = getattr(resp, "status", 200)
            if existing > 0 and status != 206:
                existing = 0
            content_length = resp.headers.get("Content-Length")
            if expected_size is None and content_length:
                expected_size = existing + int(content_length)
            mode = "ab" if existing > 0 else "wb"
            done = existing
            with open(part, mode) as f:
                while True:
                    self._check_cancel(cancel_check)
                    chunk = resp.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    f.write(chunk)
                    done += len(chunk)
                    progress(done, label)
        if expected_size is not None and os.path.getsize(part) != expected_size:
            raise RuntimeManagerError(f"下载文件大小不符 {label}: {os.path.getsize(part)} != {expected_size}")
        if sha256:
            if sha256_file(part, cancel_check).lower() != sha256.lower():
                os.remove(part)
                raise RuntimeManagerError(f"文件 SHA256 校验失败: {label}")
        os.replace(part, dest)

    # ---------- base runtime ----------
    def ensure_base_runtime(self, progress_cb=None, cancel_check=None) -> str:
        if self.base_installed():
            return self.base_python
        manifest = self.runtime_manifest()
        archive_name = str(manifest.get("archive") or "")
        archive_size = int(manifest.get("archive_size") or 0)
        archive_sha = str(manifest.get("archive_sha256") or "")
        if not archive_name or not archive_sha or archive_size <= 0:
            raise RuntimeManagerError("基础运行时清单无效")
        download_dir = self.downloads_root
        archive_path = os.path.join(download_dir, _safe_name(archive_name))
        os.makedirs(download_dir, exist_ok=True)
        os.makedirs(os.path.dirname(self.runtime_root), exist_ok=True)
        staging = os.path.join(os.path.dirname(self.runtime_root), f".staging-{RUNTIME_ID}-{os.getpid()}")

        def dl_progress(done: int, label: str) -> None:
            self._emit(progress_cb, min(done, archive_size), archive_size, f"下载基础运行时: {done / 1024 / 1024:.0f} / {archive_size / 1024 / 1024:.0f} MB")

        self._download_verified(
            self.file_url(self.repo_id, self.revision, archive_name),
            archive_path,
            archive_size,
            archive_sha,
            dl_progress,
            cancel_check,
            archive_name,
        )
        try:
            if os.path.isdir(staging):
                shutil.rmtree(staging)
            os.makedirs(staging, exist_ok=True)
            with zipfile.ZipFile(archive_path) as zf:
                infos = zf.infolist()
                total = max(1, len(infos))
                for index, info in enumerate(infos):
                    self._check_cancel(cancel_check)
                    zf.extract(info, staging)
                    if index % 200 == 0 or index == total - 1:
                        self._emit(progress_cb, index + 1, total, f"解压基础运行时: {index + 1}/{total}")
            marker = {
                "runtime_id": RUNTIME_ID,
                "repo_id": self.repo_id,
                "revision": self.revision,
                "archive": archive_name,
                "archive_sha256": archive_sha,
                "installed_at": datetime.now().isoformat(timespec="seconds"),
                "manifest": manifest,
            }
            with open(os.path.join(staging, ".labelpaw_runtime.json"), "w", encoding="utf-8") as f:
                json.dump(marker, f, ensure_ascii=False, indent=2)
            probe = self._runtime_probe or (lambda folder: os.path.isfile(os.path.join(folder, "python.exe")))
            if not probe(staging):
                raise RuntimeManagerError("基础运行时自检失败：未找到可用的 python.exe")
            if os.path.isdir(self.runtime_root):
                shutil.rmtree(self.runtime_root)
            os.replace(staging, self.runtime_root)
            # Archive no longer needed after a successful install.
            try:
                os.remove(archive_path)
            except OSError:
                pass
            self._emit(progress_cb, archive_size, archive_size, "基础运行时安装完成")
            return self.base_python
        except Exception:
            if os.path.isdir(staging):
                shutil.rmtree(staging, ignore_errors=True)
            raise

    def uninstall_base_runtime(self, force: bool = False) -> None:
        dependent = [bid for bid in self._known_bundle_ids() if self.bundle_installed(bid)]
        if dependent and not force:
            raise RuntimeManagerError(f"仍有模型 bundle 依赖基础运行时: {', '.join(dependent)}")
        if os.path.isdir(self.runtime_root):
            shutil.rmtree(self.runtime_root)
        for folder in (os.path.dirname(self.runtime_root),):
            if os.path.isdir(folder) and not os.listdir(folder):
                try:
                    os.rmdir(folder)
                except OSError:
                    pass

    def _known_bundle_ids(self) -> list[str]:
        if not os.path.isdir(self.bundles_root):
            return []
        return sorted(name for name in os.listdir(self.bundles_root) if os.path.isfile(os.path.join(self.bundles_root, name, "manifest.json")))

    # ---------- bundle venv / selftest ----------
    def _bundle_env(self, bundle_root: str) -> dict:
        env = dict(os.environ)
        for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP"):
            env.pop(key, None)
        cache_root = os.path.join(bundle_root, "cache")
        for key, sub in (
            ("TORCH_HOME", "torch"),
            ("HF_HOME", "huggingface"),
            ("HUGGINGFACE_HUB_CACHE", os.path.join("huggingface", "hub")),
            ("XDG_CACHE_HOME", "xdg"),
            ("YOLO_CONFIG_DIR", "ultralytics"),
            ("MODELSCOPE_CACHE", "modelscope"),
            ("MPLCONFIGDIR", "matplotlib"),
        ):
            path = os.path.join(cache_root, sub)
            os.makedirs(path, exist_ok=True)
            env[key] = path
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"
        return env

    def _create_venv(self, base_python: str, bundle_root: str, bundle_id: str) -> str:
        if self._venv_factory is not None:
            return self._venv_factory(base_python, bundle_root, bundle_id)
        venv_dir = os.path.join(bundle_root, "venv")
        result = subprocess.run(
            [base_python, "-m", "venv", "--system-site-packages", "--without-pip", venv_dir],
            capture_output=True,
            text=True,
            timeout=240,
            creationflags=CREATE_NO_WINDOW,
        )
        if result.returncode != 0:
            raise RuntimeManagerError(f"创建 bundle venv 失败: {(result.stderr or result.stdout or '').strip()[-400:]}")
        venv_python = os.path.join(venv_dir, "Scripts", "python.exe")
        if not os.path.isfile(venv_python):
            raise RuntimeManagerError("创建 bundle venv 后未找到 python.exe")
        return venv_python

    def _run_selftest(self, bundle_id: str, bundle_root: str, venv_python: str, spec: Optional[dict] = None) -> None:
        if self._selftest_runner is not None:
            self._selftest_runner(bundle_id, bundle_root, venv_python)
            return
        try:
            from .providers.process_client import worker_script_path
        except Exception as exc:
            raise RuntimeManagerError(f"无法定位 worker 脚本: {exc}") from exc
        provider = str((spec or {}).get("provider") or "")
        if bundle_id == "sapiens2-pose-1b" or provider == "sapiens2":
            worker = "sapiens2_worker.py"
            model = os.path.join(bundle_root, "weights", "sapiens2_1b_pose.safetensors")
            args = [venv_python, "-u", worker_script_path(worker), "--model", model, "--device", self.device]
        elif bundle_id == "locateanything3b" or provider in ("locateanything", "locateanything3b"):
            worker = "locateanything_worker.py"
            model = os.path.join(bundle_root, "model")
            args = [venv_python, "-u", worker_script_path(worker), "--model", model, "--device", self.device]
        elif provider in ("yolo_detect", "yolo_pose") or bundle_id.startswith("yolo"):
            task = "detect" if provider == "yolo_detect" or bundle_id.endswith("detect") else "pose"
            files = (spec or {}).get("files") or []
            weight_rel = ""
            for item in files:
                local = str(item.get("local") or "")
                if local.lower().endswith((".pt", ".onnx")):
                    weight_rel = local
                    break
            if not weight_rel:
                weight_rel = "weights/yolo11s.pt" if task == "detect" else "weights/yolo11s-pose.pt"
            model = os.path.join(bundle_root, weight_rel.replace("/", os.sep))
            args = [venv_python, "-u", worker_script_path("yolo_worker.py"), "--model", model, "--task", task, "--device", self.device]
        else:
            raise RuntimeManagerError(f"未知 bundle 类型: {bundle_id}")
        try:
            result = subprocess.run(
                args,
                input="",
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=420,
                env=self._bundle_env(bundle_root),
                creationflags=CREATE_NO_WINDOW,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeManagerError("模型自检超时（420 秒）") from exc
        ready = False
        for line in (result.stdout or "").splitlines():
            try:
                event = json.loads(line.strip())
            except ValueError:
                continue
            if isinstance(event, dict) and event.get("event") == "ready":
                ready = True
                break
        if result.returncode != 0 or not ready:
            tail = "\n".join((result.stderr or "").splitlines()[-8:])
            raise RuntimeManagerError(f"模型自检失败（exit={result.returncode}）: {tail[-700:]}")

    def install_bundle(self, bundle_id: str, progress_cb=None, cancel_check=None) -> dict:
        manifests = self.bundles_manifest()
        spec = (manifests.get("bundles") or {}).get(bundle_id)
        if not isinstance(spec, dict):
            raise RuntimeManagerError(f"未知模型 bundle: {bundle_id}")
        progress_cb and self._emit(progress_cb, 0, 100, "检查基础运行时...")
        base_python = self.ensure_base_runtime(progress_cb, cancel_check)

        bundle_root = self.bundle_dir(bundle_id)
        safe_id = _safe_name(bundle_id)
        staging = os.path.join(self.bundles_root, f".staging-{safe_id}-{os.getpid()}")
        os.makedirs(self.bundles_root, exist_ok=True)
        if os.path.isdir(staging):
            shutil.rmtree(staging)
        files = spec.get("files") or []
        total_bytes = sum(int(item.get("size") or 0) for item in files)
        base_done = 0
        title = str(spec.get("title") or bundle_id)
        repo_id = str(spec.get("repo_id") or "")
        revision = str(spec.get("revision") or "master")
        try:
            for item in files:
                remote = str(item.get("remote") or "")
                local = _safe_relpath(str(item.get("local") or remote))
                size = int(item.get("size") or 0)
                sha = str(item.get("sha256") or "")
                dest = os.path.join(staging, local.replace("/", os.sep))
                file_base = base_done
                file_size = max(0, size)

                def dl_cb(done: int, _label: str, _fb=file_base, _fs=file_size, _remote=remote, _title=title) -> None:
                    self._emit(progress_cb, _fb + done, total_bytes, f"下载 {_title}: {_remote}")

                self._download_verified(
                    self.file_url(repo_id, revision, remote),
                    dest,
                    file_size or None,
                    sha or None,
                    dl_cb,
                    cancel_check,
                    remote,
                )
                base_done += file_size
                self._emit(progress_cb, base_done, total_bytes, f"已校验 {remote}")

            self._check_cancel(cancel_check)
            self._emit(progress_cb, total_bytes, total_bytes, f"创建 {title} 隔离环境 venv...")
            venv_python = self._create_venv(base_python, staging, bundle_id)
            now = datetime.now().isoformat(timespec="seconds")
            bundle_manifest = {
                "schema": 1,
                "id": bundle_id,
                "provider": spec.get("provider"),
                "title": title,
                "description": spec.get("description", ""),
                "repo_id": repo_id,
                "revision": revision,
                "license": spec.get("license", ""),
                "files": files,
                "base_runtime": RUNTIME_ID,
                "venv_python": "venv/Scripts/python.exe",
                "settings_mapping": spec.get("settings_mapping", {}),
                "installed_at": now,
            }
            with open(os.path.join(staging, "manifest.json"), "w", encoding="utf-8") as f:
                json.dump(bundle_manifest, f, ensure_ascii=False, indent=2)
            self._emit(progress_cb, total_bytes, total_bytes, f"{title} 自检中（加载模型）...")
            self._run_selftest(bundle_id, staging, venv_python, spec)
            self._check_cancel(cancel_check)
            # Atomic-ish replacement with rollback on move failure.
            backup = os.path.join(self.bundles_root, f".trash-{safe_id}-{int(time.time())}")
            had_old = os.path.isdir(bundle_root)
            if had_old:
                os.replace(bundle_root, backup)
            try:
                os.replace(staging, bundle_root)
            except Exception:
                if had_old and os.path.isdir(backup) and not os.path.isdir(bundle_root):
                    os.replace(backup, bundle_root)
                raise
            if had_old and os.path.isdir(backup):
                shutil.rmtree(backup, ignore_errors=True)
            self._emit(progress_cb, total_bytes, total_bytes, f"{title} 安装完成")
            return {
                "id": bundle_id,
                "title": title,
                "dir": bundle_root,
                "venv_python": self.bundle_python(bundle_id),
                "license": bundle_manifest["license"],
            }
        except Exception:
            if os.path.isdir(staging):
                shutil.rmtree(staging, ignore_errors=True)
            raise

    def uninstall_bundle(self, bundle_id: str) -> bool:
        path = self.bundle_dir(bundle_id)
        if not os.path.isdir(path):
            return False
        shutil.rmtree(path)
        return True

    def cleanup_stale(self) -> None:
        """Remove leftover staging dirs from interrupted installs."""
        for root in (self.bundles_root, os.path.dirname(self.runtime_root)):
            if not os.path.isdir(root):
                continue
            for name in os.listdir(root):
                if name.startswith(".staging-") or name.startswith(".trash-"):
                    shutil.rmtree(os.path.join(root, name), ignore_errors=True)

    # ---------- status / settings mapping ----------
    def bundle_file(self, bundle_id: str, relative: str) -> str:
        return os.path.join(self.bundle_dir(bundle_id), relative.replace("/", os.sep))

    def installed_info(self, bundle_id: str) -> Optional[dict]:
        path = self.bundle_manifest_path(bundle_id)
        if not os.path.isfile(path):
            return None
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def status(self) -> dict:
        result = {
            "base": {
                "installed": self.base_installed(),
                "dir": self.runtime_root,
                "python": self.base_python,
                "runtime_id": RUNTIME_ID,
            },
            "bundles": {},
        }
        ids = list(CATALOG_BUNDLE_IDS)
        for extra_id in self._known_bundle_ids():
            if extra_id not in ids:
                ids.append(extra_id)
        for bundle_id in ids:
            info = self.installed_info(bundle_id)
            result["bundles"][bundle_id] = {
                "installed": self.bundle_installed(bundle_id),
                "dir": self.bundle_dir(bundle_id),
                "manifest": info,
            }
        return result

    def apply_installed_to_settings(self, settings):
        """Update ModelSettings paths from installed bundles/base runtime."""
        changed = False
        # Clear paths that previously pointed into uninstalled bundles.
        sap_dir = self.bundle_dir("sapiens2-pose-1b")
        if not self.bundle_installed("sapiens2-pose-1b"):
            for attr in ("sapiens2_checkpoint", "sapiens2_python"):
                value = getattr(settings, attr, "")
                if value and os.path.abspath(value).startswith(os.path.abspath(sap_dir) + os.sep):
                    setattr(settings, attr, "")
                    changed = True
        if not self.bundle_installed("locateanything3b"):
            loc_dir = self.bundle_dir("locateanything3b")
            for attr in ("locateanything_model_dir", "locateanything_python"):
                value = getattr(settings, attr, "")
                if value and os.path.abspath(value).startswith(os.path.abspath(loc_dir) + os.sep):
                    setattr(settings, attr, "")
                    changed = True
        # YOLO: each installed YOLO bundle is independent; use the newest per task.
        yolo_bundles: list[tuple[str, str, dict]] = []
        for bundle_id in self._known_bundle_ids():
            if not self.bundle_installed(bundle_id):
                continue
            info = self.installed_info(bundle_id) or {}
            provider = info.get("provider")
            if provider in ("yolo_detect", "yolo_pose"):
                yolo_bundles.append((str(info.get("installed_at") or ""), bundle_id, info))
        yolo_bundles.sort(key=lambda item: item[0])
        # Clear weights whose files no longer exist (uninstalled bundles).
        for attr in ("yolo_detect_weights", "yolo_pose_weights"):
            value = getattr(settings, attr, "")
            if value and not os.path.isfile(value):
                settings_abs = os.path.abspath(value)
                if settings_abs.startswith(os.path.abspath(self.bundles_root) + os.sep):
                    setattr(settings, attr, "")
                    changed = True
        for provider, attr, default_rel in (
            ("yolo_detect", "yolo_detect_weights", "weights/yolo11s.pt"),
            ("yolo_pose", "yolo_pose_weights", "weights/yolo11s-pose.pt"),
        ):
            candidates = [item for item in yolo_bundles if item[2].get("provider") == provider]
            if not candidates:
                continue
            _, newest_id, newest_info = candidates[-1]
            rel = default_rel
            mapping = newest_info.get("settings_mapping") or {}
            if mapping.get(attr):
                rel = str(mapping[attr])
            weight_path = self.bundle_file(newest_id, rel)
            if os.path.isfile(weight_path) and getattr(settings, attr, "") != weight_path:
                setattr(settings, attr, weight_path)
                changed = True
        if yolo_bundles:
            _, active_id, _ = yolo_bundles[-1]
            active_python = self.bundle_python(active_id)
            if getattr(settings, "yolo_python", "") != active_python:
                settings.yolo_python = active_python
                changed = True
        elif self.base_installed():
            base_py = self.base_python
            if not getattr(settings, "yolo_python", "") or not os.path.isfile(settings.yolo_python):
                if settings.yolo_python != base_py:
                    settings.yolo_python = base_py
                    changed = True
        else:
            if getattr(settings, "yolo_python", "") and os.path.abspath(settings.yolo_python).startswith(os.path.abspath(os.path.dirname(self.runtime_root)) + os.sep):
                settings.yolo_python = ""
                changed = True
        if self.bundle_installed("sapiens2-pose-1b"):
            values = {
                "sapiens2_checkpoint": self.bundle_file("sapiens2-pose-1b", "weights/sapiens2_1b_pose.safetensors"),
                "sapiens2_python": self.bundle_python("sapiens2-pose-1b"),
            }
            for attr, value in values.items():
                if getattr(settings, attr, "") != value:
                    setattr(settings, attr, value)
                    changed = True
        if self.bundle_installed("locateanything3b"):
            values = {
                "locateanything_model_dir": self.bundle_file("locateanything3b", "model"),
                "locateanything_python": self.bundle_python("locateanything3b"),
            }
            for attr, value in values.items():
                if getattr(settings, attr, "") != value:
                    setattr(settings, attr, value)
                    changed = True
        return changed


def _safe_relpath(path: str) -> str:
    parts = []
    for part in path.replace("\\", "/").split("/"):
        if part in ("", ".", ".."):
            continue
        parts.append(part)
    if not parts:
        raise RuntimeManagerError(f"非法文件路径: {path}")
    return "/".join(parts)
