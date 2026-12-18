# -*- coding: utf-8 -*-
"""QProcess-based client for external AI pre-annotation workers.

Only one worker process is kept alive at a time so Sapiens2 and
LocateAnything3B do not compete for GPU memory. Requests are JSON lines.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Callable, Optional

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Signal

from .model_config import ModelSettings


def worker_script_path(filename: str) -> str:
    """Resolve a worker script on disk (also works for PyInstaller add-data)."""
    candidates = [os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(os.path.join(meipass, "zajx_mocap_annotation", "mcrec", "providers", filename))
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    return candidates[0]


def _bundle_root_from_python(python_path: str) -> Optional[str]:
    """Return bundle dir when python_path is a managed bundle venv interpreter."""
    path = os.path.abspath(python_path)
    parts = path.split(os.sep)
    if len(parts) >= 6 and parts[-3].lower() == "venv" and parts[-2].lower() == "scripts":
        root = os.sep.join(parts[:-3])
        if os.path.isfile(os.path.join(root, "manifest.json")):
            return root
    return None


def _apply_bundle_cache_env(env: QProcessEnvironment, python_path: str) -> None:
    bundle_root = _bundle_root_from_python(python_path)
    if not bundle_root:
        return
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
        try:
            os.makedirs(path, exist_ok=True)
        except OSError:
            continue
        env.insert(key, path)
    for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP"):
        if env.contains(key):
            env.remove(key)


class ModelService(QObject):
    """Spawns and talks to model worker processes through stdin/stdout JSONL."""

    statusChanged = Signal(str)

    def __init__(self, settings_provider: Callable[[], ModelSettings], parent=None, launcher=None):
        super().__init__(parent)
        self._settings_provider = settings_provider
        self._launcher = launcher or self._default_launch
        self._process: Optional[QProcess] = None
        self._provider: Optional[str] = None
        self._ready = False
        self._buffer = b""
        self._pending: dict[str, tuple[Callable, Callable]] = {}
        self._queued: list[dict] = []
        self._next_id = 0
        self._stderr_tail = ""
        self._failure_reason = ""

    # ---------- launch configuration ----------
    def _default_launch(self, provider: str):
        settings = self._settings_provider()
        if provider == "sapiens2":
            python = settings.sapiens2_python.strip()
            model = settings.sapiens2_checkpoint.strip()
            script = worker_script_path("sapiens2_worker.py")
            if not python or not os.path.isfile(python):
                raise ValueError("Sapiens2 运行环境尚未就绪，请先在“模型配置”中下载并安装模型，或下载共享运行环境。")
            if not model or not os.path.isfile(model):
                raise ValueError(f"Sapiens2 模型权重不存在，请在“模型配置”中下载安装，或重新选择本地权重。\n当前路径: {model}")
        elif provider == "locateanything":
            python = settings.locateanything_python.strip()
            model = settings.locateanything_model_dir.strip()
            script = worker_script_path("locateanything_worker.py")
            if not python or not os.path.isfile(python):
                raise ValueError("LocateAnything3B 运行环境尚未就绪，请先在“模型配置”中下载并安装模型，或下载共享运行环境。")
            if not model or not os.path.isdir(model):
                raise ValueError(f"LocateAnything3B 模型目录不存在，请在“模型配置”中下载安装，或重新选择本地模型目录。\n当前路径: {model}")
        elif provider in ("rtmo", "rtmpose", "rtmw"):
            attr = {"rtmo": "rtmo_model_path", "rtmpose": "rtmpose_model_path", "rtmw": "rtmw_model_path"}[provider]
            label = {"rtmo": "RTMO", "rtmpose": "RTMPose", "rtmw": "RTMW"}[provider]
            python = settings.rtm_python.strip()
            model = str(getattr(settings, attr, "") or "").strip()
            script = worker_script_path("rtm_pose_worker.py")
            if not python or not os.path.isfile(python):
                raise ValueError(f"{label} 运行环境尚未就绪，请先在“模型配置”中下载并安装 RTM 姿态模型/共享运行环境。")
            if not model or not os.path.isfile(model):
                raise ValueError(f"{label} 模型权重不存在，请在“模型配置”中下载安装，或重新选择本地权重。\n当前路径: {model}")
            if not os.path.isfile(script):
                raise ValueError(f"找不到模型 worker 脚本: {script}")
            env = QProcessEnvironment.systemEnvironment()
            env.insert("PYTHONIOENCODING", "utf-8")
            env.insert("PYTHONUTF8", "1")
            _apply_bundle_cache_env(env, python)
            device = (settings.device or "cuda:0").strip() or "cuda:0"
            args = ["-u", script, "--provider", provider, "--model", model, "--device", device]
            return python, args, env
        elif provider in ("yolo_detect", "yolo_pose"):
            python = settings.yolo_python.strip()
            task = "detect" if provider == "yolo_detect" else "pose"
            model = (settings.yolo_detect_weights if task == "detect" else settings.yolo_pose_weights).strip()
            script = worker_script_path("yolo_worker.py")
            task_label = "YOLO 检测" if task == "detect" else "YOLO 姿态"
            if not python or not os.path.isfile(python):
                raise ValueError(f"{task_label} 运行环境尚未就绪，请先在“模型配置”中下载并安装 YOLO 模型，或下载共享运行环境。")
            if not model or not os.path.isfile(model):
                raise ValueError(f"{task_label}权重不存在，请在“模型配置”中下载安装，或重新选择本地权重。\n当前路径: {model}")
            if not os.path.isfile(script):
                raise ValueError(f"找不到模型 worker 脚本: {script}")
            env = QProcessEnvironment.systemEnvironment()
            env.insert("PYTHONIOENCODING", "utf-8")
            env.insert("PYTHONUTF8", "1")
            _apply_bundle_cache_env(env, python)
            args = [
                "-u", script, "--model", model, "--task", task,
                "--device", settings.device.strip() or "cuda:0",
                "--conf", f"{float(getattr(settings, 'yolo_conf', 0.25) or 0.25):.2f}",
            ]
            return python, args, env
        else:
            raise ValueError(f"未知模型提供方: {provider}")
        if not os.path.isfile(script):
            raise ValueError(f"找不到模型 worker 脚本: {script}")
        device = settings.device.strip() or "cuda:0"

        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("PYTHONUTF8", "1")
        _apply_bundle_cache_env(env, python)
        args = ["-u", script, "--model", model, "--device", device]
        return python, args, env

    # ---------- public API ----------
    def active_provider(self) -> Optional[str]:
        return self._provider if self._process is not None else None

    def is_loaded_or_loading(self, provider: str) -> bool:
        return self._process is not None and self._provider == provider and not self._ready

    def request(self, provider: str, payload: dict, on_ok: Callable, on_err: Callable) -> str:
        launch = self._launcher(provider)  # raises ValueError with user-facing text
        if self._process is not None and self._provider != provider:
            self._fail_all("已切换到其他模型，原请求已取消。")
            self._shutdown_process()
        if self._process is None:
            self._start_process(provider, launch)
        self._next_id += 1
        request_id = f"r{self._next_id}"
        message = {"id": request_id}
        message.update(payload)
        self._pending[request_id] = (on_ok, on_err)
        if self._ready and self._process is not None:
            self._write_message(message)
        else:
            self._queued.append(message)
        return request_id

    def stop(self, silent: bool = False) -> None:
        if silent:
            self._pending = {}
            self._queued = []
        else:
            self._fail_all("模型服务已停止。")
        self._shutdown_process()

    # ---------- process lifecycle ----------
    def _start_process(self, provider: str, launch) -> None:
        program, args, env = launch
        process = QProcess(self)
        process.setProgram(program)
        process.setArguments(list(args))
        if env is not None:
            process.setProcessEnvironment(env)
        process.setProcessChannelMode(QProcess.SeparateChannels)
        process.readyReadStandardOutput.connect(self._on_stdout_ready)
        process.readyReadStandardError.connect(self._on_stderr_ready)
        process.finished.connect(self._on_process_finished)
        process.errorOccurred.connect(self._on_process_error)
        self._process = process
        self._provider = provider
        self._ready = False
        self._buffer = b""
        self._stderr_tail = ""
        self._failure_reason = ""
        self._queued = []
        self.statusChanged.emit(f"正在启动 {self._provider_label(provider)} 模型服务（首次加载约 10~25 秒）...")
        process.start()

    @staticmethod
    def _provider_label(provider: str) -> str:
        if provider == "sapiens2":
            return "Sapiens2"
        if provider == "locateanything":
            return "LocateAnything3B"
        if provider == "yolo_detect":
            return "YOLO 检测"
        if provider == "yolo_pose":
            return "YOLO 姿态"
        if provider == "rtmo":
            return "RTMO"
        if provider == "rtmpose":
            return "RTMPose"
        if provider == "rtmw":
            return "RTMW"
        return provider

    def _shutdown_process(self) -> None:
        process = self._process
        self._process = None
        self._provider = None
        self._ready = False
        self._buffer = b""
        self._queued = []
        if process is None:
            return
        try:
            if process.state() != QProcess.NotRunning:
                try:
                    process.write(b'{"cmd":"shutdown"}\n')
                    process.closeWriteChannel()
                except Exception:
                    pass
                if not process.waitForFinished(800):
                    process.terminate()
                    if not process.waitForFinished(800):
                        process.kill()
                        process.waitForFinished(500)
        finally:
            process.deleteLater()

    def _cleanup_process(self, process: QProcess) -> None:
        if self._process is process:
            self._process = None
            self._provider = None
            self._ready = False
            self._buffer = b""
            self._queued = []
            self.statusChanged.emit("模型服务已停止")
        process.deleteLater()

    def _write_message(self, message: dict) -> None:
        if self._process is None:
            return
        data = (json.dumps(message, ensure_ascii=False) + "\n").encode("utf-8")
        self._process.write(data)

    # ---------- process events ----------
    def _on_stdout_ready(self) -> None:
        process = self._process
        if process is None:
            return
        self._buffer += bytes(process.readAllStandardOutput())
        while b"\n" in self._buffer:
            raw_line, self._buffer = self._buffer.split(b"\n", 1)
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            self._handle_line(line)

    def _handle_line(self, line: str) -> None:
        try:
            message = json.loads(line)
        except ValueError:
            self._stderr_tail = (self._stderr_tail + "\n[stdout] " + line)[-4000:]
            return
        if not isinstance(message, dict):
            return
        event = message.get("event")
        if event == "ready":
            self._ready = True
            info = message.get("info") or {}
            load_s = info.get("load_seconds")
            suffix = f"，加载 {load_s}s" if load_s is not None else ""
            self.statusChanged.emit(f"{self._provider_label(self._provider or '')} 模型服务已就绪{suffix}")
            queued, self._queued = self._queued, []
            for queued_message in queued:
                self._write_message(queued_message)
            return
        if event == "fatal":
            self._failure_reason = str(message.get("error") or "模型加载失败")
            return
        request_id = message.get("id")
        if request_id is None:
            return
        callbacks = self._pending.pop(str(request_id), None)
        if callbacks is None:
            return
        on_ok, on_err = callbacks
        if message.get("ok"):
            try:
                on_ok(message.get("result"))
            except Exception as exc:  # keep Qt event loop alive if a callback has a bug
                print(f"[ModelService] callback error: {exc}", file=sys.stderr)
        else:
            try:
                on_err(str(message.get("error") or "模型推理失败"))
            except Exception as exc:
                print(f"[ModelService] error callback error: {exc}", file=sys.stderr)

    def _on_stderr_ready(self) -> None:
        process = self._process
        if process is None:
            return
        text = bytes(process.readAllStandardError()).decode("utf-8", errors="replace")
        if text:
            self._stderr_tail = (self._stderr_tail + text)[-4000:]

    def _on_process_error(self, error) -> None:
        if error != QProcess.FailedToStart:
            return
        process = self._process
        reason = f"无法启动模型 worker 进程: {process.program() if process is not None else ''}"
        self._failure_reason = reason
        self._fail_all(reason)
        if process is not None:
            self._cleanup_process(process)

    def _on_process_finished(self, exit_code: int, exit_status) -> None:
        process = self._process
        if process is None:
            return
        # Drain any remaining stdout/stderr lines first.
        self._buffer += bytes(process.readAllStandardOutput())
        while b"\n" in self._buffer:
            raw_line, self._buffer = self._buffer.split(b"\n", 1)
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line:
                self._handle_line(line)
        tail = bytes(process.readAllStandardError()).decode("utf-8", errors="replace")
        if tail:
            self._stderr_tail = (self._stderr_tail + tail)[-4000:]

        if self._pending or self._queued:
            if self._failure_reason:
                reason = self._failure_reason
            else:
                last_lines = [ln for ln in self._stderr_tail.strip().splitlines() if ln.strip()][-4:]
                detail = "\n".join(last_lines)
                reason = f"模型服务异常退出 (code={exit_code})"
                if detail:
                    reason += f"\n{detail}"
            self._fail_all(reason)
        if self._failure_reason:
            self.statusChanged.emit(f"模型服务启动失败: {self._failure_reason}")
        self._cleanup_process(process)

    def _fail_all(self, reason: str) -> None:
        pending, self._pending = self._pending, {}
        self._queued = []
        for on_ok, on_err in pending.values():
            try:
                on_err(reason)
            except Exception as exc:
                print(f"[ModelService] error callback error: {exc}", file=sys.stderr)
