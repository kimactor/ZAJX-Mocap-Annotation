# -*- coding: utf-8 -*-
"""Background model runtime/bundle task controller.

Lives on the main window so downloads/installs continue when the model
configuration dialog is closed, and can be observed by a newly opened dialog.
"""
from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import QObject, QThread, Signal

from .runtime_manager import RuntimeCancelled, RuntimeManager

ACTION_TITLES = {
    "install_base": "共享运行环境",
    "uninstall_base": "共享运行环境",
    "install_addon": "RTM 姿态运行组件",
}


class _RuntimeTaskWorker(QThread):
    progress = Signal(int, int, str)
    succeeded = Signal(str, object)
    failed = Signal(str, str)

    def __init__(self, manager: RuntimeManager, action: str, bundle_id: Optional[str] = None, parent=None):
        super().__init__(parent)
        self.manager = manager
        self.action = action
        self.bundle_id = bundle_id
        self._cancel_requested = False

    def cancel(self) -> None:
        self._cancel_requested = True

    def _cancelled(self) -> bool:
        return self._cancel_requested

    def run(self) -> None:
        try:
            if self.action == "install_base":
                result = self.manager.ensure_base_runtime(self._emit_progress, self._cancelled)
            elif self.action == "install_bundle":
                result = self.manager.install_bundle(self.bundle_id, self._emit_progress, self._cancelled)
            elif self.action == "install_addon":
                result = self.manager.ensure_addon("rtm", self._emit_progress, self._cancelled)
            elif self.action == "uninstall_base":
                self.manager.uninstall_base_runtime()
                result = True
            elif self.action == "uninstall_bundle":
                result = self.manager.uninstall_bundle(self.bundle_id)
            else:
                raise RuntimeError(f"未知操作: {self.action}")
        except RuntimeCancelled as exc:
            self.failed.emit(self.action, str(exc) or "已取消")
        except Exception as exc:
            self.failed.emit(self.action, str(exc))
        else:
            self.succeeded.emit(self.action, result)

    def _emit_progress(self, done: int, total: int, message: str) -> None:
        self.progress.emit(int(done), int(total), str(message))


class RuntimeTaskController(QObject):
    progress = Signal(int, int, str)
    started = Signal(str, str, str)
    succeeded = Signal(str, object)
    failed = Signal(str, str)
    busyChanged = Signal(bool)

    def __init__(
        self,
        manager: RuntimeManager,
        settings_provider: Optional[Callable] = None,
        on_settings_changed: Optional[Callable] = None,
        parent=None,
    ):
        super().__init__(parent)
        self.manager = manager
        self._settings_provider = settings_provider
        self._on_settings_changed = on_settings_changed
        self._worker: Optional[_RuntimeTaskWorker] = None
        self._action = ""
        self._bundle_id = ""
        self._title = ""
        self._last_progress: tuple[int, int, str] = (0, 1000, "")

    # ---------- state ----------
    def is_busy(self) -> bool:
        worker = self._worker
        return worker is not None and (worker.isRunning() or self._action != "")

    def current_action(self) -> str:
        return self._action

    def current_bundle_id(self) -> str:
        return self._bundle_id

    def current_title(self) -> str:
        return self._title

    def last_progress(self) -> tuple[int, int, str]:
        return self._last_progress

    def progress_percent(self) -> int:
        done, total, _message = self._last_progress
        if total <= 0:
            return 0
        return max(0, min(100, int(round(done * 100.0 / total))))

    # ---------- lifecycle ----------
    def start(self, action: str, bundle_id: Optional[str] = None, title: str = "") -> bool:
        if self.is_busy():
            return False
        if not title:
            title = ACTION_TITLES.get(action, action)
        self._action = action
        self._bundle_id = bundle_id or ""
        self._title = title
        self._last_progress = (0, 1000, f"准备{title}...")
        worker = _RuntimeTaskWorker(self.manager, action, bundle_id, parent=self)
        worker.progress.connect(self._on_worker_progress)
        worker.succeeded.connect(self._on_worker_succeeded)
        worker.failed.connect(self._on_worker_failed)
        self._worker = worker
        self.busyChanged.emit(True)
        self.started.emit(action, bundle_id or "", title)
        worker.start()
        return True

    def cancel(self) -> None:
        worker = self._worker
        if worker is not None and worker.isRunning():
            worker.cancel()

    def _on_worker_progress(self, done: int, total: int, message: str) -> None:
        self._last_progress = (int(done), int(total), str(message))
        self.progress.emit(int(done), int(total), str(message))

    def _on_worker_succeeded(self, action: str, result) -> None:
        self._finish("succeeded", action, result)

    def _on_worker_failed(self, action: str, message: str) -> None:
        self._finish("failed", action, message)

    def _apply_settings_after_task(self) -> None:
        provider = self._settings_provider
        if provider is None:
            return
        try:
            settings = provider() if callable(provider) else provider
            if settings is None:
                return
            changed = self.manager.apply_installed_to_settings(settings)
            if changed and self._on_settings_changed is not None:
                self._on_settings_changed(settings)
        except Exception:
            pass

    def _finish(self, kind: str, action: str, payload) -> None:
        worker = self._worker
        if worker is None and not self._action:
            return
        if worker is not None:
            if worker.isRunning():
                worker.wait(2000)
            worker.deleteLater()
        self._worker = None
        self._action = ""
        self._bundle_id = ""
        self._title = ""
        self._last_progress = (0, 1000, "")
        self._apply_settings_after_task()
        self.busyChanged.emit(False)
        if kind == "succeeded":
            self.succeeded.emit(action, payload)
        else:
            self.failed.emit(action, str(payload))

    def wait_for_stop(self, timeout_ms: int = 6000) -> bool:
        """Cancel any running task and wait for its cleanup before app exit."""
        worker = self._worker
        if worker is None:
            return True
        worker.cancel()
        if worker.isRunning() and not worker.wait(max(200, int(timeout_ms))):
            worker.terminate()
            worker.wait(1000)
        if self._worker is worker:
            self._worker = None
            self._action = ""
            self._bundle_id = ""
            self._title = ""
            self._last_progress = (0, 1000, "")
            try:
                worker.deleteLater()
            except RuntimeError:
                pass
            self.busyChanged.emit(False)
        return not worker.isRunning()
