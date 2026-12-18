# -*- coding: utf-8 -*-
"""Dialog for downloading the base runtime and per-model bundles."""
from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from .runtime_manager import RuntimeCancelled, RuntimeManager

_DIALOG_QSS = """
QDialog { background: #0b1220; color: #e2e8f0; }
QLabel { color: #cbd5e1; }
QLabel#rtTitle { color: #f8fafc; font-size: 14px; font-weight: 600; }
QLabel#rtHint { color: #94a3b8; font-size: 11px; }
QFrame#rtCard { background: #111827; border: 1px solid #334155; border-radius: 8px; }
QPushButton {
    background: #1e293b; color: #e2e8f0; border: 1px solid #334155;
    border-radius: 6px; padding: 5px 10px;
}
QPushButton:hover { background: #273449; }
QPushButton:disabled { color: #64748b; border-color: #1e293b; background: #0f172a; }
QProgressBar {
    background: #111827; color: #e2e8f0; border: 1px solid #334155;
    border-radius: 5px; text-align: center; height: 18px;
}
QProgressBar::chunk { background: #0e7490; border-radius: 4px; }
"""

BUNDLE_ORDER = ("sapiens2-pose-1b", "locateanything3b", "yolo11s-detect", "yolo11s-pose")
BUNDLE_TITLES = {
    "sapiens2-pose-1b": "Sapiens2 Pose 1B",
    "locateanything3b": "LocateAnything3B（完整 BF16）",
    "yolo11s-detect": "YOLO11s 检测（Ultralytics 官方）",
    "yolo11s-pose": "YOLO11s 姿态（Ultralytics 官方）",
}
BUNDLE_DESCRIPTIONS = {
    "sapiens2-pose-1b": "官方模型仓库 facebook/sapiens2-pose-1b，权重约 6.08 GB；用于骨架关键点重标。",
    "locateanything3b": "官方/社区仓库 nv-community/LocateAnything-3B，约 7.66 GB（下载约 7.1 GiB）；用于按类别定位物体框。",
    "yolo11s-detect": "官方仓库 Ultralytics/YOLO11 的 yolo11s.pt（约 19 MB）；用于快速物体框预标注。",
    "yolo11s-pose": "官方仓库 Ultralytics/YOLO11 的 yolo11s-pose.pt（约 20 MB）；用于快速骨架姿态预标注。",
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


class RuntimeManagerDialog(QDialog):
    def __init__(
        self,
        manager: RuntimeManager,
        settings,
        on_settings_changed: Optional[Callable] = None,
        parent=None,
    ):
        super().__init__(parent)
        self.manager = manager
        self.settings = settings
        self._on_settings_changed = on_settings_changed
        self._worker: Optional[_RuntimeTaskWorker] = None
        self.setWindowTitle("基础运行时与模型下载")
        self.setMinimumWidth(760)
        self.setStyleSheet(_DIALOG_QSS)

        root = QVBoxLayout(self)
        root.setSpacing(10)
        title = QLabel("基础运行时与模型下载（ModelScope）", objectName="rtTitle")
        root.addWidget(title)
        intro = QLabel(
            "基础运行时只下载/安装一次（共享只读）；每个模型 bundle（Sapiens2-1B / LocateAnything3B / YOLO11s 检测/姿态）"
            "有独立目录、venv 和缓存，下载校验、自检通过后才登记可用，卸载只删除自己的目录，不影响其他模型。\n"
            "模型权重来自官方 ModelScope 仓库，本软件只自建基础运行时仓库。需要可写目录与网络，下载后可离线使用。"
        )
        intro.setObjectName("rtHint")
        intro.setWordWrap(True)
        root.addWidget(intro)

        # Base runtime card
        base_card, base_layout = self._make_card()
        self.lbl_base = QLabel("基础运行时")
        self.lbl_base_detail = QLabel("")
        self.lbl_base_detail.setObjectName("rtHint")
        self.lbl_base_detail.setWordWrap(True)
        self.btn_install_base = QPushButton("下载安装基础运行时")
        self.btn_install_base.clicked.connect(lambda: self._start_task("install_base"))
        self.btn_uninstall_base = QPushButton("卸载基础运行时")
        self.btn_uninstall_base.clicked.connect(lambda: self._start_task("uninstall_base"))
        base_layout.addWidget(self.lbl_base)
        base_layout.addWidget(self.lbl_base_detail, 1)
        base_layout.addWidget(self.btn_install_base)
        base_layout.addWidget(self.btn_uninstall_base)
        root.addWidget(base_card)

        # Bundle cards
        self._bundle_widgets: dict[str, dict] = {}
        for bundle_id in BUNDLE_ORDER:
            card, layout = self._make_card()
            lbl_title = QLabel(BUNDLE_TITLES[bundle_id])
            lbl_desc = QLabel(BUNDLE_DESCRIPTIONS[bundle_id])
            lbl_desc.setObjectName("rtHint")
            lbl_desc.setWordWrap(True)
            lbl_status = QLabel("")
            btn_install = QPushButton("下载并安装")
            btn_install.clicked.connect(lambda checked=False, bid=bundle_id: self._start_task("install_bundle", bid))
            btn_uninstall = QPushButton("卸载")
            btn_uninstall.clicked.connect(lambda checked=False, bid=bundle_id: self._start_task("uninstall_bundle", bid))
            text_col = QVBoxLayout()
            text_col.setSpacing(2)
            text_col.addWidget(lbl_title)
            text_col.addWidget(lbl_desc)
            text_col.addWidget(lbl_status)
            layout.addLayout(text_col, 1)
            layout.addWidget(btn_install)
            layout.addWidget(btn_uninstall)
            root.addWidget(card)
            self._bundle_widgets[bundle_id] = {
                "status": lbl_status,
                "install": btn_install,
                "uninstall": btn_uninstall,
            }

        yolo_note = QLabel(
            "YOLO：可在此直接安装 Ultralytics 官方 YOLO11s 检测/姿态 bundle（各自独立 venv 与缓存）；"
            "训练得到的 best.pt 仍可在“模型设置”中用“最近训练”或浏览覆盖权重路径（不影响已安装 bundle）。"
        )
        yolo_note.setObjectName("rtHint")
        yolo_note.setWordWrap(True)
        root.addWidget(yolo_note)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.progress.setTextVisible(True)
        root.addWidget(self.progress)
        self.lbl_progress = QLabel("就绪")
        self.lbl_progress.setObjectName("rtHint")
        self.lbl_progress.setWordWrap(True)
        root.addWidget(self.lbl_progress)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.btn_cancel_task = QPushButton("取消下载")
        self.btn_cancel_task.setEnabled(False)
        self.btn_cancel_task.clicked.connect(self._cancel_current)
        self.btn_close = QPushButton("关闭")
        self.btn_close.clicked.connect(self.accept)
        btn_row.addWidget(self.btn_cancel_task)
        btn_row.addWidget(self.btn_close)
        root.addLayout(btn_row)

        self._refresh_status()

    def _make_card(self):
        card = QFrame(objectName="rtCard")
        layout = QHBoxLayout(card)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(10)
        return card, layout

    def _refresh_status(self) -> None:
        status = self.manager.status()
        base = status["base"]
        if base["installed"]:
            self.lbl_base.setText("基础运行时：已安装")
            self.lbl_base_detail.setText(f"{base['runtime_id']}\n{base['python']}")
            self.btn_install_base.setText("重新安装/修复基础运行时")
        else:
            self.lbl_base.setText("基础运行时：未安装")
            self.lbl_base_detail.setText("下载约 3.59 GiB，安装后共享给所有模型使用。")
            self.btn_install_base.setText("下载安装基础运行时")
        self.btn_uninstall_base.setEnabled(bool(base["installed"]))
        for bundle_id in BUNDLE_ORDER:
            widgets = self._bundle_widgets[bundle_id]
            info = status["bundles"][bundle_id]
            if info["installed"]:
                manifest = info.get("manifest") or {}
                widgets["status"].setText(f"状态：已安装 · 来源 {manifest.get('repo_id', '')} · 版本 {str(manifest.get('revision', ''))[:10]}")
                widgets["install"].setText("重新下载/校验")
            else:
                widgets["status"].setText("状态：未安装")
                widgets["install"].setText("下载并安装")
            widgets["uninstall"].setEnabled(bool(info["installed"]))

    def _set_busy(self, busy: bool) -> None:
        self.btn_install_base.setEnabled(not busy)
        self.btn_uninstall_base.setEnabled(not busy and self.manager.base_installed())
        for bundle_id in BUNDLE_ORDER:
            widgets = self._bundle_widgets[bundle_id]
            widgets["install"].setEnabled(not busy)
            widgets["uninstall"].setEnabled(not busy and self.manager.bundle_installed(bundle_id))
        self.btn_cancel_task.setEnabled(busy)
        self.btn_close.setEnabled(not busy)

    def _start_task(self, action: str, bundle_id: Optional[str] = None) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        # UI-level guards / confirmations before spawning the worker.
        if action == "uninstall_bundle" and bundle_id and self.manager.bundle_installed(bundle_id):
            if QMessageBox.question(
                self,
                "卸载模型 bundle",
                f"将删除 {BUNDLE_TITLES.get(bundle_id, bundle_id)} 的权重、venv 和缓存目录，其他模型与基础运行时不受影响。是否继续？",
            ) != QMessageBox.Yes:
                return
        if action == "uninstall_base":
            dependents = [bid for bid in BUNDLE_ORDER if self.manager.bundle_installed(bid)]
            if dependents:
                QMessageBox.information(
                    self,
                    "无法卸载基础运行时",
                    "以下模型 bundle 仍依赖基础运行时，请先卸载它们：\n" + "\n".join(BUNDLE_TITLES.get(b, b) for b in dependents),
                )
                return
            if QMessageBox.question(self, "卸载基础运行时", "将删除共享基础运行时目录（不影响已保存的项目和模型权重文件）。是否继续？") != QMessageBox.Yes:
                return
        self.progress.setValue(0)
        self.lbl_progress.setText("准备中...")
        self._set_busy(True)
        worker = _RuntimeTaskWorker(self.manager, action, bundle_id, parent=self)
        worker.progress.connect(self._on_progress)
        worker.succeeded.connect(self._on_succeeded)
        worker.failed.connect(self._on_failed)
        self._worker = worker
        worker.start()

    def _cancel_current(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self.btn_cancel_task.setEnabled(False)
            self.lbl_progress.setText("正在取消（等待当前分块结束并清理临时目录）...")

    def _on_progress(self, done: int, total: int, message: str) -> None:
        if total > 0:
            self.progress.setValue(max(0, min(1000, int(round(done * 1000.0 / total)))))
        self.lbl_progress.setText(message)

    def _apply_settings_update(self) -> None:
        changed = self.manager.apply_installed_to_settings(self.settings)
        if changed and self._on_settings_changed is not None:
            self._on_settings_changed(self.settings)

    def _finish_worker(self) -> None:
        worker = self._worker
        self._worker = None
        if worker is not None:
            worker.deleteLater()
        self._set_busy(False)
        self._refresh_status()

    def _on_succeeded(self, action: str, result) -> None:
        self._finish_worker()
        self._apply_settings_update()
        if action == "install_base":
            self.lbl_progress.setText("基础运行时安装完成")
            QMessageBox.information(self, "基础运行时", f"基础运行时安装完成:\n{self.manager.runtime_root}")
        elif action == "install_bundle":
            self.lbl_progress.setText(f"{result.get('title', '')} 安装并自检完成")
            QMessageBox.information(
                self,
                "模型安装完成",
                f"{result.get('title', '')} 已安装并通过自检，已自动填入模型设置。\n"
                f"目录: {result.get('dir', '')}\n许可: {result.get('license', '')}",
            )
        elif action == "uninstall_bundle":
            self.lbl_progress.setText("模型 bundle 已卸载")
        elif action == "uninstall_base":
            self.lbl_progress.setText("基础运行时已卸载")

    def _on_failed(self, action: str, message: str) -> None:
        self._finish_worker()
        self.lbl_progress.setText(f"操作失败/取消: {message}")
        QMessageBox.warning(self, "运行时/模型操作失败", message)

    def closeEvent(self, event) -> None:
        if self._worker is not None and self._worker.isRunning():
            QMessageBox.information(self, "正在执行", "请先等待下载/安装任务完成，或点击“取消下载”。")
            event.ignore()
            return
        super().closeEvent(event)
