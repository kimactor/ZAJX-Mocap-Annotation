# -*- coding: utf-8 -*-
"""Unified model configuration dialog: downloads/installs/uninstalls models,
lets users choose local weights, and hides Python environments from users."""
from __future__ import annotations

import os
from datetime import datetime
from typing import Callable, Optional

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from labelpaw.config.paths import get_app_root_dir

from .branding import app_icon, logo_pixmap
from .runtime_manager import RuntimeCancelled, RuntimeManager

_DIALOG_QSS = """
QDialog { background: #0b1220; color: #e2e8f0; }
QLabel { color: #cbd5e1; }
QLabel#rtTitle { color: #f8fafc; font-size: 15px; font-weight: 600; }
QLabel#rtCardTitle { color: #f8fafc; font-size: 13px; font-weight: 600; }
QLabel#rtHint { color: #94a3b8; font-size: 11px; }
QFrame#rtCard { background: #111827; border: 1px solid #334155; border-radius: 8px; }
QLineEdit {
    background: #0f172a; color: #e2e8f0; border: 1px solid #334155;
    border-radius: 5px; padding: 4px 7px;
}
QLineEdit:read-only { color: #cbd5e1; }
QDoubleSpinBox {
    background: #0f172a; color: #e2e8f0; border: 1px solid #334155;
    border-radius: 5px; padding: 3px 6px;
}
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
WEIGHT_ATTRS = {
    "sapiens2-pose-1b": "sapiens2_checkpoint",
    "locateanything3b": "locateanything_model_dir",
    "yolo11s-detect": "yolo_detect_weights",
    "yolo11s-pose": "yolo_pose_weights",
}


def _recent_trained_weights(limit: int = 30) -> list[str]:
    runs_dir = os.path.join(get_app_root_dir(), "runs")
    if not os.path.isdir(runs_dir):
        return []
    found: list[tuple[float, str]] = []
    for root, dirs, files in os.walk(runs_dir):
        dirs[:] = [name for name in dirs if name not in ("datasets", "mcrec_projects", "mcrec_dtw", "mcrec_sequences")]
        for filename in files:
            if filename in ("best.pt", "last.pt"):
                path = os.path.join(root, filename)
                try:
                    found.append((os.path.getmtime(path), path))
                except OSError:
                    pass
    found.sort(key=lambda item: item[0], reverse=True)
    return [path for _, path in found[: max(1, int(limit))]]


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


class ModelConfigDialog(QDialog):
    """Merged “模型配置”: model install/uninstall + local weight selection."""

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
        self._settings_dirty = False
        self.setWindowTitle("模型配置")
        self.setMinimumWidth(880)
        self.setStyleSheet(_DIALOG_QSS)
        icon = app_icon()
        if not icon.isNull():
            self.setWindowIcon(icon)

        root = QVBoxLayout(self)
        root.setSpacing(9)

        # Header with logo
        header = QHBoxLayout()
        header.setSpacing(10)
        logo = QLabel()
        pixmap = logo_pixmap(40)
        if not pixmap.isNull():
            logo.setPixmap(pixmap)
            logo.setFixedSize(40, 40)
            header.addWidget(logo)
        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        title = QLabel("模型配置", objectName="rtTitle")
        intro = QLabel(
            "下载并安装模型即可使用，也可以为每个模型选择本地权重；运行环境由软件自动管理，无需手动配置。\n"
            "模型权重来自官方 ModelScope 仓库，安装文件保存在软件目录 data/ 下，下载后可离线使用。",
            objectName="rtHint",
        )
        intro.setWordWrap(True)
        title_col.addWidget(title)
        title_col.addWidget(intro)
        header.addLayout(title_col, 1)
        root.addLayout(header)

        # Shared base runtime card (no paths / environments shown)
        base_card, base_layout = self._make_card()
        base_text = QVBoxLayout()
        base_text.setSpacing(2)
        lbl_base = QLabel("共享运行环境", objectName="rtCardTitle")
        self.lbl_base_status = QLabel("状态：未安装", objectName="rtHint")
        self.lbl_base_detail = QLabel("", objectName="rtHint")
        self.lbl_base_detail.setWordWrap(True)
        base_text.addWidget(lbl_base)
        base_text.addWidget(self.lbl_base_status)
        base_text.addWidget(self.lbl_base_detail)
        base_layout.addLayout(base_text, 1)
        self.btn_install_base = QPushButton("下载并安装运行环境")
        self.btn_install_base.clicked.connect(lambda: self._start_task("install_base"))
        self.btn_uninstall_base = QPushButton("卸载运行环境")
        self.btn_uninstall_base.clicked.connect(lambda: self._start_task("uninstall_base"))
        base_layout.addWidget(self.btn_install_base)
        base_layout.addWidget(self.btn_uninstall_base)
        root.addWidget(base_card)

        # Per-model cards: download/install, uninstall, local weight selection
        self._bundle_widgets: dict[str, dict] = {}
        for bundle_id in BUNDLE_ORDER:
            card, card_layout = self._make_card(vertical=True)
            top_row = QHBoxLayout()
            top_row.setSpacing(10)
            text_col = QVBoxLayout()
            text_col.setSpacing(2)
            lbl_title = QLabel(BUNDLE_TITLES[bundle_id], objectName="rtCardTitle")
            lbl_desc = QLabel(BUNDLE_DESCRIPTIONS[bundle_id], objectName="rtHint")
            lbl_desc.setWordWrap(True)
            lbl_status = QLabel("状态：未安装", objectName="rtHint")
            lbl_status.setWordWrap(True)
            text_col.addWidget(lbl_title)
            text_col.addWidget(lbl_desc)
            text_col.addWidget(lbl_status)
            top_row.addLayout(text_col, 1)

            btn_install = QPushButton("下载并安装")
            btn_install.clicked.connect(lambda checked=False, bid=bundle_id: self._start_task("install_bundle", bid))
            btn_uninstall = QPushButton("卸载")
            btn_uninstall.clicked.connect(lambda checked=False, bid=bundle_id: self._start_task("uninstall_bundle", bid))
            top_row.addWidget(btn_install)
            top_row.addWidget(btn_uninstall)
            card_layout.addLayout(top_row)

            local_row = QHBoxLayout()
            local_row.setSpacing(6)
            lbl_local = QLabel("本地权重:", objectName="rtHint")
            local_row.addWidget(lbl_local)
            edit_local = QLineEdit()
            edit_local.setReadOnly(True)
            edit_local.setPlaceholderText("未选择（使用在线模型）")
            edit_local.setToolTip("当前使用的本地权重路径；右侧可选择本地权重或清除")
            local_row.addWidget(edit_local, 1)
            btn_pick = QPushButton("选择本地权重…")
            btn_pick.clicked.connect(lambda checked=False, bid=bundle_id: self._pick_local_weight(bid))
            local_row.addWidget(btn_pick)
            btn_recent = None
            if bundle_id.startswith("yolo"):
                btn_recent = QPushButton("最近训练")
                btn_recent.setToolTip("从应用 runs 目录中选择最近训练生成的 best.pt / last.pt")
                btn_recent.clicked.connect(
                    lambda checked=False, bid=bundle_id: self._pick_recent_yolo("detect" if bid.endswith("detect") else "pose")
                )
                local_row.addWidget(btn_recent)
            btn_clear = QPushButton("清除本地")
            btn_clear.setToolTip("清除本地权重，改用已安装的在线模型权重")
            btn_clear.clicked.connect(lambda checked=False, bid=bundle_id: self._clear_local_weight(bid))
            local_row.addWidget(btn_clear)
            card_layout.addLayout(local_row)

            root.addWidget(card)
            self._bundle_widgets[bundle_id] = {
                "status": lbl_status,
                "install": btn_install,
                "uninstall": btn_uninstall,
                "local_edit": edit_local,
                "local_pick": btn_pick,
                "local_recent": btn_recent,
                "local_clear": btn_clear,
            }

        # Non-environment options (device, YOLO confidence threshold)
        options_row = QHBoxLayout()
        options_row.setSpacing(8)
        options_row.addWidget(QLabel("推理设备:"))
        self.edit_device = QLineEdit()
        self.edit_device.setPlaceholderText("cuda:0")
        self.edit_device.setFixedWidth(90)
        self.edit_device.setToolTip("模型推理设备，默认 cuda:0；无 GPU 可填 cpu")
        options_row.addWidget(self.edit_device)
        options_row.addSpacing(18)
        options_row.addWidget(QLabel("YOLO 置信度阈值:"))
        self.edit_yolo_conf = QDoubleSpinBox()
        self.edit_yolo_conf.setRange(0.01, 0.99)
        self.edit_yolo_conf.setSingleStep(0.05)
        self.edit_yolo_conf.setDecimals(2)
        self.edit_yolo_conf.setFixedWidth(80)
        self.edit_yolo_conf.setToolTip("YOLO 检测/姿态预标注的置信度阈值")
        options_row.addWidget(self.edit_yolo_conf)
        options_row.addStretch(1)
        root.addLayout(options_row)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setValue(0)
        self.progress.setTextVisible(True)
        root.addWidget(self.progress)
        self.lbl_progress = QLabel("就绪", objectName="rtHint")
        self.lbl_progress.setWordWrap(True)
        root.addWidget(self.lbl_progress)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.btn_cancel_task = QPushButton("取消任务")
        self.btn_cancel_task.setEnabled(False)
        self.btn_cancel_task.clicked.connect(self._cancel_current)
        self.btn_close = QPushButton("关闭")
        self.btn_close.clicked.connect(self.accept)
        btn_row.addWidget(self.btn_cancel_task)
        btn_row.addWidget(self.btn_close)
        root.addLayout(btn_row)

        self.edit_device.setText(str(getattr(settings, "device", "") or "cuda:0"))
        try:
            self.edit_yolo_conf.setValue(float(getattr(settings, "yolo_conf", 0.25) or 0.25))
        except (TypeError, ValueError):
            self.edit_yolo_conf.setValue(0.25)
        self.edit_device.editingFinished.connect(self._on_advanced_changed)
        self.edit_yolo_conf.editingFinished.connect(self._on_advanced_changed)
        self._refresh_status()

    # ---------- card helpers ----------
    def _make_card(self, vertical: bool = False):
        card = QFrame(objectName="rtCard")
        if vertical:
            layout = QVBoxLayout(card)
        else:
            layout = QHBoxLayout(card)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(8)
        return card, layout

    # ---------- settings / persistence ----------
    def _sync_advanced_fields(self) -> bool:
        device = self.edit_device.text().strip() or "cuda:0"
        self.edit_yolo_conf.interpretText()
        conf = float(self.edit_yolo_conf.value())
        changed = False
        if str(getattr(self.settings, "device", "") or "") != device:
            self.settings.device = device
            changed = True
        if abs(float(getattr(self.settings, "yolo_conf", 0.25) or 0.25) - conf) > 1e-9:
            self.settings.yolo_conf = conf
            changed = True
        if changed:
            self._settings_dirty = True
        return changed

    def _on_advanced_changed(self) -> None:
        if self._sync_advanced_fields():
            self._persist_settings()

    def _persist_settings(self, force: bool = False) -> None:
        changed = self.manager.apply_installed_to_settings(self.settings)
        if changed or self._settings_dirty or force:
            self._settings_dirty = False
            if self._on_settings_changed is not None:
                self._on_settings_changed(self.settings)
        self._refresh_status()

    def _finalize_settings(self) -> None:
        self._sync_advanced_fields()
        self._persist_settings()

    # ---------- status ----------
    def _refresh_status(self) -> None:
        status = self.manager.status()
        base = status["base"]
        if base["installed"]:
            self.lbl_base_status.setText("状态：已安装")
            self.lbl_base_detail.setText("已就绪，所有模型自动使用（无需手动配置）。")
            self.btn_install_base.setText("重新安装/修复运行环境")
        else:
            self.lbl_base_status.setText("状态：未安装")
            self.lbl_base_detail.setText("首次下载模型时会自动安装（约 3.59 GiB），安装一次供所有模型共享。")
            self.btn_install_base.setText("下载并安装运行环境")
        self.btn_uninstall_base.setEnabled(self._worker is None and bool(base["installed"]))

        for bundle_id in BUNDLE_ORDER:
            widgets = self._bundle_widgets[bundle_id]
            info = status["bundles"].get(bundle_id) or {}
            installed = bool(info.get("installed"))
            manifest = info.get("manifest") or {}
            local = self.manager.custom_weight(bundle_id, self.settings)
            if installed:
                repo = str(manifest.get("repo_id") or "")
                revision = str(manifest.get("revision") or "")[:10]
                text = f"状态：已安装（{repo}@{revision}）" if repo else "状态：已安装"
                if local:
                    text += " · 当前使用本地权重"
                widgets["install"].setText("重新下载/校验")
            else:
                text = "状态：未安装"
                if local:
                    text += " · 当前使用本地权重"
                    if not base["installed"]:
                        text += " · 首次推理前请先下载安装共享运行环境（或直接下载在线模型）"
                widgets["install"].setText("下载并安装")
            widgets["status"].setText(text)
            widgets["local_edit"].setText(local)
            if local:
                widgets["local_edit"].setToolTip(local)
            else:
                widgets["local_edit"].setToolTip("未选择本地权重，使用已安装的在线模型或等待下载安装")
            widgets["local_clear"].setEnabled(self._worker is None and bool(local))
            widgets["uninstall"].setEnabled(self._worker is None and installed)

    def _set_busy(self, busy: bool) -> None:
        self.btn_install_base.setEnabled(not busy)
        self.btn_uninstall_base.setEnabled(not busy and self.manager.base_installed())
        for bundle_id in BUNDLE_ORDER:
            widgets = self._bundle_widgets[bundle_id]
            widgets["install"].setEnabled(not busy)
            widgets["uninstall"].setEnabled(not busy and self.manager.bundle_installed(bundle_id))
            widgets["local_pick"].setEnabled(not busy)
            if widgets["local_recent"] is not None:
                widgets["local_recent"].setEnabled(not busy)
            widgets["local_clear"].setEnabled(
                not busy and bool(self.manager.custom_weight(bundle_id, self.settings))
            )
        self.edit_device.setEnabled(not busy)
        self.edit_yolo_conf.setEnabled(not busy)
        self.btn_cancel_task.setEnabled(busy)
        self.btn_close.setEnabled(not busy)

    # ---------- local weights ----------
    def _set_local_weight(self, bundle_id: str, path: str) -> None:
        path = (path or "").strip()
        if not path:
            return
        setattr(self.settings, WEIGHT_ATTRS[bundle_id], path)
        self._sync_advanced_fields()
        self._settings_dirty = True
        self._persist_settings()

    def _clear_local_weight(self, bundle_id: str) -> None:
        attr = WEIGHT_ATTRS[bundle_id]
        if self.manager.bundle_installed(bundle_id):
            value = self.manager.bundle_primary_weight(bundle_id)
        else:
            value = ""
        setattr(self.settings, attr, value)
        self._sync_advanced_fields()
        self._settings_dirty = True
        self._persist_settings()

    def _pick_local_weight(self, bundle_id: str) -> None:
        if bundle_id == "sapiens2-pose-1b":
            local = self.manager.custom_weight(bundle_id, self.settings)
            start = os.path.dirname(local) if local else ""
            if not start:
                current = str(getattr(self.settings, "sapiens2_checkpoint", "") or "")
                start = os.path.dirname(current) if os.path.isfile(current) else ""
            path, _ = QFileDialog.getOpenFileName(
                self, "选择 Sapiens2 本地权重", start,
                "Sapiens2 权重 (*.safetensors *.pth *.pt *.bin);;所有文件 (*.*)",
            )
            if path:
                self._set_local_weight(bundle_id, path)
                self._maybe_offer_base_runtime()
        elif bundle_id == "locateanything3b":
            local = self.manager.custom_weight(bundle_id, self.settings)
            start = local
            if not start:
                current = str(getattr(self.settings, "locateanything_model_dir", "") or "")
                start = current if os.path.isdir(current) else ""
            folder = QFileDialog.getExistingDirectory(self, "选择 LocateAnything3B 本地模型目录", start)
            if folder:
                self._set_local_weight(bundle_id, folder)
                self._maybe_offer_base_runtime()
        elif bundle_id in ("yolo11s-detect", "yolo11s-pose"):
            task = "detect" if bundle_id.endswith("detect") else "pose"
            local = self.manager.custom_weight(bundle_id, self.settings)
            start = os.path.dirname(local) if local else ""
            if not start:
                attr = WEIGHT_ATTRS[bundle_id]
                current = str(getattr(self.settings, attr, "") or "")
                start = os.path.dirname(current) if os.path.isfile(current) else ""
            path, _ = QFileDialog.getOpenFileName(
                self,
                "选择 YOLO 检测本地权重" if task == "detect" else "选择 YOLO 姿态本地权重",
                start,
                "PyTorch 权重 (*.pt);;所有文件 (*.*)",
            )
            if path:
                self._set_local_weight(bundle_id, path)
                self._maybe_offer_base_runtime()

    def _pick_recent_yolo(self, task: str) -> None:
        candidates = _recent_trained_weights()
        if not candidates:
            QMessageBox.information(
                self,
                "最近训练权重",
                f"在 {os.path.join(get_app_root_dir(), 'runs')} 下没有找到 best.pt / last.pt 训练输出。",
            )
            return
        labels = []
        for path in candidates:
            try:
                stamp = datetime.fromtimestamp(os.path.getmtime(path)).strftime("%m-%d %H:%M")
            except OSError:
                stamp = "?"
            labels.append(f"[{stamp}] {os.path.relpath(path, get_app_root_dir())}")
        value, ok = QInputDialog.getItem(
            self,
            "选择最近训练权重",
            "最近训练的 YOLO 权重（检测和姿态需与任务匹配，不匹配时预标注会报错）:",
            labels,
            0,
            False,
        )
        if not ok:
            return
        chosen = candidates[labels.index(value)]
        self._set_local_weight("yolo11s-detect" if task == "detect" else "yolo11s-pose", chosen)
        self._maybe_offer_base_runtime()

    def _maybe_offer_base_runtime(self) -> None:
        if self.manager.base_installed():
            return
        if self._worker is not None and self._worker.isRunning():
            return
        if QMessageBox.question(
            self,
            "需要共享运行环境",
            "已选择本地权重。运行模型还需要下载并安装共享运行环境（约 3.59 GiB，所有模型通用）。\n是否现在下载安装？",
        ) == QMessageBox.Yes:
            self._start_task("install_base")

    # ---------- async tasks ----------
    def _start_task(self, action: str, bundle_id: Optional[str] = None) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self._sync_advanced_fields()
        # UI-level guards / confirmations before spawning the worker.
        if action == "uninstall_bundle" and bundle_id and self.manager.bundle_installed(bundle_id):
            if QMessageBox.question(
                self,
                "卸载模型",
                f"将删除 {BUNDLE_TITLES.get(bundle_id, bundle_id)} 的模型文件与独立运行环境，"
                "其他模型和共享运行环境不受影响（已选择的本地权重路径会保留）。是否继续？",
            ) != QMessageBox.Yes:
                return
        if action == "uninstall_base":
            dependents = [bid for bid in BUNDLE_ORDER if self.manager.bundle_installed(bid)]
            if dependents:
                QMessageBox.information(
                    self,
                    "无法卸载运行环境",
                    "以下模型仍依赖共享运行环境，请先卸载它们：\n"
                    + "\n".join(BUNDLE_TITLES.get(b, b) for b in dependents),
                )
                return
            if QMessageBox.question(
                self,
                "卸载运行环境",
                "将删除共享运行环境（不影响已保存的项目和本地权重文件）。是否继续？",
            ) != QMessageBox.Yes:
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
            self.lbl_progress.setText("正在取消（等待当前分块结束并清理临时文件）...")

    def _on_progress(self, done: int, total: int, message: str) -> None:
        if total > 0:
            self.progress.setValue(max(0, min(1000, int(round(done * 1000.0 / total)))))
        self.lbl_progress.setText(message)

    def _finish_worker(self) -> None:
        worker = self._worker
        self._worker = None
        if worker is not None:
            worker.deleteLater()
        self._set_busy(False)
        self._refresh_status()

    def _on_succeeded(self, action: str, result) -> None:
        self._finish_worker()
        self._sync_advanced_fields()
        self._persist_settings()
        if action == "install_base":
            self.lbl_progress.setText("共享运行环境安装完成")
            QMessageBox.information(self, "共享运行环境", "共享运行环境安装完成，所有模型可自动使用。")
        elif action == "install_bundle":
            title = result.get("title", "") if isinstance(result, dict) else ""
            license_text = result.get("license", "") if isinstance(result, dict) else ""
            self.lbl_progress.setText(f"{title} 安装并自检完成")
            QMessageBox.information(
                self,
                "模型安装完成",
                f"{title} 已安装并通过自检，已自动配置使用。\n"
                "如需改用其他权重，可在该模型卡片中点击“选择本地权重…”。\n"
                f"许可: {license_text}",
            )
        elif action == "uninstall_bundle":
            self.lbl_progress.setText("模型已卸载")
        elif action == "uninstall_base":
            self.lbl_progress.setText("共享运行环境已卸载")

    def _on_failed(self, action: str, message: str) -> None:
        self._finish_worker()
        self._persist_settings()
        self.lbl_progress.setText(f"操作失败/取消: {message}")
        QMessageBox.warning(self, "模型配置操作失败", message)

    # ---------- close handling ----------
    def _worker_running(self) -> bool:
        return self._worker is not None and self._worker.isRunning()

    def accept(self) -> None:
        if self._worker_running():
            QMessageBox.information(self, "正在执行", "请先等待下载/安装任务完成，或点击“取消任务”。")
            return
        self._finalize_settings()
        super().accept()

    def reject(self) -> None:
        if self._worker_running():
            QMessageBox.information(self, "正在执行", "请先等待下载/安装任务完成，或点击“取消任务”。")
            return
        self._finalize_settings()
        super().reject()

    def closeEvent(self, event) -> None:
        if self._worker_running():
            QMessageBox.information(self, "正在执行", "请先等待下载/安装任务完成，或点击“取消任务”。")
            event.ignore()
            return
        self._finalize_settings()
        super().closeEvent(event)
