# -*- coding: utf-8 -*-
"""Dialog for configuring external AI pre-annotation model paths."""
from __future__ import annotations

import os
from datetime import datetime

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from labelpaw.config.paths import get_app_root_dir

from .providers.model_config import ModelSettings, default_model_settings, save_model_settings

_DIALOG_QSS = """
QDialog { background: #0b1220; color: #e2e8f0; }
QLabel { color: #cbd5e1; }
QLineEdit {
    background: #111827; color: #e2e8f0; border: 1px solid #334155;
    border-radius: 5px; padding: 5px 7px;
}
QPushButton {
    background: #1e293b; color: #e2e8f0; border: 1px solid #334155;
    border-radius: 6px; padding: 5px 10px;
}
QPushButton:hover { background: #273449; }
QPushButton:disabled { color: #64748b; }
"""


class ModelSettingsDialog(QDialog):
    def __init__(self, settings: ModelSettings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("AI 模型设置")
        self.setMinimumWidth(760)
        self.setStyleSheet(_DIALOG_QSS)
        self._original_path = settings.config_path

        root = QVBoxLayout(self)
        intro = QLabel(
            "模型在独立的外部 Python 环境中运行，主界面只通过 worker 进程调用。\n"
            "Sapiens2 使用 308 点姿态模型，界面取前 17 个 COCO 关键点；LocateAnything3B 按查询类别返回物体框。\n"
            "YOLO 权重可选填：检测权重用于补充物体框，姿态权重用于补充骨架建议（需 ultralytics 环境）。"
        )
        intro.setWordWrap(True)
        intro.setStyleSheet("color: #94a3b8; font-size: 12px;")
        root.addWidget(intro)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(8)

        self.edit_sapiens_model = QLineEdit()
        form.addRow("Sapiens2 权重:", self._path_row(self.edit_sapiens_model, self._browse_sapiens_model, "文件"))

        self.edit_sapiens_python = QLineEdit()
        form.addRow("Sapiens2 Python 环境:", self._path_row(self.edit_sapiens_python, self._browse_sapiens_python, "浏览"))

        self.edit_locate_dir = QLineEdit()
        form.addRow("LocateAnything3B 目录:", self._path_row(self.edit_locate_dir, self._browse_locate_dir, "文件夹"))

        self.edit_locate_python = QLineEdit()
        form.addRow("LocateAnything3B Python 环境:", self._path_row(self.edit_locate_python, self._browse_locate_python, "浏览"))

        self.edit_yolo_python = QLineEdit()
        self.edit_yolo_python.setPlaceholderText("含 ultralytics 的 Python 环境（可选）")
        form.addRow("YOLO Python 环境:", self._path_row(self.edit_yolo_python, self._browse_yolo_python, "浏览"))

        self.edit_yolo_detect = QLineEdit()
        self.edit_yolo_detect.setPlaceholderText("YOLO 检测权重 best.pt（可选）")
        form.addRow(
            "YOLO 检测权重:",
            self._path_row(
                self.edit_yolo_detect, self._browse_yolo_detect, "权重",
                extra=("最近训练", lambda: self._browse_recent_yolo_weight("detect")),
            ),
        )

        self.edit_yolo_pose = QLineEdit()
        self.edit_yolo_pose.setPlaceholderText("YOLO 姿态权重 best.pt（可选）")
        form.addRow(
            "YOLO 姿态权重:",
            self._path_row(
                self.edit_yolo_pose, self._browse_yolo_pose, "权重",
                extra=("最近训练", lambda: self._browse_recent_yolo_weight("pose")),
            ),
        )

        self.edit_yolo_conf = QDoubleSpinBox()
        self.edit_yolo_conf.setRange(0.01, 0.99)
        self.edit_yolo_conf.setSingleStep(0.05)
        self.edit_yolo_conf.setDecimals(2)
        self.edit_yolo_conf.setToolTip("YOLO 检测/姿态预标注的置信度阈值")
        form.addRow("YOLO 置信度阈值:", self.edit_yolo_conf)

        self.edit_device = QLineEdit()
        self.edit_device.setPlaceholderText("cuda:0")
        form.addRow("推理设备:", self.edit_device)
        root.addLayout(form)

        self.lbl_validation = QLabel("")
        self.lbl_validation.setWordWrap(True)
        self.lbl_validation.setStyleSheet("color: #fbbf24; font-size: 12px;")
        root.addWidget(self.lbl_validation)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("保存")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        restore_btn = QPushButton("恢复默认路径")
        restore_btn.clicked.connect(self._restore_defaults)
        buttons.addButton(restore_btn, QDialogButtonBox.ResetRole)
        root.addWidget(buttons)

        self._set_settings(settings)

    def _path_row(self, edit: QLineEdit, browse_callback, button_text: str, extra=None) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(edit, 1)
        button = QPushButton(button_text)
        button.setFixedWidth(72)
        button.clicked.connect(browse_callback)
        row.addWidget(button)
        if extra is not None:
            extra_text, extra_callback = extra
            extra_button = QPushButton(extra_text)
            extra_button.setFixedWidth(82)
            extra_button.setToolTip("从应用 runs 目录中选择最近训练生成的 best.pt / last.pt 权重")
            extra_button.clicked.connect(extra_callback)
            row.addWidget(extra_button)
        return row

    def _set_settings(self, settings: ModelSettings) -> None:
        self.edit_sapiens_model.setText(settings.sapiens2_checkpoint)
        self.edit_sapiens_python.setText(settings.sapiens2_python)
        self.edit_locate_dir.setText(settings.locateanything_model_dir)
        self.edit_locate_python.setText(settings.locateanything_python)
        self.edit_yolo_python.setText(settings.yolo_python)
        self.edit_yolo_detect.setText(settings.yolo_detect_weights)
        self.edit_yolo_pose.setText(settings.yolo_pose_weights)
        self.edit_yolo_conf.setValue(float(getattr(settings, "yolo_conf", 0.25) or 0.25))
        self.edit_device.setText(settings.device or "cuda:0")
        self.lbl_validation.setText("")

    def _restore_defaults(self) -> None:
        defaults = default_model_settings()
        defaults.config_path = self._original_path
        self._set_settings(defaults)

    def _browse_sapiens_model(self) -> None:
        start = self.edit_sapiens_model.text().strip() or ""
        if os.path.isfile(start):
            start = os.path.dirname(start)
        path, _ = QFileDialog.getOpenFileName(self, "选择 Sapiens2 权重文件", start, "Safetensors (*.safetensors);;所有文件 (*.*)")
        if path:
            self.edit_sapiens_model.setText(path)

    def _browse_sapiens_python(self) -> None:
        start = self.edit_sapiens_python.text().strip() or ""
        if os.path.isfile(start):
            start = os.path.dirname(start)
        path, _ = QFileDialog.getOpenFileName(self, "选择 Sapiens2 环境的 Python", start, "Python (python.exe python);;所有文件 (*.*)")
        if path:
            self.edit_sapiens_python.setText(path)

    def _browse_locate_dir(self) -> None:
        start = self.edit_locate_dir.text().strip() or ""
        folder = QFileDialog.getExistingDirectory(self, "选择 LocateAnything3B 模型目录", start)
        if folder:
            self.edit_locate_dir.setText(folder)

    def _browse_locate_python(self) -> None:
        start = self.edit_locate_python.text().strip() or ""
        if os.path.isfile(start):
            start = os.path.dirname(start)
        path, _ = QFileDialog.getOpenFileName(self, "选择 LocateAnything3B 环境的 Python", start, "Python (python.exe python);;所有文件 (*.*)")
        if path:
            self.edit_locate_python.setText(path)

    def _browse_yolo_python(self) -> None:
        start = self.edit_yolo_python.text().strip() or ""
        if os.path.isfile(start):
            start = os.path.dirname(start)
        path, _ = QFileDialog.getOpenFileName(self, "选择 YOLO 环境的 Python", start, "Python (python.exe python);;所有文件 (*.*)")
        if path:
            self.edit_yolo_python.setText(path)

    def _browse_yolo_detect(self) -> None:
        start = self.edit_yolo_detect.text().strip() or ""
        if os.path.isfile(start):
            start = os.path.dirname(start)
        path, _ = QFileDialog.getOpenFileName(self, "选择 YOLO 检测权重", start, "PyTorch 权重 (*.pt);;所有文件 (*.*)")
        if path:
            self.edit_yolo_detect.setText(path)

    def _browse_yolo_pose(self) -> None:
        start = self.edit_yolo_pose.text().strip() or ""
        if os.path.isfile(start):
            start = os.path.dirname(start)
        path, _ = QFileDialog.getOpenFileName(self, "选择 YOLO 姿态权重", start, "PyTorch 权重 (*.pt);;所有文件 (*.*)")
        if path:
            self.edit_yolo_pose.setText(path)

    @staticmethod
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

    def _browse_recent_yolo_weight(self, task: str) -> None:
        candidates = self._recent_trained_weights()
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
            f"最近训练的 YOLO 权重（检测和姿态需与任务匹配，不匹配时预标注会报错）:",
            labels,
            0,
            False,
        )
        if not ok:
            return
        chosen = candidates[labels.index(value)]
        if task == "pose":
            self.edit_yolo_pose.setText(chosen)
        else:
            self.edit_yolo_detect.setText(chosen)

    def _validate_path(self, label: str, path: str, want_dir: bool) -> str:
        if not path:
            return ""
        if want_dir:
            if not os.path.isdir(path):
                return f"{label} 不存在或不是目录:\n{path}"
        elif not os.path.isfile(path):
            return f"{label} 不存在:\n{path}"
        return ""

    def _on_accept(self) -> None:
        problems = [
            self._validate_path("Sapiens2 权重", self.edit_sapiens_model.text().strip(), want_dir=False),
            self._validate_path("Sapiens2 Python 环境", self.edit_sapiens_python.text().strip(), want_dir=False),
            self._validate_path("LocateAnything3B 模型目录", self.edit_locate_dir.text().strip(), want_dir=True),
            self._validate_path("LocateAnything3B Python 环境", self.edit_locate_python.text().strip(), want_dir=False),
            self._validate_path("YOLO Python 环境", self.edit_yolo_python.text().strip(), want_dir=False),
            self._validate_path("YOLO 检测权重", self.edit_yolo_detect.text().strip(), want_dir=False),
            self._validate_path("YOLO 姿态权重", self.edit_yolo_pose.text().strip(), want_dir=False),
        ]
        problems = [p for p in problems if p]
        if problems:
            self.lbl_validation.setText("\n".join(problems))
            QMessageBox.warning(self, "路径无效", "\n\n".join(problems))
            return
        self.accept()

    def settings(self) -> ModelSettings:
        device = self.edit_device.text().strip() or "cuda:0"
        return ModelSettings(
            sapiens2_checkpoint=self.edit_sapiens_model.text().strip(),
            sapiens2_python=self.edit_sapiens_python.text().strip(),
            locateanything_model_dir=self.edit_locate_dir.text().strip(),
            locateanything_python=self.edit_locate_python.text().strip(),
            yolo_python=self.edit_yolo_python.text().strip(),
            yolo_detect_weights=self.edit_yolo_detect.text().strip(),
            yolo_pose_weights=self.edit_yolo_pose.text().strip(),
            yolo_conf=float(self.edit_yolo_conf.value()),
            device=device,
            config_path=self._original_path,
        )

    def save(self) -> str:
        return save_model_settings(self.settings())
