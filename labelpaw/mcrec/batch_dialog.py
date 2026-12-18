# -*- coding: utf-8 -*-
"""Dialog for configuring a batch AI pre-annotation run."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from .prelabel import categories_from_text, default_batch_frame_range

_DIALOG_QSS = """
QDialog { background: #0b1220; color: #e2e8f0; }
QLabel { color: #cbd5e1; }
QLineEdit, QSpinBox {
    background: #111827; color: #e2e8f0; border: 1px solid #334155;
    border-radius: 5px; padding: 4px 7px;
}
QPushButton {
    background: #1e293b; color: #e2e8f0; border: 1px solid #334155;
    border-radius: 6px; padding: 5px 10px;
}
QPushButton:hover { background: #273449; }
QPushButton:disabled { color: #64748b; }
QCheckBox { color: #cbd5e1; spacing: 5px; }
"""


class BatchPrelabelDialog(QDialog):
    def __init__(
        self,
        total_frames: int,
        current_frame: int,
        cameras: list[int],
        default_query: str = "person</c>box",
        yolo_detect_available: bool = False,
        yolo_pose_available: bool = False,
        rtmo_available: bool = False,
        rtmpose_available: bool = False,
        rtmw_available: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self.total_frames = max(1, int(total_frames))
        self.current_frame = max(0, min(int(current_frame), self.total_frames - 1))
        self._cameras = list(cameras)
        self.setWindowTitle("批量 AI 预标注")
        self.setMinimumWidth(620)
        self.setStyleSheet(_DIALOG_QSS)

        root = QVBoxLayout(self)
        intro = QLabel(
            "在后台按帧范围和相机批量运行模型。结果只作为待确认预标注写入校对项目：\n"
            "Sapiens2 / RTMPose / RTMW 只更新“待确认”的骨架关键点；RTMO 重标配对骨架并添加新骨架建议；\n"
            "LocateAnything3B / YOLO 检测添加物体建议；YOLO 姿态添加骨架建议；同一来源上次未确认的建议会被替换，\n"
            "已确认结果都不会被覆盖。RTMO / RTMPose / RTMW 使用 CPU ONNX 推理，不占用显存；批量结束后自动释放模型。"
        )
        intro.setWordWrap(True)
        intro.setStyleSheet("color: #94a3b8; font-size: 12px;")
        root.addWidget(intro)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(8)

        default_start, default_end = default_batch_frame_range(self.current_frame, self.total_frames, 30)
        self.spin_start = QSpinBox()
        self.spin_start.setRange(0, self.total_frames - 1)
        self.spin_start.setValue(default_start)
        self.spin_end = QSpinBox()
        self.spin_end.setRange(0, self.total_frames - 1)
        self.spin_end.setValue(default_end)
        range_row = QHBoxLayout()
        range_row.setSpacing(6)
        range_row.addWidget(self.spin_start)
        range_row.addWidget(QLabel("至"))
        range_row.addWidget(self.spin_end)
        btn_current = QPushButton("当前帧")
        btn_current.clicked.connect(lambda: self._set_range(self.current_frame, self.current_frame))
        btn_all = QPushButton("全部帧")
        btn_all.clicked.connect(lambda: self._set_range(0, self.total_frames - 1))
        range_row.addWidget(btn_current)
        range_row.addWidget(btn_all)
        range_row.addStretch(1)
        form.addRow("帧范围:", range_row)

        cams_row = QHBoxLayout()
        cams_row.setSpacing(10)
        self.cam_checks: dict[int, QCheckBox] = {}
        for cam_id in self._cameras:
            check = QCheckBox(f"cam {cam_id}")
            check.setChecked(True)
            check.toggled.connect(self._update_summary)
            cams_row.addWidget(check)
            self.cam_checks[cam_id] = check
        cams_row.addStretch(1)
        form.addRow("相机:", cams_row)

        step_row = QHBoxLayout()
        step_row.setSpacing(6)
        self.spin_step = QSpinBox()
        self.spin_step.setRange(1, 100)
        self.spin_step.setValue(1)
        self.spin_step.setToolTip("每隔 N 帧取一帧。逐帧=1；大范围快速预标注可用 2/5/10")
        step_row.addWidget(self.spin_step)
        step_hint = QLabel("每隔 N 帧处理一帧（1=逐帧；大范围时可设 2/5/10 加速）")
        step_hint.setStyleSheet("color: #64748b; font-size: 11px;")
        step_row.addWidget(step_hint)
        step_row.addStretch(1)
        form.addRow("帧步长:", step_row)

        models_box = QVBoxLayout()
        models_box.setSpacing(5)
        models_row = QHBoxLayout()
        models_row.setSpacing(14)
        self.chk_sapiens = QCheckBox("Sapiens2 重标骨架")
        self.chk_sapiens.setChecked(True)
        self.chk_rtmo = QCheckBox("RTMO 重标/新增骨架")
        self.chk_rtmo.setChecked(bool(rtmo_available))
        if not rtmo_available:
            self.chk_rtmo.setEnabled(False)
            self.chk_rtmo.setToolTip("请先在“模型配置”中下载安装 RTMO 姿态模型，或选择本地权重")
        self.chk_rtmpose = QCheckBox("RTMPose 重标骨架")
        self.chk_rtmpose.setChecked(bool(rtmpose_available))
        if not rtmpose_available:
            self.chk_rtmpose.setEnabled(False)
            self.chk_rtmpose.setToolTip("请先在“模型配置”中下载安装 RTMPose 姿态模型，或选择本地权重")
        self.chk_rtmw = QCheckBox("RTMW 重标骨架")
        self.chk_rtmw.setChecked(bool(rtmw_available))
        if not rtmw_available:
            self.chk_rtmw.setEnabled(False)
            self.chk_rtmw.setToolTip("请先在“模型配置”中下载安装 RTMW 姿态模型，或选择本地权重")
        self.chk_locate = QCheckBox("LocateAnything3B 检测物体")
        self.chk_locate.setChecked(True)
        models_row.addWidget(self.chk_sapiens)
        models_row.addWidget(self.chk_rtmo)
        models_row.addWidget(self.chk_rtmpose)
        models_row.addWidget(self.chk_rtmw)
        models_row.addStretch(1)
        yolo_row = QHBoxLayout()
        yolo_row.setSpacing(14)
        self.chk_yolo_detect = QCheckBox("YOLO 检测")
        self.chk_yolo_detect.setChecked(bool(yolo_detect_available))
        if not yolo_detect_available:
            self.chk_yolo_detect.setEnabled(False)
            self.chk_yolo_detect.setToolTip("请先在“模型配置”中下载安装 YOLO 检测模型，或选择本地权重")
        self.chk_yolo_pose = QCheckBox("YOLO 姿态")
        self.chk_yolo_pose.setChecked(bool(yolo_pose_available))
        if not yolo_pose_available:
            self.chk_yolo_pose.setEnabled(False)
            self.chk_yolo_pose.setToolTip("请先在“模型配置”中下载安装 YOLO 姿态模型，或选择本地权重")
        yolo_row.addWidget(self.chk_locate)
        yolo_row.addWidget(self.chk_yolo_detect)
        yolo_row.addWidget(self.chk_yolo_pose)
        yolo_row.addStretch(1)
        models_box.addLayout(models_row)
        models_box.addLayout(yolo_row)
        form.addRow("运行模型:", models_box)

        self.chk_resume = QCheckBox("断点续跑：跳过本项目已成功处理过的同类任务（更换模型权重或查询类别后请取消勾选）")
        self.chk_resume.setChecked(True)
        self.chk_resume.setToolTip("按“模型 + 帧 + 相机”记录成功完成的任务；取消或失败后再次运行相同任务时自动跳过，已确认/人工修改结果不会被覆盖")
        form.addRow("续跑:", self.chk_resume)

        self.edit_query = QLineEdit(default_query or "person</c>box")
        self.edit_query.setPlaceholderText("person</c>box")
        self.edit_query.setToolTip("仅 LocateAnything3B 使用；多个类别用 </c> 分隔（建议英文）")
        form.addRow("物体查询类别:", self.edit_query)
        root.addLayout(form)

        self.lbl_summary = QLabel("")
        self.lbl_summary.setWordWrap(True)
        self.lbl_summary.setStyleSheet("color: #cbd5e1; font-size: 12px;")
        root.addWidget(self.lbl_summary)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("开始预标注")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        for signal in (
            self.spin_start.valueChanged,
            self.spin_end.valueChanged,
            self.spin_step.valueChanged,
            self.chk_sapiens.toggled,
            self.chk_rtmo.toggled,
            self.chk_rtmpose.toggled,
            self.chk_rtmw.toggled,
            self.chk_locate.toggled,
            self.chk_yolo_detect.toggled,
            self.chk_yolo_pose.toggled,
        ):
            signal.connect(self._update_summary)
        self._update_summary()

    def _set_range(self, start: int, end: int) -> None:
        self.spin_start.setValue(max(0, min(self.total_frames - 1, start)))
        self.spin_end.setValue(max(0, min(self.total_frames - 1, end)))
        self._update_summary()

    def _update_summary(self, *_args) -> None:
        locate_on = self.chk_locate.isChecked()
        self.edit_query.setEnabled(locate_on)
        start, end = self.spin_start.value(), self.spin_end.value()
        step = max(1, self.spin_step.value())
        frame_count = (end - start) // step + 1 if end >= start else 0
        cam_count = sum(1 for check in self.cam_checks.values() if check.isChecked())
        models = (
            int(self.chk_sapiens.isChecked())
            + int(self.chk_rtmo.isChecked())
            + int(self.chk_rtmpose.isChecked())
            + int(self.chk_rtmw.isChecked())
            + int(locate_on)
            + int(self.chk_yolo_detect.isChecked())
            + int(self.chk_yolo_pose.isChecked())
        )
        requests = frame_count * cam_count * models
        step_text = f"（步长 {step}）" if step > 1 else ""
        lines = [
            f"将处理 {frame_count} 帧{step_text} × {cam_count} 相机，最多 {requests} 个模型请求"
            "（Sapiens2 / RTMPose / RTMW 会跳过没有待确认骨架的相机帧，RTMO 对每帧执行多人检测）。",
            "Sapiens2/Locate/YOLO 首次加载约 10~25 秒；RTMO/RTMPose/RTMW 为 CPU 推理（约 0.2~1 秒/帧，不占显存）。",
            "运行中可取消，已完成的结果会保留；批量结束/取消后自动卸载模型并释放显存。",
        ]
        self.lbl_summary.setText("\n".join(lines))

    def _selected_cameras(self) -> list[int]:
        return sorted(cam_id for cam_id, check in self.cam_checks.items() if check.isChecked())

    def _on_accept(self) -> None:
        start, end = self.spin_start.value(), self.spin_end.value()
        if start > end:
            QMessageBox.warning(self, "帧范围无效", "起始帧不能大于结束帧。")
            return
        if not self._selected_cameras():
            QMessageBox.warning(self, "未选择相机", "请至少勾选一个相机。")
            return
        if not any(
            check.isChecked()
            for check in (
                self.chk_sapiens,
                self.chk_rtmo,
                self.chk_rtmpose,
                self.chk_rtmw,
                self.chk_locate,
                self.chk_yolo_detect,
                self.chk_yolo_pose,
            )
        ):
            QMessageBox.warning(self, "未选择模型", "请至少勾选一个要运行的模型。")
            return
        if self.chk_locate.isChecked() and not categories_from_text(self.edit_query.text()):
            QMessageBox.warning(self, "查询类别为空", "运行 LocateAnything3B 时请填写至少一个查询类别，例如 person</c>box。")
            return
        self.accept()

    def options(self) -> dict:
        return {
            "start_frame": int(self.spin_start.value()),
            "end_frame": int(self.spin_end.value()),
            "cameras": self._selected_cameras(),
            "frame_step": int(self.spin_step.value()),
            "resume": bool(self.chk_resume.isChecked()),
            "run_sapiens2": bool(self.chk_sapiens.isChecked()),
            "run_rtmo": bool(self.chk_rtmo.isChecked()),
            "run_rtmpose": bool(self.chk_rtmpose.isChecked()),
            "run_rtmw": bool(self.chk_rtmw.isChecked()),
            "run_locate": bool(self.chk_locate.isChecked()),
            "run_yolo_detect": bool(self.chk_yolo_detect.isChecked()),
            "run_yolo_pose": bool(self.chk_yolo_pose.isChecked()),
            "categories": categories_from_text(self.edit_query.text()),
        }
