# -*- coding: utf-8 -*-
"""DTW action clip labeling, skeleton sequence export and template training UI."""
from __future__ import annotations

import os
from datetime import datetime
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .dtw import DtwClassifier
from .dtw_dataset import build_dtw_bundle, extract_clip_sequence, save_dtw_bundle
from .project import KIND_SKELETON, OverlayProject, ReviewItem
from .sequence_export import export_skeleton_sequences
from .session import MCRecSession
from .skeletons import SkeletonSchema

_DIALOG_QSS = """
QDialog { background: #0b1220; color: #e2e8f0; }
QLabel { color: #cbd5e1; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit {
    background: #111827; color: #e2e8f0; border: 1px solid #334155;
    border-radius: 5px; padding: 4px 7px;
}
QListWidget {
    background: #111827; color: #e2e8f0; border: 1px solid #334155;
    border-radius: 6px; padding: 3px;
}
QListWidget::item { padding: 5px 4px; }
QListWidget::item:selected { background: #155e75; color: #ffffff; }
QPushButton {
    background: #1e293b; color: #e2e8f0; border: 1px solid #334155;
    border-radius: 6px; padding: 5px 10px;
}
QPushButton:hover { background: #273449; }
QPushButton:disabled { color: #64748b; background: #111827; border-color: #1e293b; }
QTabWidget::pane { border: 1px solid #334155; border-radius: 6px; top: -1px; }
QTabBar::tab {
    background: #111827; color: #94a3b8; padding: 7px 16px;
    border: 1px solid #334155; border-bottom: none; border-top-left-radius: 6px; border-top-right-radius: 6px;
}
QTabBar::tab:selected { background: #155e75; color: #ffffff; }
QCheckBox { color: #cbd5e1; spacing: 5px; }
"""


class DtwDialog(QDialog):
    def __init__(
        self,
        session: MCRecSession,
        project: OverlayProject,
        schema: Optional[SkeletonSchema],
        current_frame: int = 0,
        selected_item: Optional[ReviewItem] = None,
        parent=None,
    ):
        super().__init__(parent)
        self.session = session
        self.project = project
        self.schema = schema
        self.current_frame = max(0, min(int(current_frame), session.total_frames - 1))
        self.selected_item = selected_item
        self._last_bundle: Optional[dict] = None
        self.setWindowTitle("DTW 动作识别（动作片段 / 骨架序列 / 模板评估）")
        self.resize(940, 680)
        self.setStyleSheet(_DIALOG_QSS)

        root = QVBoxLayout(self)
        header = QLabel(
            f"会话: {session.name}  ·  骨架: {schema.name + f' ({schema.kpt_count}点)' if schema else '未选择'}  ·  "
            f"动作片段使用已确认的原始 MCIS 骨架轨迹（相机 + person_id），不包含无跨帧 ID 的模型建议。"
        )
        header.setWordWrap(True)
        header.setStyleSheet("color: #94a3b8; font-size: 12px;")
        root.addWidget(header)

        tabs = QTabWidget()
        tabs.addTab(self._build_clips_tab(), "1. 动作片段与序列导出")
        tabs.addTab(self._build_train_tab(), "2. DTW 模板构建与评估")
        root.addWidget(tabs, 1)

        close_row = QHBoxLayout()
        close_row.addStretch(1)
        btn_close = QPushButton("关闭")
        btn_close.clicked.connect(self.accept)
        close_row.addWidget(btn_close)
        root.addLayout(close_row)

        self._refresh_clips()
        self._prefill_from_selection()

    # ---------- Tab 1: clips ----------
    def _build_clips_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        body = QHBoxLayout()
        body.setSpacing(10)
        left = QVBoxLayout()
        left.addWidget(QLabel("动作片段列表（保存在校对项目中）"))
        self.list_clips = QListWidget()
        left.addWidget(self.list_clips, 1)
        del_row = QHBoxLayout()
        self.btn_delete_clip = QPushButton("删除选中片段")
        self.btn_delete_clip.clicked.connect(self._delete_selected_clip)
        del_row.addWidget(self.btn_delete_clip)
        del_row.addStretch(1)
        left.addLayout(del_row)
        body.addLayout(left, 3)

        right_box = QVBoxLayout()
        right_box.addWidget(QLabel("添加动作片段"))
        form = QFormLayout()
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(7)
        self.edit_action_class = QLineEdit()
        self.edit_action_class.setPlaceholderText("动作类别，例如 wave / squat")
        form.addRow("动作类别:", self.edit_action_class)

        self.combo_action_cam = QComboBox()
        for cam_id in self.session.cameras:
            self.combo_action_cam.addItem(f"cam {cam_id}", cam_id)
        form.addRow("相机:", self.combo_action_cam)

        self.edit_action_person = QLineEdit()
        self.edit_action_person.setPlaceholderText("原始 MCIS 骨架 person_id（从列表选择后点右侧按钮）")
        form.addRow("人物 ID:", self.edit_action_person)

        self.btn_use_selected = QPushButton("使用当前选中骨架")
        self.btn_use_selected.setToolTip("用主窗口当前选中的原始 MCIS 骨架填充相机和人物 ID（模型添加的建议无跨帧 ID，不可用）")
        self.btn_use_selected.clicked.connect(self._use_selected_skeleton)
        form.addRow("", self.btn_use_selected)

        self.spin_action_start = QSpinBox()
        self.spin_action_start.setRange(0, self.session.total_frames - 1)
        self.spin_action_start.setValue(max(0, self.current_frame - 15))
        self.spin_action_end = QSpinBox()
        self.spin_action_end.setRange(0, self.session.total_frames - 1)
        self.spin_action_end.setValue(min(self.session.total_frames - 1, self.current_frame + 15))
        form.addRow("起始帧:", self.spin_action_start)
        form.addRow("结束帧:", self.spin_action_end)
        right_box.addLayout(form)

        self.btn_add_clip = QPushButton("添加片段")
        self.btn_add_clip.clicked.connect(self._add_clip_from_fields)
        right_box.addWidget(self.btn_add_clip)
        hint = QLabel("每个片段至少需要 2 帧已确认骨架，才会参与 DTW 训练/评估。")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #64748b; font-size: 11px;")
        right_box.addWidget(hint)
        right_box.addStretch(1)
        body.addLayout(right_box, 2)
        layout.addLayout(body, 1)

        export_row = QHBoxLayout()
        self.btn_export_sequences = QPushButton("导出骨架序列 JSON...")
        self.btn_export_sequences.setToolTip("把动作片段帧范围内所有已确认的原始骨架轨迹导出为序列文件（供外部训练/调试）")
        self.btn_export_sequences.clicked.connect(self._export_sequences)
        self.lbl_clip_status = QLabel("")
        self.lbl_clip_status.setStyleSheet("color: #94a3b8; font-size: 12px;")
        export_row.addWidget(self.btn_export_sequences)
        export_row.addWidget(self.lbl_clip_status, 1)
        layout.addLayout(export_row)
        return tab

    def _prefill_from_selection(self) -> None:
        item = self.selected_item
        if item is not None and item.kind == KIND_SKELETON and not item.is_extra:
            self._apply_skeleton_to_fields(item)

    def _apply_skeleton_to_fields(self, item: ReviewItem) -> None:
        index = self.combo_action_cam.findData(item.cam_id)
        if index >= 0:
            self.combo_action_cam.setCurrentIndex(index)
        self.edit_action_person.setText(str(item.local_id))
        self.lbl_clip_status.setText(f"已从选中骨架填充: cam {item.cam_id} · person {item.local_id}")

    def _use_selected_skeleton(self) -> None:
        item = self.selected_item
        if item is None or item.kind != KIND_SKELETON or item.is_extra:
            QMessageBox.information(self, "动作片段", "请先在主窗口选中一个原始 MCIS 骨架（模型添加的建议没有跨帧轨迹 ID）。")
            return
        self._apply_skeleton_to_fields(item)

    def _refresh_clips(self) -> None:
        self.list_clips.clear()
        for action in self.project.actions:
            text = (
                f"[{action.get('class_name')}]  cam {action.get('cam_id')} · person {action.get('person_id')} · "
                f"帧 {action.get('start_frame')} ~ {action.get('end_frame')}"
            )
            entry = QListWidgetItem(text)
            entry.setData(Qt.UserRole, action.get("id"))
            self.list_clips.addItem(entry)
        self.lbl_clip_status.setText(f"当前共 {len(self.project.actions)} 个动作片段")
        self.btn_delete_clip.setEnabled(bool(self.project.actions))
        self.btn_export_sequences.setEnabled(bool(self.project.actions))

    def _add_clip_from_fields(self) -> bool:
        class_name = self.edit_action_class.text().strip()
        person_text = self.edit_action_person.text().strip()
        if not class_name:
            QMessageBox.warning(self, "动作片段", "请填写动作类别。")
            return False
        if not person_text:
            QMessageBox.warning(self, "动作片段", "请填写或选择原始骨架的 person_id。")
            return False
        person_id: object = int(person_text) if person_text.lstrip("-").isdigit() else person_text
        cam_id = self.combo_action_cam.currentData()
        start = self.spin_action_start.value()
        end = self.spin_action_end.value()
        try:
            action = self.project.add_action(class_name, int(cam_id), person_id, start, end)
            self.project.save()
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "动作片段", str(exc))
            return False
        self._refresh_clips()
        self.btn_use_selected.setEnabled(True)
        if self.parent() is not None and hasattr(self.parent(), "_save_project"):
            try:
                self.parent()._save_project()
            except Exception:
                pass
        self.lbl_clip_status.setText(
            f"已添加片段: {action['class_name']} · cam {action['cam_id']} · person {action['person_id']} · 帧 {start}~{end}"
        )
        return True

    def _delete_selected_clip(self) -> None:
        current = self.list_clips.currentItem()
        if current is None:
            return
        action_id = current.data(Qt.UserRole)
        if self.project.remove_action(action_id):
            self.project.save()
            self._refresh_clips()
            if self.parent() is not None and hasattr(self.parent(), "_save_project"):
                try:
                    self.parent()._save_project()
                except Exception:
                    pass

    def _export_sequences(self) -> None:
        if not self.project.actions:
            QMessageBox.information(self, "导出骨架序列", "请先添加至少一个动作片段。")
            return
        start = min(int(a["start_frame"]) for a in self.project.actions)
        end = max(int(a["end_frame"]) for a in self.project.actions)
        cameras = sorted({int(a["cam_id"]) for a in self.project.actions})
        default_dir = os.path.join(os.path.dirname(self.project.path), "mcrec_sequences")
        default_path = os.path.join(default_dir, f"{self.session.name}_skeleton_sequences.json")
        path, _ = QFileDialog.getSaveFileName(self, "导出骨架序列", default_path, "JSON (*.json)")
        if not path:
            return
        try:
            payload = export_skeleton_sequences(
                self.session,
                self.project,
                out_path=path,
                start_frame=start,
                end_frame=end,
                cameras=cameras,
                kpt_count=self.schema.kpt_count if self.schema else 0,
            )
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "导出骨架序列失败", str(exc))
            return
        self.lbl_clip_status.setText(f"已导出 {len(payload['sequences'])} 条骨架序列: {path}")
        QMessageBox.information(
            self,
            "导出骨架序列",
            f"已导出 {len(payload['sequences'])} 条骨架序列（帧范围 {start}~{end}）。\n{path}",
        )

    # ---------- Tab 2: DTW build & eval ----------
    def _build_train_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        params = QHBoxLayout()
        params.setSpacing(10)
        params.addWidget(QLabel("DTW 窗口比例:"))
        self.spin_band = QDoubleSpinBox()
        self.spin_band.setRange(0.05, 0.5)
        self.spin_band.setSingleStep(0.05)
        self.spin_band.setDecimals(2)
        self.spin_band.setValue(0.25)
        self.spin_band.setToolTip("Sakoe-Chiba 带宽 = max(长度差, 比例 × 较长序列长度)")
        params.addWidget(self.spin_band)
        self.chk_calibrate = QCheckBox("自动校准拒识阈值（留一距离分位数）")
        self.chk_calibrate.setChecked(True)
        params.addWidget(self.chk_calibrate)
        params.addStretch(1)
        layout.addLayout(params)

        btn_row = QHBoxLayout()
        self.btn_train = QPushButton("构建模板并留一评估")
        self.btn_train.clicked.connect(self._train_and_evaluate)
        self.btn_save_bundle = QPushButton("保存 DTW 模型包...")
        self.btn_save_bundle.setEnabled(False)
        self.btn_save_bundle.clicked.connect(self._save_bundle)
        self.btn_test_bundle = QPushButton("加载模型包测试当前片段...")
        self.btn_test_bundle.setToolTip("用选中的模型包对第 1 页当前填写的 相机/人物/帧范围 已确认骨架序列做动作预测")
        self.btn_test_bundle.clicked.connect(self._test_with_bundle)
        btn_row.addWidget(self.btn_train)
        btn_row.addWidget(self.btn_save_bundle)
        btn_row.addWidget(self.btn_test_bundle)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)

        self.txt_report = QPlainTextEdit()
        self.txt_report.setReadOnly(True)
        self.txt_report.setPlaceholderText("点击“构建模板并留一评估”查看类别统计、阈值、留一准确率和混淆矩阵。")
        layout.addWidget(self.txt_report, 1)
        return tab

    def _format_bundle_report(self, bundle: dict) -> str:
        loo = bundle.get("loo")
        lines = [
            f"使用片段: {len(bundle['used'])}，跳过片段: {len(bundle['skipped'])}",
            f"关键点数: {bundle.get('kpt_count')}  ·  DTW 窗口比例: {bundle['config']['band_ratio']}",
        ]
        counts: dict[str, int] = {}
        for item in bundle["used"]:
            counts[item["class_name"]] = counts.get(item["class_name"], 0) + 1
        lines.append("类别分布: " + "  ".join(f"{name}={count}" for name, count in sorted(counts.items())))
        threshold = bundle.get("threshold")
        lines.append(f"拒识阈值: {('未校准' if threshold is None else f'{threshold:.4f}')}")
        if any(count < 2 for count in counts.values()):
            lines.append("注意: 存在只有 1 个片段的类别，留一评估时该类样本无法被正确召回；建议每类至少 2 个片段。")
        if loo is None:
            lines.append("留一评估: 至少需要 2 个片段（当前跳过）")
        else:
            lines.append(
                f"留一评估: 正确 {loo['correct']} / {loo['total']}（准确率 {loo['accuracy'] * 100:.1f}%），拒识 {loo['rejected']} 个"
            )
            lines.append("混淆矩阵（行=真实，列=预测）:")
            for truth, row in loo.get("confusion", {}).items():
                parts = [f"{pred}={count}" for pred, count in row.items() if count]
                lines.append(f"  {truth}: " + (", ".join(parts) if parts else "-"))
            lines.append("逐片段预测:")
            for detail in loo.get("details", []):
                rejected = " [拒识]" if detail["rejected"] else ""
                lines.append(
                    f"  #{detail['clip_index'] + 1} 真实={detail['truth']} 预测={detail['predicted']} "
                    f"距离={detail['distance']:.4f} 帧数={detail['frames']}{rejected}"
                )
        if bundle["skipped"]:
            lines.append("跳过片段:")
            for skipped in bundle["skipped"]:
                lines.append(
                    f"  [{skipped['class_name']}] cam {skipped['cam_id']} person {skipped['person_id']} "
                    f"{skipped['clip_id']}: {skipped['reason']}"
                )
        return "\n".join(lines)

    def _train_and_evaluate(self) -> Optional[dict]:
        try:
            bundle = build_dtw_bundle(
                self.session,
                self.project,
                list(self.project.actions),
                kpt_count=self.schema.kpt_count if self.schema else 0,
                band_ratio=float(self.spin_band.value()),
                calibrate=bool(self.chk_calibrate.isChecked()),
            )
        except (ValueError, OSError) as exc:
            self._last_bundle = None
            self.btn_save_bundle.setEnabled(False)
            self.txt_report.setPlainText(f"构建失败: {exc}")
            QMessageBox.warning(self, "DTW 模板构建", str(exc))
            return None
        self._last_bundle = bundle
        self.btn_save_bundle.setEnabled(True)
        self.txt_report.setPlainText(self._format_bundle_report(bundle))
        return bundle

    def _save_bundle(self) -> None:
        if self._last_bundle is None:
            return
        default_dir = os.path.join(os.path.dirname(self.project.path), "mcrec_dtw")
        default_path = os.path.join(default_dir, f"{self.session.name}_dtw_bundle.json")
        path, _ = QFileDialog.getSaveFileName(self, "保存 DTW 模型包", default_path, "JSON (*.json)")
        if not path:
            return
        meta = {
            "session": self.session.name,
            "schema_id": self.schema.id if self.schema else "",
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        try:
            save_dtw_bundle(path, self._last_bundle, meta=meta)
        except OSError as exc:
            QMessageBox.warning(self, "保存 DTW 模型包失败", str(exc))
            return
        self.txt_report.appendPlainText(f"\n已保存模型包: {path}")
        QMessageBox.information(self, "保存 DTW 模型包", f"已保存:\n{path}")

    def _test_with_bundle(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择 DTW 模型包",
            os.path.join(os.path.dirname(self.project.path), "mcrec_dtw"),
            "DTW 模型包 (*.json);;所有文件 (*.*)",
        )
        if not path:
            return
        self._predict_clip_with_bundle(path)

    def _predict_clip_with_bundle(self, bundle_path: str) -> Optional[dict]:
        try:
            classifier = DtwClassifier.load(bundle_path)
        except Exception as exc:
            QMessageBox.warning(self, "加载 DTW 模型包失败", str(exc))
            return None
        person_text = self.edit_action_person.text().strip()
        if not person_text:
            QMessageBox.warning(self, "测试当前片段", "请在第 1 页填写动作片段的相机、人物 ID 和帧范围。")
            return None
        person_id: object = int(person_text) if person_text.lstrip("-").isdigit() else person_text
        start = self.spin_action_start.value()
        end = self.spin_action_end.value()
        clip = {
            "cam_id": int(self.combo_action_cam.currentData()),
            "person_id": person_id,
            "start_frame": start,
            "end_frame": end,
        }
        frames, keypoints, _ = extract_clip_sequence(
            self.session, self.project, clip, self.schema.kpt_count if self.schema else 0
        )
        if len(frames) < 2:
            QMessageBox.warning(self, "测试当前片段", f"该片段只有 {len(frames)} 帧已确认原始骨架，至少需要 2 帧。")
            return None
        result = classifier.predict(keypoints)
        top_text = ", ".join(f"{label}={float(distance):.4f}" for label, distance in result["top"][:3])
        rejected_text = " [拒识]" if result["rejected"] else ""
        line = (
            f"\n[模型包测试] {os.path.basename(bundle_path)}\n"
            f"  片段: cam {clip['cam_id']} · person {person_id} · 帧 {start}~{end} · 已确认帧数 {len(frames)}\n"
            f"  预测: {result['label']}{rejected_text}（best={result['best_class']}, distance={result['best_distance']:.4f}）\n"
            f"  Top: {top_text}"
        )
        self.txt_report.appendPlainText(line)
        self.lbl_clip_status.setText(f"模型包测试: {result['label']}（距离 {result['best_distance']:.4f}）")
        return result
