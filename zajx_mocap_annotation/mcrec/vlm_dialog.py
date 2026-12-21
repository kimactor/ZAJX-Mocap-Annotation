# -*- coding: utf-8 -*-
"""One-click VLM pre-review dialog: classify pending object boxes with the LAN VLM.

Only pending object boxes are considered. High-confidence ``lantern`` boxes are
confirmed and high-confidence ``not_lantern`` boxes are rejected (both toggles
optional); uncertain, low-confidence and failed requests stay pending for the
human continuous review. The whole batch is one undo step and results are saved
periodically, so cancelling keeps finished work.
"""
from __future__ import annotations

import concurrent.futures as cf
import os
import threading
from typing import Optional

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .project import (
    KIND_OBJECT,
    STATUS_CONFIRMED,
    STATUS_PENDING,
    STATUS_REJECTED,
    OverlayProject,
    items_for_camera,
)
from .providers.vlm_client import classify_box, decide_action, resolve_max_tokens
from .session import MCRecSession

_SAVE_EVERY = 25


def collect_pending_objects(
    session: MCRecSession,
    project: OverlayProject,
    frame_index: Optional[int] = None,
    cam_id: Optional[int] = None,
) -> list[dict]:
    """Pending object boxes (source detections and extras) for a whole session or one view."""
    if frame_index is not None:
        frames = [int(frame_index)]
    else:
        frames = range(int(session.total_frames))
    cams = [int(cam_id)] if cam_id is not None else list(session.cameras)
    result: list[dict] = []
    for frame in frames:
        try:
            bundle = session.load_frame(frame)
        except (IndexError, OSError, ValueError):
            continue
        for cam in cams:
            for item in items_for_camera(bundle, cam, project):
                if item.kind != KIND_OBJECT or item.status != STATUS_PENDING:
                    continue
                result.append(
                    {
                        "id": item.id,
                        "frame_index": int(frame),
                        "cam_id": int(cam),
                        "bbox": list(item.bbox),
                        "title": item.title,
                        "image_path": session.image_path(cam, frame),
                    }
                )
    return result


class VlmReviewWorker(QThread):
    """Background HTTP batch: one classify_box request per pending box."""

    progress = Signal(int, int, str)
    decided = Signal(str, str, int)
    completed = Signal(dict)
    failed = Signal(str)

    def __init__(
        self,
        items: list[dict],
        base_url: str,
        model: str,
        api_key: str,
        timeout: float,
        concurrency: int,
        parent=None,
    ):
        super().__init__(parent)
        self.items = list(items)
        self.base_url = base_url
        self.model = model
        self.api_key = api_key
        self.timeout = float(timeout)
        self.concurrency = max(1, int(concurrency))
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:  # noqa: D401 - QThread entry
        counts = {"total": len(self.items), "lantern": 0, "not_lantern": 0, "uncertain": 0, "errors": 0, "cancelled": False}
        total = len(self.items)
        if total == 0:
            self.completed.emit(counts)
            return
        executor = cf.ThreadPoolExecutor(max_workers=self.concurrency)
        futures = {}
        try:
            # Local tokens are free: let the model think up to its full context length.
            max_tokens = resolve_max_tokens(self.base_url, self.model, self.api_key)
            for item in self.items:
                if self._cancel.is_set():
                    counts["cancelled"] = True
                    break
                future = executor.submit(
                    classify_box,
                    self.base_url,
                    self.model,
                    self.api_key,
                    item["image_path"],
                    item["bbox"],
                    self.timeout,
                    max_tokens,
                )
                futures[future] = item
            done = 0
            for future in cf.as_completed(futures):
                if self._cancel.is_set():
                    counts["cancelled"] = True
                    break
                item = futures[future]
                try:
                    result = future.result()
                    verdict = str(result.get("verdict") or "uncertain")
                    confidence = int(result.get("confidence", -1))
                    if verdict not in ("lantern", "not_lantern", "uncertain"):
                        verdict, confidence = "uncertain", -1
                    counts[verdict] += 1
                except Exception:  # noqa: BLE001 - per-item failure stays pending
                    verdict, confidence = "error", -1
                    counts["errors"] += 1
                done += 1
                self.decided.emit(str(item["id"]), verdict, confidence)
                self.progress.emit(done, total, str(item.get("title") or item["id"]))
        except Exception as exc:  # noqa: BLE001 - surface batch-level failure to UI
            self.failed.emit(str(exc))
            executor.shutdown(wait=False, cancel_futures=True)
            return
        for future in futures:
            future.cancel()
        executor.shutdown(wait=not counts["cancelled"], cancel_futures=True)
        self.completed.emit(counts)


class VlmReviewDialog(QDialog):
    """Options + progress for one-click VLM pre-review of the open session."""

    def __init__(self, window, parent=None):
        super().__init__(parent or window)
        self.window = window
        self.session = window.session
        self.project = window.project
        self.settings = window.model_settings
        self._worker: Optional[VlmReviewWorker] = None
        self._snapshot: Optional[dict] = None
        self._threshold = 80
        self._auto_confirm = True
        self._auto_reject = True
        self._model_name = ""
        self._counts = {"confirmed": 0, "rejected": 0, "kept": 0, "errors": 0}
        self._pending_save = 0
        self._all_items: list[dict] = []
        self._view_items: list[dict] = []

        self.setWindowTitle("VLM 预审")
        self.setMinimumWidth(640)
        root = QVBoxLayout(self)
        root.setSpacing(8)

        model = str(getattr(self.settings, "vlm_model", "") or "")
        base = str(getattr(self.settings, "vlm_base_url", "") or "")
        concurrency = int(getattr(self.settings, "vlm_concurrency", 4) or 4)
        timeout = float(getattr(self.settings, "vlm_timeout", 60.0) or 60.0)
        self._model_name = model
        lbl_model = QLabel(
            f"模型：{model or '（未配置）'} · 服务：{base or '（未配置）'} · 并发 {concurrency} · 超时 {timeout:g}s",
            wordWrap=True,
        )
        root.addWidget(lbl_model)

        if self.session is not None and self.project is not None:
            self._all_items = collect_pending_objects(self.session, self.project)
            if self.window.cam_id is not None:
                self._view_items = collect_pending_objects(
                    self.session, self.project, self.window.frame_index, self.window.cam_id
                )
        lbl_count = QLabel(
            f"待确认物体框：本会话 {len(self._all_items)} 个；当前视图（帧 {self.window.frame_index} · cam {self.window.cam_id}）{len(self._view_items)} 个",
            wordWrap=True,
        )
        root.addWidget(lbl_count)

        scope_row = QHBoxLayout()
        self.radio_all = QRadioButton(f"全部帧（所有相机）：{len(self._all_items)} 个")
        self.radio_view = QRadioButton(f"当前帧当前相机：{len(self._view_items)} 个")
        self.radio_all.setChecked(True)
        if not self._view_items:
            self.radio_view.setEnabled(False)
        scope_row.addWidget(self.radio_all)
        scope_row.addWidget(self.radio_view)
        scope_row.addStretch(1)
        root.addLayout(scope_row)

        self.chk_confirm = QCheckBox("自动确认：VLM 判为 lantern 且置信度达到阈值 → 确认")
        self.chk_confirm.setChecked(True)
        self.chk_reject = QCheckBox("自动弃用：VLM 判为 not_lantern 且置信度达到阈值 → 弃用")
        self.chk_reject.setChecked(True)
        root.addWidget(self.chk_confirm)
        root.addWidget(self.chk_reject)
        threshold_row = QHBoxLayout()
        threshold_row.addWidget(QLabel("置信度阈值（低于阈值或 uncertain 保持待确认，留给人工连续校对）："))
        self.spin_threshold = QSpinBox()
        self.spin_threshold.setRange(50, 100)
        self.spin_threshold.setValue(80)
        self.spin_threshold.setFixedWidth(70)
        threshold_row.addWidget(self.spin_threshold)
        threshold_row.addStretch(1)
        root.addLayout(threshold_row)

        hint = QLabel(
            "仅处理待确认物体框；请求失败/超时不改状态。整批可 Ctrl+Z 一次撤销；运行中可取消并保留已完成结果。",
            wordWrap=True,
        )
        hint.setStyleSheet("color: #94a3b8;")
        root.addWidget(hint)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        root.addWidget(self.progress)
        self.lbl_progress = QLabel("就绪")
        self.lbl_progress.setWordWrap(True)
        root.addWidget(self.lbl_progress)
        self.lbl_summary = QLabel("")
        self.lbl_summary.setWordWrap(True)
        self.lbl_summary.setStyleSheet("font-weight: 600;")
        root.addWidget(self.lbl_summary)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self.btn_start = QPushButton("开始预审")
        self.btn_start.clicked.connect(self._on_start)
        self.btn_cancel = QPushButton("取消预审")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._on_cancel)
        self.btn_close = QPushButton("关闭")
        self.btn_close.clicked.connect(self.accept)
        btn_row.addWidget(self.btn_start)
        btn_row.addWidget(self.btn_cancel)
        btn_row.addWidget(self.btn_close)
        root.addLayout(btn_row)

        if not self._all_items:
            self.btn_start.setEnabled(False)
            self.lbl_summary.setText("本会话没有待确认的物体框（可能已全部确认/弃用，可直接人工校对或换新会话）。")

    # ---------- worker control ----------
    def _scope_items(self) -> list[dict]:
        return self._view_items if self.radio_view.isChecked() else self._all_items

    def _set_running(self, running: bool) -> None:
        for widget in (self.radio_all, self.radio_view, self.chk_confirm, self.chk_reject, self.spin_threshold):
            widget.setEnabled(not running and not (widget is self.radio_view and not self._view_items))
        self.btn_start.setEnabled(not running)
        self.btn_cancel.setEnabled(running)
        self.btn_close.setEnabled(not running)

    def _on_start(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        if self.session is None or self.project is None:
            return
        base = str(getattr(self.settings, "vlm_base_url", "") or "").strip()
        model = str(getattr(self.settings, "vlm_model", "") or "").strip()
        if not base or not model:
            QMessageBox.warning(self, "VLM 预审", "请先在「模型配置」中填写 VLM 服务地址和模型名，并点“测试连通”确认可用。")
            return
        items = self._scope_items()
        if not items:
            QMessageBox.information(self, "VLM 预审", "所选范围内没有待确认的物体框。")
            return
        self._threshold = int(self.spin_threshold.value())
        self._auto_confirm = bool(self.chk_confirm.isChecked())
        self._auto_reject = bool(self.chk_reject.isChecked())
        if not self._auto_confirm and not self._auto_reject:
            QMessageBox.information(self, "VLM 预审", "请至少勾选“自动确认”或“自动弃用”之一。")
            return
        self._snapshot = self.window._snapshot_project()
        self._counts = {"confirmed": 0, "rejected": 0, "kept": 0, "errors": 0}
        self._pending_save = 0
        self._total = len(items)
        self.lbl_summary.setText("")
        self.progress.setRange(0, max(1, self._total))
        self.progress.setValue(0)
        self.lbl_progress.setText("正在连接 VLM 并预审…")
        self._set_running(True)
        self.window._set_ai_busy(True)
        worker = VlmReviewWorker(
            items,
            base,
            model,
            str(getattr(self.settings, "vlm_api_key", "") or ""),
            float(getattr(self.settings, "vlm_timeout", 60.0) or 60.0),
            int(getattr(self.settings, "vlm_concurrency", 4) or 4),
            parent=self,
        )
        worker.progress.connect(self._on_progress)
        worker.decided.connect(self._on_decided)
        worker.completed.connect(self._on_completed)
        worker.failed.connect(self._on_failed)
        self._worker = worker
        worker.start()

    def _on_cancel(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self.btn_cancel.setEnabled(False)
            self.lbl_progress.setText("正在取消…（等待进行中的请求返回后保存已完成结果）")

    def _on_progress(self, done: int, total: int, label: str) -> None:
        self.progress.setRange(0, max(1, int(total)))
        self.progress.setValue(int(done))
        self.lbl_progress.setText(f"进度 {done}/{total}：{label}")

    def _on_decided(self, obs_id: str, verdict: str, confidence: int) -> None:
        if verdict == "error":
            self._counts["errors"] += 1
            return
        action = decide_action(verdict, confidence, self._threshold, self._auto_confirm, self._auto_reject)
        if action is None:
            self._counts["kept"] += 1
            return
        status = STATUS_CONFIRMED if action == "confirmed" else STATUS_REJECTED
        if not self.window._apply_vlm_status(obs_id, status, verdict, confidence, self._model_name):
            self._counts["errors"] += 1
            return
        self._counts["confirmed" if action == "confirmed" else "rejected"] += 1
        self._pending_save += 1
        if self._pending_save >= _SAVE_EVERY:
            self._pending_save = 0
            self.window._save_project()

    def _finish(self, summary: str) -> None:
        self.window._set_ai_busy(False)
        if self.window.project is not None:
            if self._snapshot is not None and self._snapshot.get("revision") != self.window.project.data.get("revision"):
                self.window._commit_undo(self._snapshot, "VLM 预审")
            self.window._save_project()
            self.window._reload_view(keep_selection=True)
            self.window._refresh_action_buttons()
        self._snapshot = None
        self.lbl_summary.setText(summary)
        self.lbl_progress.setText("完成")
        self._set_running(False)

    def _on_completed(self, counts: dict) -> None:
        c = self._counts
        total = int(counts.get("total", 0))
        summary = (
            f"预审完成：共 {total} 个；自动确认 {c['confirmed']} · 自动弃用 {c['rejected']} · "
            f"留待人工 {c['kept']} · 失败 {c['errors']}"
        )
        if counts.get("cancelled"):
            summary = "已取消（已完成部分已保存）：" + summary.split("：", 1)[1]
        self._finish(summary)

    def _on_failed(self, message: str) -> None:
        self._finish(f"预审失败：{message}")

    # ---------- closing ----------
    def reject(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._on_cancel()
            return
        super().reject()

    def closeEvent(self, event) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._on_cancel()
            event.ignore()
            return
        super().closeEvent(event)
