# -*- coding: utf-8 -*-
"""One-click VLM pre-review dialog: classify pending object boxes with the LAN VLM.

The review job is owned by the main window (``window.start_vlm_review``), not by
this dialog: closing the dialog only hides it and the batch keeps running in the
background, so manual review / other work can continue. Reopening the dialog
shows live progress and allows cancelling. Items that stay pending (uncertain,
low confidence, request failure) are remembered in overlay ``vlm_seen`` so a
later resumed run skips them unless "重新预审" is checked.
"""
from __future__ import annotations

import concurrent.futures as cf
import threading
from typing import Optional

from PySide6.QtCore import QThread, Signal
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
)

from .project import (
    KIND_OBJECT,
    STATUS_PENDING,
    OverlayProject,
    items_for_camera,
)
from .providers.vlm_client import classify_box
from .session import MCRecSession


def collect_pending_objects(
    session: MCRecSession,
    project: OverlayProject,
    frame_index: Optional[int] = None,
    cam_id: Optional[int] = None,
    skip_seen: bool = False,
) -> list[dict]:
    """Pending object boxes (source detections and extras) for a whole session or one view.

    ``skip_seen`` skips boxes recorded in overlay ``vlm_seen`` (kept pending by an
    earlier VLM run), so a paused/restarted pre-review continues instead of
    re-requesting everything.
    """
    if frame_index is not None:
        frames = [int(frame_index)]
    else:
        frames = range(int(session.total_frames))
    cams = [int(cam_id)] if cam_id is not None else list(session.cameras)
    seen = project.data.get("vlm_seen") if isinstance(project, OverlayProject) else None
    if not isinstance(seen, dict):
        seen = {}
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
                if skip_seen and item.id in seen:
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
            from .providers.vlm_client import resolve_max_tokens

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
    """Non-modal progress/options view over the main window's background VLM job."""

    def __init__(self, window, parent=None):
        super().__init__(parent or window)
        self.window = window
        self.setWindowTitle("VLM 预审")
        self.setMinimumWidth(680)
        self._all_pending: list[dict] = []
        self._view_pending: list[dict] = []
        self._seen: dict = {}

        root = QVBoxLayout(self)
        root.setSpacing(8)

        settings = window.model_settings
        model = str(getattr(settings, "vlm_model", "") or "")
        base = str(getattr(settings, "vlm_base_url", "") or "")
        concurrency = int(getattr(settings, "vlm_concurrency", 1) or 1)
        timeout = float(getattr(settings, "vlm_timeout", 60.0) or 60.0)
        lbl_model = QLabel(
            f"模型：{model or '（未配置）'} · 服务：{base or '（未配置）'} · 并发 {concurrency} · 超时 {timeout:g}s",
            wordWrap=True,
        )
        root.addWidget(lbl_model)

        self.lbl_count = QLabel("", wordWrap=True)
        root.addWidget(self.lbl_count)

        scope_row = QHBoxLayout()
        self.radio_all = QRadioButton("全部帧（所有相机）")
        self.radio_view = QRadioButton("当前帧当前相机")
        self.radio_all.setChecked(True)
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
        threshold_row.addWidget(QLabel("置信度阈值（低于阈值、uncertain 或失败保持待确认，留给人工连续校对）："))
        self.spin_threshold = QSpinBox()
        self.spin_threshold.setRange(50, 100)
        self.spin_threshold.setValue(80)
        self.spin_threshold.setFixedWidth(70)
        threshold_row.addWidget(self.spin_threshold)
        threshold_row.addStretch(1)
        root.addLayout(threshold_row)

        self.chk_rescan = QCheckBox("重新预审此前已留待人工的框（忽略上次已审记录，会重新请求）")
        self.chk_rescan.setChecked(False)
        self.chk_rescan.toggled.connect(lambda _checked: self.refresh_counts())
        root.addWidget(self.chk_rescan)

        hint = QLabel(
            "预审在后台运行：关闭本窗口不影响进度，可继续人工校对和其他操作；主界面「VLM 预审」按钮显示进度，可随时重新打开查看或取消。\n"
            "只处理待确认物体框；请求失败/超时不改状态。每 25 项自动存盘；结束/取消后整批可 Ctrl+Z 撤销。",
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
        self.btn_close.setToolTip("关闭窗口不会中断预审，任务继续在后台运行")
        self.btn_close.clicked.connect(self.close)
        btn_row.addWidget(self.btn_start)
        btn_row.addWidget(self.btn_cancel)
        btn_row.addWidget(self.btn_close)
        root.addLayout(btn_row)

        self.refresh_counts()
        self.sync_from_window()

    # ---------- scope / counts ----------
    def _filtered(self, items: list[dict]) -> list[dict]:
        if self.chk_rescan.isChecked():
            return list(items)
        return [it for it in items if it["id"] not in self._seen]

    def refresh_counts(self) -> None:
        session, project = self.window.session, self.window.project
        if session is None or project is None:
            self._all_pending, self._view_pending, self._seen = [], [], {}
        else:
            self._all_pending = collect_pending_objects(session, project)
            self._view_pending = collect_pending_objects(session, project, self.window.frame_index, self.window.cam_id)
            seen = project.data.get("vlm_seen")
            self._seen = seen if isinstance(seen, dict) else {}
        all_sel = self._filtered(self._all_pending)
        view_sel = self._filtered(self._view_pending)
        self.radio_all.setText(f"全部帧（所有相机）：{len(all_sel)} 个")
        self.radio_view.setText(f"当前帧当前相机：{len(view_sel)} 个")
        if not view_sel:
            self.radio_view.setEnabled(False)
            if self.radio_view.isChecked():
                self.radio_all.setChecked(True)
        else:
            self.radio_view.setEnabled(True)
        seen_count = sum(1 for it in self._all_pending if it["id"] in self._seen)
        text = (
            f"待确认物体框：本会话 {len(all_sel)} 个；当前视图（帧 {self.window.frame_index} · cam {self.window.cam_id}）"
            f"{len(view_sel)} 个"
        )
        if seen_count:
            text += f"；其中已预审留待人工 {seen_count} 个（默认跳过，勾选下方可重新预审）"
        self.lbl_count.setText(text)

    def _selected_items(self) -> list[dict]:
        base = self._view_pending if self.radio_view.isChecked() else self._all_pending
        return self._filtered(base)

    # ---------- background job sync ----------
    def _job_active(self) -> bool:
        job = getattr(self.window, "_vlm_job", None)
        return bool(job and job.get("active"))

    def sync_from_window(self) -> None:
        running = self._job_active()
        job = getattr(self.window, "_vlm_job", None)
        for widget in (self.radio_all, self.radio_view, self.chk_confirm, self.chk_reject, self.spin_threshold, self.chk_rescan):
            widget.setEnabled(not running)
        if running:
            self.radio_view.setEnabled(False)
        else:
            self.refresh_radio_enabled()
        self.btn_start.setEnabled(not running and bool(self._selected_items()))
        self.btn_cancel.setEnabled(running and not bool(job and job.get("cancelling")))
        self.btn_close.setEnabled(True)
        if job:
            total = int(job.get("total") or 0)
            done = int(job.get("done") or 0)
            self.progress.setRange(0, max(1, total))
            self.progress.setValue(min(done, max(1, total)))
            c = job.get("counts") or {}
            if running:
                label = str(job.get("last_label") or "")
                self.lbl_progress.setText(
                    "正在取消…（等待进行中的请求返回后保存已完成结果）"
                    if job.get("cancelling")
                    else f"后台运行中：{done}/{total} · 当前：{label}"
                )
                self.lbl_summary.setText(
                    f"已处理结果：确认 {c.get('confirmed', 0)} · 弃用 {c.get('rejected', 0)} · "
                    f"留待人工 {c.get('kept', 0)} · 失败 {c.get('errors', 0)}"
                )
            else:
                self.lbl_progress.setText("完成")
                self.lbl_summary.setText(str(job.get("summary") or ""))
        else:
            self.progress.setRange(0, 1)
            self.progress.setValue(0)
            self.lbl_progress.setText("就绪")
            self.lbl_summary.setText("")

    def refresh_radio_enabled(self) -> None:
        view_sel = self._filtered(self._view_pending)
        self.radio_view.setEnabled(bool(view_sel))
        if not view_sel and self.radio_view.isChecked():
            self.radio_all.setChecked(True)

    def on_job_finished(self) -> None:
        if not self._job_active():
            self.refresh_counts()
        self.sync_from_window()

    # ---------- actions ----------
    def _on_start(self) -> None:
        if self._job_active():
            return
        window = self.window
        if getattr(window, "_ai_busy", False) or getattr(window, "_export_active", False):
            QMessageBox.information(self, "VLM 预审", "当前有其他 AI/导出任务在运行，请稍后再开始 VLM 预审。")
            return
        batch = getattr(window, "_batch_job", None)
        if batch is not None and batch.is_active():
            QMessageBox.information(self, "VLM 预审", "批量预标注运行中，请完成或取消后再开始 VLM 预审。")
            return
        export_worker = getattr(window, "_export_worker", None)
        if export_worker is not None and export_worker.isRunning():
            QMessageBox.information(self, "VLM 预审", "当前有导出任务在运行，请稍候。")
            return
        settings = window.model_settings
        base = str(getattr(settings, "vlm_base_url", "") or "").strip()
        model = str(getattr(settings, "vlm_model", "") or "").strip()
        if not base or not model:
            QMessageBox.warning(self, "VLM 预审", "请先在「模型配置」中填写 VLM 服务地址和模型名，并点“测试连通”确认可用。")
            return
        items = self._selected_items()
        if not items:
            QMessageBox.information(self, "VLM 预审", "所选范围内没有待确认的物体框（或都已被上次预审留待人工；可勾选“重新预审”）。")
            return
        self.refresh_counts()
        items = self._selected_items()
        if not items:
            QMessageBox.information(self, "VLM 预审", "所选范围内没有待确认的物体框。")
            return
        auto_confirm = bool(self.chk_confirm.isChecked())
        auto_reject = bool(self.chk_reject.isChecked())
        if not auto_confirm and not auto_reject:
            QMessageBox.information(self, "VLM 预审", "请至少勾选“自动确认”或“自动弃用”之一。")
            return
        options = {
            "threshold": int(self.spin_threshold.value()),
            "auto_confirm": auto_confirm,
            "auto_reject": auto_reject,
        }
        if not window.start_vlm_review(options, items):
            QMessageBox.information(self, "VLM 预审", "无法启动预审（可能已有预审在运行）。")
            return
        self.sync_from_window()

    def _on_cancel(self) -> None:
        self.window.cancel_vlm_review()
        self.sync_from_window()
