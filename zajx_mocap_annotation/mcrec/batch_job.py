# -*- coding: utf-8 -*-
"""Sequential batch AI pre-annotation job (one in-flight model request)."""
from __future__ import annotations

import os
import time
from typing import Optional

from PySide6.QtCore import QObject, Signal

from .prelabel import (
    apply_locateanything_result,
    apply_rtmo_result,
    apply_sapiens2_result,
    apply_yolo_detect_result,
    apply_yolo_pose_result,
    prepare_rtmo_snapshot,
    prepare_sapiens2_request,
)
from .project import OverlayProject, items_for_camera
from .session import MCRecSession

SAVE_EVERY = 10
TASK_LABELS = {
    "sapiens2": "Sapiens2",
    "rtmo": "RTMO",
    "rtmpose": "RTMPose",
    "rtmw": "RTMW",
    "yolo_pose": "YOLO 姿态",
    "yolo_detect": "YOLO 检测",
    "locateanything": "LocateAnything3B",
}


class BatchPrelabelJob(QObject):
    """Runs Sapiens2 / LocateAnything on selected frames and cameras sequentially.

    Only one request is sent to ``model_service`` at a time, so progress is
    accurate and cancelling stops quickly. The overlay is saved periodically,
    at completion, and the caller saves partial work on cancel/failure.
    """

    progress = Signal(int, int, str)
    finished = Signal(object)
    failed = Signal(str)
    dataChanged = Signal(int, int)

    def __init__(self, session: MCRecSession, project: OverlayProject, model_service, options: dict, parent=None):
        super().__init__(parent)
        self.session = session
        self.project = project
        self.model_service = model_service
        self.options = dict(options)
        self.start_frame = int(options["start_frame"])
        self.end_frame = int(options["end_frame"])
        self.frame_step = max(1, int(options.get("frame_step", 1)))
        self.cameras = [int(c) for c in options["cameras"]]
        self.run_sapiens2 = bool(options.get("run_sapiens2", False))
        self.run_rtmo = bool(options.get("run_rtmo", False))
        self.run_rtmpose = bool(options.get("run_rtmpose", False))
        self.run_rtmw = bool(options.get("run_rtmw", False))
        self.run_locate = bool(options.get("run_locate", False))
        self.run_yolo_detect = bool(options.get("run_yolo_detect", False))
        self.run_yolo_pose = bool(options.get("run_yolo_pose", False))
        self.resume = bool(options.get("resume", False))
        self.categories = list(options.get("categories") or [])

        if self.start_frame > self.end_frame or self.start_frame < 0 or self.end_frame >= session.total_frames:
            raise ValueError("帧范围无效")
        if not self.cameras:
            raise ValueError("未选择相机")
        if not any(
            (
                self.run_sapiens2,
                self.run_rtmo,
                self.run_rtmpose,
                self.run_rtmw,
                self.run_locate,
                self.run_yolo_detect,
                self.run_yolo_pose,
            )
        ):
            raise ValueError("未选择要运行的模型")
        if self.run_locate and not self.categories:
            raise ValueError("LocateAnything3B 查询类别为空")

        # Group tasks by provider so each model is loaded at most once per batch.
        frame_indices = list(range(self.start_frame, self.end_frame + 1, self.frame_step))
        self.tasks: list[tuple[str, int, int]] = []
        provider_order = [
            (self.run_sapiens2, "sapiens2"),
            (self.run_rtmo, "rtmo"),
            (self.run_rtmpose, "rtmpose"),
            (self.run_rtmw, "rtmw"),
            (self.run_yolo_pose, "yolo_pose"),
            (self.run_yolo_detect, "yolo_detect"),
            (self.run_locate, "locateanything"),
        ]
        for enabled, provider in provider_order:
            if not enabled:
                continue
            for frame_index in frame_indices:
                for cam_id in self.cameras:
                    self.tasks.append((provider, frame_index, cam_id))

        self.resumed_skipped = 0
        if self.resume:
            remaining: list[tuple[str, int, int]] = []
            for provider, frame_index, cam_id in self.tasks:
                key = OverlayProject.batch_task_key(frame_index, cam_id)
                if key in project.batch_done_keys(provider):
                    self.resumed_skipped += 1
                else:
                    remaining.append((provider, frame_index, cam_id))
            self.tasks = remaining

        self.total_tasks = len(self.tasks)
        self.completed = 0
        self._task_index = 0
        self._current: Optional[dict] = None
        self._active = False
        self._since_save = 0
        self.started_at = 0.0
        self.sapiens_applied = 0
        self.sapiens_skipped = 0
        self.rtmo_updated = 0
        self.rtmo_added = 0
        self.rtmo_removed = 0
        self.rtmo_skipped = 0
        self.rtmpose_applied = 0
        self.rtmpose_skipped = 0
        self.rtmw_applied = 0
        self.rtmw_skipped = 0
        self.skipped_no_target = 0
        self.skipped_missing_image = 0
        self.locate_requests_ok = 0
        self.locate_added = 0
        self.locate_removed = 0
        self.yolo_detect_added = 0
        self.yolo_detect_removed = 0
        self.yolo_pose_added = 0
        self.yolo_pose_removed = 0
        self.yolo_pose_skipped = 0
        self.failed_tasks = 0

    # ---------- lifecycle ----------
    def start(self) -> None:
        if self._active:
            return
        self._active = True
        self.started_at = time.time()
        self._emit_progress("开始批量预标注...")
        self._advance()

    def cancel(self) -> None:
        self._active = False
        self._current = None

    def is_active(self) -> bool:
        return self._active

    # ---------- scheduling ----------
    def _advance(self) -> None:
        while self._active and self._task_index < len(self.tasks):
            provider, frame_index, cam_id = self.tasks[self._task_index]
            self._task_index += 1
            # Skip tasks whose frame image does not exist.
            image_path = self.session.image_path(cam_id, frame_index)
            if not os.path.isfile(image_path):
                self.skipped_missing_image += 1
                self._mark_done(frame_index, cam_id, provider, "")
                continue

            frame = self.session.load_frame(frame_index)
            if provider in ("sapiens2", "rtmpose", "rtmw"):
                items = items_for_camera(frame, cam_id, self.project)
                instances, snapshot = prepare_sapiens2_request(items, self.project)
                if not instances:
                    self.skipped_no_target += 1
                    self._mark_done(frame_index, cam_id, provider, "（无待确认骨架，跳过）")
                    continue
                payload = {"image_path": image_path, "instances": instances}
                current = {
                    "provider": provider,
                    "frame_index": frame_index,
                    "cam_id": cam_id,
                    "snapshot": snapshot,
                }
            elif provider == "rtmo":
                items = items_for_camera(frame, cam_id, self.project)
                payload = {"image_path": image_path}
                current = {
                    "provider": provider,
                    "frame_index": frame_index,
                    "cam_id": cam_id,
                    "snapshot": prepare_rtmo_snapshot(items, self.project),
                }
            elif provider in ("yolo_detect", "yolo_pose"):
                payload = {"image_path": image_path}
                current = {"provider": provider, "frame_index": frame_index, "cam_id": cam_id}
            else:
                payload = {"image_path": image_path, "categories": self.categories}
                current = {"provider": provider, "frame_index": frame_index, "cam_id": cam_id}

            self._current = current
            label = TASK_LABELS.get(provider, provider)
            rtm_total = self.rtmo_updated + self.rtmo_added + self.rtmpose_applied + self.rtmw_applied
            self.progress.emit(
                self.completed,
                self.total_tasks,
                f"正在处理 帧 {frame_index} cam {cam_id} · {label}（{self.completed + 1}/{self.total_tasks}）\n"
                f"累计：Sapiens2 更新 {self.sapiens_applied} 骨架 · RTM 更新/新增 {rtm_total} 骨架 · "
                f"YOLO 添加 {self.yolo_pose_added} 骨架/{self.yolo_detect_added} 物体 · LocateAnything 添加 {self.locate_added} 物体",
            )
            try:
                self.model_service.request(provider, payload, self._on_request_ok, self._on_request_error)
            except Exception as exc:
                self._fail(str(exc))
                return
            return  # wait for exactly one response before scheduling the next task

        if self._active:
            self._finish_success()

    def _mark_done(self, frame_index: int, cam_id: int, provider: str, note: str) -> None:
        self.completed += 1
        label = TASK_LABELS.get(provider, provider)
        rtm_total = self.rtmo_updated + self.rtmo_added + self.rtmpose_applied + self.rtmw_applied
        message = (
            f"已完成 帧 {frame_index} cam {cam_id} · {label}{note}（{self.completed}/{self.total_tasks}）\n"
            f"累计：Sapiens2 更新 {self.sapiens_applied} 骨架 · RTM 更新/新增 {rtm_total} 骨架 · "
            f"YOLO 添加 {self.yolo_pose_added} 骨架/{self.yolo_detect_added} 物体 · LocateAnything 添加 {self.locate_added} 物体"
        )
        self._emit_progress(message)
        self._maybe_save()

    def _emit_progress(self, message: str) -> None:
        self.progress.emit(self.completed, self.total_tasks, message)

    # ---------- request callbacks ----------
    def _on_request_ok(self, result) -> None:
        if not self._active or self._current is None:
            return
        current = self._current
        self._current = None
        provider = current["provider"]
        frame_index = current["frame_index"]
        cam_id = current["cam_id"]
        changed = False
        try:
            if provider == "sapiens2":
                applied, skipped = apply_sapiens2_result(self.project, current["snapshot"], result)
                self.sapiens_applied += applied
                self.sapiens_skipped += skipped
                changed = applied > 0
                note = ""
                if skipped and not applied:
                    note = "（目标已确认/已弃用，跳过）"
            elif provider in ("rtmpose", "rtmw"):
                applied, skipped = apply_sapiens2_result(self.project, current["snapshot"], result, source=provider)
                if provider == "rtmpose":
                    self.rtmpose_applied += applied
                    self.rtmpose_skipped += skipped
                else:
                    self.rtmw_applied += applied
                    self.rtmw_skipped += skipped
                changed = applied > 0
                note = ""
                if skipped and not applied:
                    note = "（目标已确认/已弃用，跳过）"
            elif provider == "rtmo":
                updated, added, removed, skipped = apply_rtmo_result(
                    self.project, current["snapshot"], result, frame_index, cam_id
                )
                self.rtmo_updated += updated
                self.rtmo_added += added
                self.rtmo_removed += removed
                self.rtmo_skipped += skipped
                changed = updated > 0 or added > 0 or removed > 0
                note = f"（重标 {updated}，新增 {added}" + (f"，替换 {removed} 个旧建议" if removed else "") + "）"
            elif provider == "yolo_detect":
                added, removed = apply_yolo_detect_result(self.project, result, frame_index, cam_id)
                self.yolo_detect_added += added
                self.yolo_detect_removed += removed
                changed = added > 0 or removed > 0
                note = f"（+{added} 物体" + (f"，替换 {removed} 个旧建议" if removed else "") + "）"
            elif provider == "yolo_pose":
                added, removed, pose_skipped = apply_yolo_pose_result(self.project, result, frame_index, cam_id)
                self.yolo_pose_added += added
                self.yolo_pose_removed += removed
                self.yolo_pose_skipped += pose_skipped
                changed = added > 0 or removed > 0
                note = f"（+{added} 骨架" + (f"，替换 {removed} 个旧建议" if removed else "") + "）"
            else:
                added, removed = apply_locateanything_result(
                    self.project, result, frame_index, cam_id, self.categories
                )
                self.locate_requests_ok += 1
                self.locate_added += added
                self.locate_removed += removed
                changed = added > 0 or removed > 0
                note = f"（+{added} 物体" + (f"，替换 {removed} 个旧建议" if removed else "") + "）"
        except Exception as exc:
            self._fail(f"处理帧 {frame_index} cam {cam_id} 的 {TASK_LABELS.get(provider, provider)} 结果失败: {exc}")
            return
        # Mark the model task complete only after a successful inference result,
        # so resume skips it next time even when the model returned zero targets.
        self.project.mark_batch_done(provider, frame_index, cam_id)
        self._mark_done(frame_index, cam_id, provider, note)
        if changed:
            self.dataChanged.emit(frame_index, cam_id)
        self._advance()

    def _on_request_error(self, message: str) -> None:
        if not self._active or self._current is None:
            return
        current = self._current
        self._current = None
        label = TASK_LABELS.get(current["provider"], current["provider"])
        self._fail(
            f"帧 {current['frame_index']} cam {current['cam_id']} 的 {label} 推理失败:\n{message}"
        )

    # ---------- save / finish / fail ----------
    def _maybe_save(self, force: bool = False) -> None:
        self._since_save += 1
        if force or self._since_save >= SAVE_EVERY:
            self.project.save()
            self._since_save = 0

    def summary(self) -> dict:
        return {
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "frame_step": self.frame_step,
            "cameras": list(self.cameras),
            "run_sapiens2": self.run_sapiens2,
            "run_rtmo": self.run_rtmo,
            "run_rtmpose": self.run_rtmpose,
            "run_rtmw": self.run_rtmw,
            "run_locate": self.run_locate,
            "run_yolo_detect": self.run_yolo_detect,
            "run_yolo_pose": self.run_yolo_pose,
            "resume": self.resume,
            "resumed_skipped": self.resumed_skipped,
            "total_tasks": self.total_tasks,
            "completed": self.completed,
            "sapiens_applied": self.sapiens_applied,
            "sapiens_skipped": self.sapiens_skipped,
            "rtmo_updated": self.rtmo_updated,
            "rtmo_added": self.rtmo_added,
            "rtmo_removed": self.rtmo_removed,
            "rtmo_skipped": self.rtmo_skipped,
            "rtmpose_applied": self.rtmpose_applied,
            "rtmpose_skipped": self.rtmpose_skipped,
            "rtmw_applied": self.rtmw_applied,
            "rtmw_skipped": self.rtmw_skipped,
            "skipped_no_target": self.skipped_no_target,
            "skipped_missing_image": self.skipped_missing_image,
            "locate_requests_ok": self.locate_requests_ok,
            "locate_added": self.locate_added,
            "locate_removed": self.locate_removed,
            "yolo_detect_added": self.yolo_detect_added,
            "yolo_detect_removed": self.yolo_detect_removed,
            "yolo_pose_added": self.yolo_pose_added,
            "yolo_pose_removed": self.yolo_pose_removed,
            "yolo_pose_skipped": self.yolo_pose_skipped,
            "elapsed_seconds": round(time.time() - self.started_at, 1) if self.started_at else 0.0,
        }

    def _finish_success(self) -> None:
        self._active = False
        self._current = None
        try:
            self.project.save()
        except Exception as exc:
            self.failed.emit(f"保存校对项目失败: {exc}")
            return
        self._emit_progress("批量预标注完成")
        self.finished.emit(self.summary())

    def _fail(self, message: str) -> None:
        self._active = False
        self._current = None
        self.failed_tasks += 1
        try:
            self.project.save()
        except Exception:
            pass
        self.failed.emit(message)
