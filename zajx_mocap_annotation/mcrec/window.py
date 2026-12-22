# -*- coding: utf-8 -*-
"""MCRec multi-camera review window.

Workflow: open a read-only MCRec session, review existing skeleton/object
prelabels frame by frame, make light corrections on the canvas, mark results
confirmed or rejected. Corrections are saved to an overlay project file.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
from datetime import datetime
from typing import Optional

from PySide6.QtCore import QSettings, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QImage, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from .branding import app_icon, logo_pixmap
from .batch_dialog import BatchPrelabelDialog
from .batch_job import BatchPrelabelJob
from .canvas import FrameCanvas
from .dtw_dialog import DtwDialog
from .export_registry import record_export
from .export_yolo import ExportResult, export_yolo_dataset
from .navigation import (
    camera_has_data,
    extras_for_frame,
    find_first_data_frame,
    find_first_pending_view,
    find_next_data_frame,
    find_next_pending_view,
    find_prev_data_frame,
    first_camera_with_data,
    frame_has_raw_data,
)
from .gpu import check_vram_before_load, check_vram_for_providers
from .similar_boxes import find_similar_objects
from .locate_dialog import LocateAnythingDialog, parse_query_categories
from .providers.vlm_client import decide_action
from .vlm_dialog import VlmReviewDialog, VlmReviewWorker
from .train_dialog import TrainYoloDialog
from .prelabel import (
    apply_locateanything_result,
    apply_rtmo_result,
    apply_sapiens2_result,
    apply_yolo_detect_result,
    apply_yolo_pose_result,
    categories_from_text,
    prepare_rtmo_snapshot,
    prepare_sapiens2_request,
)
from .providers.model_config import load_model_settings, save_model_settings
from .providers.process_client import ModelService
from .runtime_dialog import ModelConfigDialog
from .runtime_manager import RuntimeManager, default_data_dir
from .runtime_tasks import RuntimeTaskController
from .sources import (
    CONFIRMED_COLOR,
    REJECTED_COLOR,
    SOURCE_META,
    SOURCE_ORDER,
    normalize_source,
    source_color_hex,
    source_label,
    source_swatch_icon,
)
from .project import (
    KIND_OBJECT,
    KIND_SKELETON,
    STATUS_CONFIRMED,
    STATUS_LABELS,
    STATUS_PENDING,
    STATUS_REJECTED,
    OverlayProject,
    ProjectFormatError,
    ReviewItem,
    frame_status_counts,
    items_for_camera,
    pad_keypoints,
    session_info,
)
from .session import MCRecFormatError, MCRecSession, default_project_path
from .skeletons import SkeletonSchema, default_user_skeleton_dir, load_schema_file, load_schemas

_WINDOW_QSS = """
QMainWindow, QWidget#mcrecRoot { background: #0b1220; color: #e2e8f0; }
QLabel { color: #cbd5e1; }
QLabel#mcrecTitle { color: #f8fafc; font-size: 14px; font-weight: 600; }
QLabel#mcrecPanelTitle { color: #f1f5f9; font-weight: 600; }
QPushButton {
    background: #1e293b; color: #e2e8f0; border: 1px solid #334155;
    border-radius: 6px; padding: 5px 10px;
}
QPushButton:hover { background: #273449; }
QPushButton:pressed { background: #0f172a; }
QPushButton:checked { background: #0e7490; border-color: #22d3ee; color: #ffffff; }
QPushButton:disabled { color: #64748b; border-color: #1e293b; background: #111827; }
QPushButton#mcrecPrimary { background: #15803d; border-color: #22c55e; color: #ffffff; font-weight: 600; }
QPushButton#mcrecPrimary:hover { background: #16a34a; }
QPushButton#mcrecDanger { background: #7f1d1d; border-color: #ef4444; color: #ffffff; }
QPushButton#mcrecDanger:hover { background: #991b1b; }
QPushButton#mcrecCamBtn { padding: 4px 8px; font-size: 11px; min-width: 68px; }
QToolButton {
    background: #1e293b; color: #e2e8f0; border: 1px solid #334155;
    border-radius: 6px; padding: 5px 10px;
}
QToolButton:hover { background: #273449; }
QToolButton:disabled { color: #64748b; border-color: #1e293b; background: #111827; }
QToolButton::menu-indicator { image: none; width: 0px; }
QMenu { background: #111827; color: #e2e8f0; border: 1px solid #334155; padding: 4px; }
QMenu::item { padding: 6px 16px; border-radius: 4px; }
QMenu::item:selected { background: #155e75; }
QMenu::item:disabled { color: #64748b; }
QListWidget {
    background: #111827; color: #e2e8f0; border: 1px solid #334155;
    border-radius: 6px; outline: none; padding: 3px;
}
QListWidget::item { padding: 5px 4px; border-radius: 4px; }
QListWidget::item:selected { background: #155e75; color: #ffffff; }
QListWidget::item:hover { background: #1e293b; }
QComboBox, QSpinBox {
    background: #111827; color: #e2e8f0; border: 1px solid #334155;
    border-radius: 6px; padding: 4px 6px;
}
QComboBox QAbstractItemView { background: #111827; color: #e2e8f0; selection-background-color: #155e75; }
QCheckBox { color: #cbd5e1; spacing: 5px; }
QStatusBar { background: #0b1220; color: #94a3b8; }
QFrame#mcrecSeparator { background: #334155; max-width: 1px; min-width: 1px; }
QFrame#mcrecAiGroup { background: #0f172a; border: 1px solid #243247; border-radius: 6px; }
QLabel#mcrecPoseGroupLabel { color: #67e8f9; font-weight: 600; }
QLabel#mcrecObjectGroupLabel { color: #fbbf24; font-weight: 600; }
QFrame#mcrecToolStrip { background: #0f172a; border: 1px solid #243247; border-radius: 6px; }
QPushButton#mcrecToolBtn { padding: 4px 2px; font-size: 11px; text-align: center; }
QPushButton#mcrecToolBtn:checked { background: #0e7490; border-color: #22d3ee; color: #ffffff; font-weight: 600; }
QPushButton#mcrecToolBtn:disabled { color: #475569; border-color: #1e293b; background: #0f172a; }
QLabel#mcrecZoomLabel { color: #94a3b8; font-size: 11px; padding: 0 4px; }
"""


class _YoloExportWorker(QThread):
    progress = Signal(int, int, str)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        session_dir: str,
        project_path: str,
        out_dir: str,
        task: str,
        schema: Optional[SkeletonSchema],
        overwrite: bool,
        val_ratio: float = 0.2,
        visible_threshold: float = 0.5,
        parent=None,
    ):
        super().__init__(parent)
        self.session_dir = session_dir
        self.project_path = project_path
        self.out_dir = out_dir
        self.task = task
        self.schema = schema
        self.overwrite = overwrite
        self.val_ratio = val_ratio
        self.visible_threshold = visible_threshold

    def run(self) -> None:
        try:
            session = MCRecSession(self.session_dir)
            project = OverlayProject(self.project_path)
            result = export_yolo_dataset(
                session,
                project,
                self.out_dir,
                self.task,
                schema=self.schema,
                val_ratio=self.val_ratio,
                visible_threshold=self.visible_threshold,
                overwrite=self.overwrite,
                progress_cb=lambda done, total, msg: self.progress.emit(int(done), int(total), str(msg)),
            )
            self.succeeded.emit(result)
        except Exception as exc:  # thread boundary: surface any failure in the UI
            self.failed.emit(str(exc))


class McrecReviewWindow(QMainWindow):
    def __init__(self, session_dir: Optional[str] = None, project_path: Optional[str] = None, parent=None):
        super().__init__(parent)
        self.session: Optional[MCRecSession] = None
        self.project: Optional[OverlayProject] = None
        self.schemas: dict[str, SkeletonSchema] = {}
        self.schema: Optional[SkeletonSchema] = None
        self.frame_index = 0
        self.cam_id: Optional[int] = None
        self.items: list[ReviewItem] = []
        self.selected_id: Optional[str] = None
        self._cam_buttons: dict[int, QPushButton] = {}
        self._syncing = False
        self._last_dir = ""
        self._last_saved_text = ""
        self._export_worker: Optional[_YoloExportWorker] = None
        self._export_dialog: Optional[QProgressDialog] = None
        self._export_active = False
        self._ai_busy = False
        self._batch_job: Optional[BatchPrelabelJob] = None
        self._batch_dialog: Optional[QProgressDialog] = None
        self.model_settings = load_model_settings()
        self.model_service = ModelService(lambda: self.model_settings, parent=self)
        self.runtime_manager = RuntimeManager(default_data_dir())
        try:
            self.runtime_manager.cleanup_stale()
        except Exception:
            pass
        self.runtime_tasks = RuntimeTaskController(
            self.runtime_manager,
            lambda: self.model_settings,
            self._apply_runtime_settings,
            parent=self,
        )
        self._hidden_sources: set[str] = set()
        self._undo_stack: list[dict] = []
        self._redo_stack: list[dict] = []
        self._history_limit = 50
        self._batch_undo_snapshot: Optional[dict] = None
        self._tool_buttons: dict[str, QPushButton] = {}
        self._vlm_worker: Optional[VlmReviewWorker] = None
        self._vlm_job: Optional[dict] = None
        self._vlm_undo_snapshot: Optional[dict] = None
        self._vlm_dialog: Optional[VlmReviewDialog] = None
        self._vlm_view_dirty = False
        self._vlm_refresh_timer = QTimer(self)
        self._vlm_refresh_timer.setSingleShot(True)
        self._vlm_refresh_timer.timeout.connect(self._on_vlm_refresh_timer)
        self._train_dialog: Optional[TrainYoloDialog] = None

        self.setWindowTitle("ZAJX Mocap Annotation 动捕标注平台")
        icon = app_icon()
        if not icon.isNull():
            self.setWindowIcon(icon)
        self.resize(1440, 900)
        self._build_ui()
        self._connect_signals()
        self._shortcuts()
        self.setStyleSheet(_WINDOW_QSS)
        self.model_service.statusChanged.connect(self._on_model_status)
        self.runtime_tasks.progress.connect(self._on_runtime_task_progress)
        self.runtime_tasks.busyChanged.connect(self._on_runtime_busy_changed)
        self.runtime_tasks.succeeded.connect(self._on_runtime_task_succeeded)
        self.runtime_tasks.failed.connect(self._on_runtime_task_failed)
        self._load_source_visibility()
        self._refresh_action_buttons()

        settings = QSettings("ZAJX", "MocapAnnotation")
        self._last_dir = str(settings.value("mcrec/last_dir", "") or "")
        if session_dir:
            self.open_session(session_dir, project_path)

    # ---------- UI construction ----------
    def _build_ui(self) -> None:
        root = QWidget(objectName="mcrecRoot")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(10, 8, 10, 4)
        outer.setSpacing(7)

        # Row 1: session
        row1 = QHBoxLayout()
        row1.setSpacing(8)
        self.lblLogo = QLabel()
        header_pixmap = logo_pixmap(24)
        if not header_pixmap.isNull():
            self.lblLogo.setPixmap(header_pixmap)
            self.lblLogo.setFixedSize(24, 24)
            self.lblLogo.setToolTip("ZAJX Mocap Annotation 动捕标注平台")
            row1.addWidget(self.lblLogo)
        self.btnOpen = QPushButton("打开 MCRec 会话")
        self.btnOpen.setToolTip("选择包含 recording_meta.json 的 MCRec_* 录制目录（只读）")
        self.lblSession = QLabel("未打开会话")
        self.lblSession.setObjectName("mcrecTitle")
        self.lblSession.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.btnModelConfig = QPushButton("模型配置")
        self.btnModelConfig.setToolTip("下载/安装/卸载模型，或为每个模型选择本地权重（运行环境自动管理，无需手动配置）")
        self.btnExportDetect = QPushButton("导出 YOLO 检测")
        self.btnExportDetect.setToolTip("把已确认的物体框导出为 YOLO 检测数据集（只含“已确认”，不含待确认/已弃用）")
        self.btnExportPose = QPushButton("导出 YOLO 姿态")
        self.btnExportPose.setToolTip("把已确认的骨架导出为 YOLO 姿态数据集（按当前骨架定义，只含“已确认”）")
        self.btnDtw = QPushButton("DTW 动作识别")
        self.btnDtw.setToolTip("标注动作片段、导出骨架序列、构建 DTW 模板并做留一评估和模型包保存")
        self.btnExportDetect.setEnabled(False)
        self.btnExportPose.setEnabled(False)
        self.btnDtw.setEnabled(False)
        self.lblSave = QLabel("未保存")
        self.lblSave.setToolTip("人工校对结果保存在独立项目文件中，不写回录制目录")
        row1.addWidget(self.btnOpen)
        row1.addWidget(self.lblSession, 1)
        row1.addWidget(self.btnModelConfig)
        row1.addWidget(self.btnExportDetect)
        row1.addWidget(self.btnExportPose)
        row1.addWidget(self.btnDtw)
        row1.addWidget(self.lblSave)
        outer.addLayout(row1)

        # Row 2: navigation + cameras + schema + layers
        row2 = QHBoxLayout()
        row2.setSpacing(6)
        self.btnPrev = QPushButton("◀ 上一帧 (A)")
        self.btnPrev.setToolTip(self._shortcut_tooltip("切到上一帧图像。", "A"))
        self.spinFrame = QSpinBox()
        self.spinFrame.setRange(0, 0)
        self.spinFrame.setFixedWidth(82)
        self.lblFrameTotal = QLabel("/ 0")
        self.btnNext = QPushButton("下一帧 (D) ▶")
        self.btnNext.setToolTip(self._shortcut_tooltip("切到下一帧图像。", "D"))
        row2.addWidget(self.btnPrev)
        row2.addWidget(self.spinFrame)
        row2.addWidget(self.lblFrameTotal)
        row2.addWidget(self.btnNext)
        row2.addWidget(self._separator())

        self.camContainer = QWidget()
        self.camLayout = QHBoxLayout(self.camContainer)
        self.camLayout.setContentsMargins(0, 0, 0, 0)
        self.camLayout.setSpacing(4)
        row2.addWidget(self.camContainer)
        row2.addStretch(1)

        row2.addWidget(QLabel("骨架:"))
        self.comboSchema = QComboBox()
        self.comboSchema.setMinimumWidth(120)
        self.comboSchema.setToolTip("选择用于显示和补点的骨架定义；自定义骨架放在 runs/skeletons 或点击“导入骨架”")
        self.btnImportSchema = QPushButton("导入骨架")
        self.btnImportSchema.setToolTip("导入自定义骨架 JSON 定义（关节名称、连线、颜色）")
        row2.addWidget(self.comboSchema)
        row2.addWidget(self.btnImportSchema)

        self.chkSkeleton = QCheckBox("骨架")
        self.chkSkeleton.setChecked(True)
        self.chkObject = QCheckBox("物体")
        self.chkObject.setChecked(True)
        self.chkRejected = QCheckBox("已弃用")
        self.chkRawGhost = QCheckBox("原始对比")
        self.chkRawGhost.setChecked(True)
        self.chkRawGhost.setToolTip("开启后，被 Sapiens2/RTM 修改过的骨架会在后层用原始 MCIS 方案的颜色虚线显示修改前的原始关键点，便于与原结果对比")
        row2.addWidget(self.chkSkeleton)
        row2.addWidget(self.chkObject)
        row2.addWidget(self.chkRejected)
        row2.addWidget(self.chkRawGhost)
        outer.addLayout(row2)

        # Row 2b: jump between frames that have data in any camera
        data_row = QHBoxLayout()
        data_row.setSpacing(6)
        lbl_data = QLabel("有数据帧跳转:")
        lbl_data.setStyleSheet("color: #cbd5e1;")
        lbl_data.setToolTip("任一相机该帧有原始 MCIS 骨架/物体检测，或 overlay 中有未弃用的人工/AI 新增建议，即算“有数据”")
        self.btnFirstData = QPushButton("⏮ 首个有数据 (Home)")
        self.btnFirstData.setToolTip(self._shortcut_tooltip("跳到任一相机有数据的第一帧；若当前相机无数据自动切换到有数据的相机。", "Home"))
        self.btnPrevData = QPushButton("◀ 上一有数据 (Shift+Left)")
        self.btnPrevData.setToolTip(self._shortcut_tooltip("向前跳到最近的有数据帧。", "Shift+Left"))
        self.btnNextData = QPushButton("下一有数据 (Shift+Right) ▶")
        self.btnNextData.setToolTip(self._shortcut_tooltip("向后跳到最近的有数据帧。", "Shift+Right"))
        self.lblDataState = QLabel("当前帧：-")
        self.lblDataState.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self.btnFirstData.setEnabled(False)
        self.btnPrevData.setEnabled(False)
        self.btnNextData.setEnabled(False)
        data_row.addWidget(lbl_data)
        data_row.addWidget(self.btnFirstData)
        data_row.addWidget(self.btnPrevData)
        data_row.addWidget(self.btnNextData)
        data_row.addWidget(self.lblDataState)
        data_row.addStretch(1)
        self.btnSources = QToolButton()
        self.btnSources.setText("方案可见 ▾")
        self.btnSources.setPopupMode(QToolButton.InstantPopup)
        self.btnSources.setToolTip("勾选要显示在图像与列表中的来源/推理方案：原始 MCIS、Sapiens2、RTMO、RTMPose、RTMW、LocateAnything3B、YOLO、人工新增")
        self.source_menu = QMenu(self.btnSources)
        source_panel = QWidget(self.source_menu)
        source_layout = QVBoxLayout(source_panel)
        source_layout.setContentsMargins(8, 6, 8, 6)
        source_layout.setSpacing(4)
        source_title = QLabel("勾选可见方案")
        source_title.setStyleSheet("color: #94a3b8; font-size: 11px;")
        source_layout.addWidget(source_title)
        self._source_checks: dict[str, QCheckBox] = {}
        for source_key in SOURCE_ORDER:
            check = QCheckBox(SOURCE_META[source_key][0])
            check.setIcon(source_swatch_icon(source_key))
            check.setIconSize(QSize(12, 12))
            check.setChecked(True)
            check.toggled.connect(self._on_sources_changed)
            source_layout.addWidget(check)
            self._source_checks[source_key] = check
        source_buttons = QHBoxLayout()
        source_buttons.setSpacing(6)
        btn_show_all = QPushButton("全部显示")
        btn_show_all.clicked.connect(lambda: self._set_all_sources(True))
        btn_show_none = QPushButton("全部隐藏")
        btn_show_none.clicked.connect(lambda: self._set_all_sources(False))
        source_buttons.addWidget(btn_show_all)
        source_buttons.addWidget(btn_show_none)
        source_buttons.addStretch(1)
        source_layout.addLayout(source_buttons)
        source_action = QWidgetAction(self.source_menu)
        source_action.setDefaultWidget(source_panel)
        self.source_menu.addAction(source_action)
        self.btnSources.setMenu(self.source_menu)
        data_row.addWidget(self.btnSources)
        self.chkAutoRelease = QCheckBox("单帧后释放显存")
        auto_release_value = QSettings("ZAJX", "MocapAnnotation").value("mcrec/auto_release_model", "true")
        self.chkAutoRelease.setChecked(str(auto_release_value).lower() not in ("false", "0", "no", ""))
        self.chkAutoRelease.setToolTip(
            "单帧 AI 推理完成后自动卸载模型进程并释放显存（默认开启），避免长时间占用显存影响训练；\n"
            "取消勾选后模型会保持加载，可在需要时点击“停止模型/释放显存”。"
        )
        data_row.addWidget(self.chkAutoRelease)
        outer.addLayout(data_row)

        # Row 3: AI pre-annotation grouped into pose models vs object detection models
        ai_row = QHBoxLayout()
        ai_row.setSpacing(6)

        pose_group = QFrame(objectName="mcrecAiGroup")
        pose_layout = QHBoxLayout(pose_group)
        pose_layout.setContentsMargins(8, 4, 8, 4)
        pose_layout.setSpacing(6)
        lbl_pose = QLabel("姿态重标")
        lbl_pose.setObjectName("mcrecPoseGroupLabel")
        lbl_pose.setToolTip("姿态标注模型：重标已有待确认骨架的关键点；结果会同时显示在图像中，可随时在“方案可见”中勾选显隐")
        pose_layout.addWidget(lbl_pose)
        self.btnSapiens = QPushButton("Sapiens2 重标本帧")
        self.btnSapiens.setIcon(source_swatch_icon("sapiens2"))
        self.btnSapiens.setIconSize(QSize(12, 12))
        self.btnSapiens.setToolTip(
            "姿态重标：用 Sapiens2 对当前帧当前相机中“待确认”的骨架重新提取 COCO-17 关键点（粉色骨架，同时保留蓝色原始 MCIS 骨架对比）；\n"
            "bbox 来自当前预标注框，结果覆盖关键点但保持待确认，已确认/已弃用目标会跳过。\n"
            "单帧推理完成后默认自动释放显存，不影响正在进行的训练。"
        )
        self.btnYoloPose = QPushButton("YOLO 姿态本帧")
        self.btnYoloPose.setIcon(source_swatch_icon("yolo_pose"))
        self.btnYoloPose.setIconSize(QSize(12, 12))
        self.btnYoloPose.setToolTip("姿态重标：用 YOLO 姿态权重为当前帧当前相机添加待确认骨架建议（绿色）；与已有骨架同时显示")
        self.btnRtmPose = QToolButton()
        self.btnRtmPose.setText("RTM 姿态 ▾")
        self.btnRtmPose.setPopupMode(QToolButton.InstantPopup)
        self.btnRtmPose.setToolTip(
            "姿态重标：RTMO / RTMPose / RTMW 姿态模型重标当前帧当前相机的待确认骨架\n"
            "（优先 CUDA，无可用的 GPU 时回退 CPU；启动前检查显存余量，不常驻显存）"
        )
        rtm_menu = QMenu(self.btnRtmPose)
        self.actRtmo = rtm_menu.addAction(source_swatch_icon("rtmo"), "RTMO 重标本帧")
        self.actRtmpose = rtm_menu.addAction(source_swatch_icon("rtmpose"), "RTMPose 重标本帧")
        self.actRtmw = rtm_menu.addAction(source_swatch_icon("rtmw"), "RTMW 重标本帧")
        self.actRtmo.setToolTip("RTMO 多人一阶段：重标待确认骨架并补充新骨架建议（CPU/GPU 自动）")
        self.actRtmpose.setToolTip("RTMPose：逐人重标待确认骨架关键点（CPU/GPU 自动）")
        self.actRtmw.setToolTip("RTMW：逐人重标待确认骨架关键点（CPU/GPU 自动）")
        self.btnRtmPose.setMenu(rtm_menu)
        pose_layout.addWidget(self.btnSapiens)
        pose_layout.addWidget(self.btnRtmPose)
        pose_layout.addWidget(self.btnYoloPose)
        ai_row.addWidget(pose_group)

        object_group = QFrame(objectName="mcrecAiGroup")
        object_layout = QHBoxLayout(object_group)
        object_layout.setContentsMargins(8, 4, 8, 4)
        object_layout.setSpacing(6)
        lbl_object = QLabel("物体粗标")
        lbl_object.setObjectName("mcrecObjectGroupLabel")
        lbl_object.setToolTip("物体检测/定位模型：添加新的待确认物体框建议；原有 MCIS 物体框会同时保留")
        object_layout.addWidget(lbl_object)
        self.btnLocate = QPushButton("LocateAnything 粗标…")
        self.btnLocate.setIcon(source_swatch_icon("locateanything"))
        self.btnLocate.setIconSize(QSize(12, 12))
        self.btnLocate.setToolTip(
            "物体粗标：打开 LocateAnything3B 粗标对话框，输入或勾选建议的查询类别（如 person / box / bag）后检测本帧；\n"
            "结果作为紫色待确认物体框加入，与原有 MCIS 物体框同时显示；重复运行只替换上次未确认的 LocateAnything 建议。\n"
            "单帧推理完成后默认自动释放显存，不影响正在进行的训练。"
        )
        self.btnYoloDetect = QPushButton("YOLO 检测本帧")
        self.btnYoloDetect.setIcon(source_swatch_icon("yolo_detect"))
        self.btnYoloDetect.setIconSize(QSize(12, 12))
        self.btnYoloDetect.setToolTip("物体粗标：用 YOLO 检测权重为当前帧当前相机添加待确认物体框建议（黄色）；与原有物体框同时显示")
        self.editQuery = QLineEdit()
        self.editQuery.setPlaceholderText("person</c>box")
        self.editQuery.setToolTip("LocateAnything3B 上次使用的查询类别（多个用 </c> 分隔）；点击“LocateAnything 粗标…”打开建议类别对话框")
        self.editQuery.setMinimumWidth(120)
        self.editQuery.setMaximumWidth(190)
        self.editQuery.setText(str(QSettings("ZAJX", "MocapAnnotation").value("mcrec/locate_query", "person</c>box") or "person</c>box"))
        object_layout.addWidget(self.btnLocate)
        object_layout.addWidget(self.btnYoloDetect)
        object_layout.addWidget(QLabel("查询:"))
        object_layout.addWidget(self.editQuery)
        ai_row.addWidget(object_group)

        self.btnBatchPrelabel = QPushButton("批量预标注…")
        self.btnBatchPrelabel.setToolTip(
            "选择一个帧范围、相机和模型，后台依次运行姿态重标（Sapiens2 / RTMO / RTMPose / RTMW / YOLO 姿态）与物体粗标（LocateAnything3B / YOLO 检测）；\n"
            "结果全部作为待确认预标注写入，可随时取消并保留已完成结果；批量结束后自动卸载模型释放显存。"
        )
        self.btnStopModel = QPushButton("停止模型")
        self.btnStopModel.setToolTip(
            "停止当前加载的外部模型进程并释放显存（不关闭软件，不终止其他进程/训练任务）；\n"
            "单帧推理后默认已自动释放，批量预标注请用进度窗口取消。"
        )
        self.btnStopModel.setEnabled(False)
        self.btnVlmReview = QPushButton("VLM 预审…")
        self.btnVlmReview.setToolTip(
            "用「模型配置」中配置的局域网 VLM 批量预审当前会话的待确认物体框：\n"
            "明确是灯笼→自动确认，明确不是（光晕/吸顶灯等）→自动弃用，uncertain/低置信度/失败保留待确认；\n"
            "范围与置信度阈值在弹窗中选择，整批可一次撤销（Ctrl+Z）。"
        )
        self.btnVlmReview.setEnabled(False)
        self.btnTrainYolo = QPushButton("训练 YOLO…")
        self.btnTrainYolo.setToolTip(
            "打开训练弹窗：用外部训练环境（需 torch + ultralytics，如 LocalTrainServer\\env\\pp\\python.exe）微调 YOLO 检测模型。\n"
            "数据集默认取最近 MCRec 导出；初始权重默认当前 YOLO 检测本地权重（如 detect_v3_field best.pt）；\n"
            "后台显示日志/epoch 进度并可停止，完成后可一键设为 YOLO 检测本地权重。"
        )
        self.btnTrainYolo.setEnabled(False)
        self.btnBatchPrelabel.setEnabled(False)
        self.btnYoloDetect.setEnabled(False)
        self.btnYoloPose.setEnabled(False)
        self.btnRtmPose.setEnabled(False)
        self.btnSapiens.setEnabled(False)
        self.btnLocate.setEnabled(False)
        self.editQuery.setEnabled(False)
        ai_row.addWidget(self.btnBatchPrelabel)
        ai_row.addWidget(self.btnVlmReview)
        ai_row.addWidget(self.btnTrainYolo)
        ai_row.addWidget(self.btnStopModel)
        ai_row.addStretch(1)
        outer.addLayout(ai_row)

        # Main area: left quick tools + canvas + side panel
        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(6)
        splitter.setStyleSheet("QSplitter::handle { background: #1e293b; }")
        canvas_area = QWidget()
        canvas_area_layout = QHBoxLayout(canvas_area)
        canvas_area_layout.setContentsMargins(0, 0, 0, 0)
        canvas_area_layout.setSpacing(6)
        self.tool_strip = self._build_tool_strip()
        canvas_area_layout.addWidget(self.tool_strip)
        self.canvas = FrameCanvas()
        canvas_area_layout.addWidget(self.canvas, 1)
        splitter.addWidget(canvas_area)

        panel = QWidget()
        panel.setMinimumWidth(340)
        panel.setMaximumWidth(430)
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(2, 0, 0, 0)
        panel_layout.setSpacing(7)

        self.lblFrameInfo = QLabel("打开 MCRec 会话后开始校对。")
        self.lblFrameInfo.setWordWrap(True)
        self.lblFrameInfo.setStyleSheet("color: #94a3b8; font-size: 12px;")
        panel_layout.addWidget(self.lblFrameInfo)

        self.lblListTitle = QLabel("本相机预标注")
        self.lblListTitle.setObjectName("mcrecPanelTitle")
        panel_layout.addWidget(self.lblListTitle)

        self.listItems = QListWidget()
        self.listItems.setMinimumHeight(140)
        self.listItems.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.listItems.setTextElideMode(Qt.ElideRight)
        panel_layout.addWidget(self.listItems, 1)

        action_row = QHBoxLayout()
        action_row.setSpacing(5)
        self.btnConfirm = QPushButton("确认 (C)")
        self.btnConfirm.setObjectName("mcrecPrimary")
        self.btnConfirm.setToolTip(self._shortcut_tooltip("确认所选目标为真值。", "C"))
        self.btnReject = QPushButton("弃用 (X)")
        self.btnReject.setObjectName("mcrecDanger")
        self.btnReject.setToolTip(self._shortcut_tooltip("弃用所选目标，不进入导出。", "X"))
        self.btnReset = QPushButton("重置 (U)")
        self.btnReset.setToolTip(self._shortcut_tooltip("把状态重置为“待确认”，保留当前几何修改。", "U"))
        self.btnRevert = QPushButton("恢复原始")
        self.btnRevert.setToolTip("清除该目标的人工/AI 修改并恢复 MCRec 原始预标注")
        action_row.addWidget(self.btnConfirm)
        action_row.addWidget(self.btnReject)
        action_row.addWidget(self.btnReset)
        action_row.addWidget(self.btnRevert)
        panel_layout.addLayout(action_row)

        self.btnConfirmAll = QPushButton("确认本相机本帧全部未弃用目标")
        self.btnConfirmAll.setToolTip("将当前帧当前相机下所有未弃用的骨架和物体标记为已确认（明确的人工确认动作）")
        panel_layout.addWidget(self.btnConfirmAll)

        self.chkContinuous = QCheckBox("连续校对（自动选中下一待确认框）")
        continuous_value = QSettings("ZAJX", "MocapAnnotation").value("mcrec/continuous_review", "true")
        self.chkContinuous.setChecked(str(continuous_value).lower() not in ("false", "0", "no", ""))
        self.chkContinuous.setToolTip(
            "开启后：打开会话/切帧/切相机时自动选中当前视图中第一个待确认框，C 确认、X 弃用后自动选中本视图下一个待确认框；\n"
            "本视图处理完自动按“同一相机下一帧 → 下一相机”的顺序跳到下一个有待确认框的视图（跳过无框/已处理完的视图），\n"
            "全部处理完会提示完成。关闭则恢复手动点选。"
        )
        panel_layout.addWidget(self.chkContinuous)

        edit_row = QHBoxLayout()
        edit_row.setSpacing(6)
        self.btnAddBox = QPushButton("新增物体框")
        self.btnAddBox.setToolTip(self._shortcut_tooltip("在画布上拖拽绘制新的矩形物体框并填写类别名称；也可使用左侧快捷工具绘制多边形/旋转框/四边形。", "R"))
        self.btnAddBox.setEnabled(False)
        self.btnEditClass = QPushButton("改类别")
        self.btnEditClass.setToolTip("修改所选物体的类别名称；导出 YOLO 检测集时按类别名称合并")
        self.btnEditClass.setEnabled(False)
        edit_row.addWidget(self.btnAddBox)
        edit_row.addWidget(self.btnEditClass)
        panel_layout.addLayout(edit_row)

        self.btnRejectSimilar = QPushButton("批量弃用同位置误检…")
        self.btnRejectSimilar.setToolTip(
            "以当前选中的物体框的位置/大小为准，在【同一相机】所有帧中查找位置、大小相似的物体框：\n"
            "只把其中【待确认】的框全部标记为弃用（已确认/已弃用的不会被修改）；\n"
            "点击后先弹窗显示匹配数量与示例帧号，确认后执行，整批一步 Ctrl+Z 可撤销。\n"
            "用于反复出现在固定背景位置的误检（灯光/光晕/支架等）。"
        )
        self.btnRejectSimilar.setEnabled(False)
        panel_layout.addWidget(self.btnRejectSimilar)

        self.lblDetail = QLabel("未选中目标。")
        self.lblDetail.setWordWrap(True)
        self.lblDetail.setStyleSheet("color: #cbd5e1; font-size: 12px;")
        panel_layout.addWidget(self.lblDetail)

        joint_row = QHBoxLayout()
        joint_row.setSpacing(6)
        self.lblJoint = QLabel("关节:")
        joint_row.addWidget(self.lblJoint)
        self.comboJoint = QComboBox()
        self.comboJoint.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.btnPlaceJoint = QPushButton("在图中放置")
        self.btnPlaceJoint.setToolTip("选择关节后在图像上点击放置；用于补自定义骨架的新增关节或修正缺失点")
        joint_row.addWidget(self.comboJoint, 1)
        joint_row.addWidget(self.btnPlaceJoint)
        panel_layout.addLayout(joint_row)

        self.lblHint = QLabel("滚轮缩放 · 中键/Space拖动平移 · R矩形/P多边形/O旋转框/Q四边形 · Ctrl+Z撤销 · Ctrl+Y重做 · Ctrl+S保存")
        self.lblHint.setWordWrap(True)
        self.lblHint.setToolTip(
            "画布：滚轮以光标为中心缩放；按住鼠标中键拖动（或按住 Space + 左键拖动）平移放大后的图像。\n"
            "拖动关节/框角/框内可修改；左侧快捷栏可直接点击工具与命令。\n"
            "快捷键：A/D 切帧，C 确认，X 弃用，U 重置为待确认，Home/Shift+Left/Shift+Right 有数据帧跳转，R 矩形，P 多边形，O 旋转框，Q 四边形，\n"
            "Ctrl+Z 撤销，Ctrl+Y / Ctrl+Shift+Z 重做，Ctrl+S 保存，Delete 删除选中建议，Ctrl+= / Ctrl+- 缩放，Ctrl+0 适应窗口，Esc 取消当前操作。"
        )
        self.lblHint.setStyleSheet("color: #64748b; font-size: 11px;")
        panel_layout.addWidget(self.lblHint)

        splitter.addWidget(panel)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 0)
        splitter.setSizes([1000, 390])
        outer.addWidget(splitter, 1)

        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(6)
        self.lblStatus = QLabel("就绪")
        self.lblStatus.setStyleSheet("color: #64748b; font-size: 11px;")
        bottom_row.addWidget(self.lblStatus, 1)
        self.btnZoomOut = QPushButton("−")
        self.btnZoomOut.setFixedWidth(28)
        self.btnZoomOut.setToolTip("缩小画布（快捷键 Ctrl+-）")
        self.lblZoom = QLabel("缩放 100%")
        self.lblZoom.setObjectName("mcrecZoomLabel")
        self.lblZoom.setMinimumWidth(78)
        self.lblZoom.setAlignment(Qt.AlignCenter)
        self.lblZoom.setToolTip("鼠标滚轮缩放画布；中键拖动或按住 Space+左键拖动平移；Ctrl+0 适应窗口")
        self.btnZoomIn = QPushButton("+")
        self.btnZoomIn.setFixedWidth(28)
        self.btnZoomIn.setToolTip("放大画布（快捷键 Ctrl+=）")
        self.btnZoomFit = QPushButton("适应")
        self.btnZoomFit.setToolTip("适应窗口显示整张图（快捷键 Ctrl+0）")
        bottom_row.addWidget(self.btnZoomOut)
        bottom_row.addWidget(self.lblZoom)
        bottom_row.addWidget(self.btnZoomIn)
        bottom_row.addWidget(self.btnZoomFit)
        outer.addLayout(bottom_row)

    @staticmethod
    def _shortcut_tooltip(detail: str, shortcut: str = "") -> str:
        if shortcut:
            return f"{detail}\n快捷键：{shortcut}"
        return detail

    def _build_tool_strip(self) -> QFrame:
        strip = QFrame(objectName="mcrecToolStrip")
        strip.setFixedWidth(78)
        layout = QVBoxLayout(strip)
        layout.setContentsMargins(5, 6, 5, 6)
        layout.setSpacing(4)
        title = QLabel("快捷工具")
        title.setStyleSheet("color: #94a3b8; font-size: 10px;")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)
        self._tool_group = QButtonGroup(self)
        self._tool_group.setExclusive(True)

        def add_tool(key: str, text: str, detail: str, shortcut: str) -> QPushButton:
            button = QPushButton(text)
            button.setObjectName("mcrecToolBtn")
            button.setCheckable(True)
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            button.setToolTip(self._shortcut_tooltip(detail, shortcut))
            button.clicked.connect(lambda checked=False, k=key: self._begin_tool(k))
            self._tool_group.addButton(button)
            layout.addWidget(button)
            self._tool_buttons[key] = button
            return button

        self.btnToolSelect = add_tool(
            "select", "选择\nEsc", "选择/移动/编辑已有目标；退出当前绘制工具。", "Esc"
        )
        self.btnToolSelect.setChecked(True)
        self.btnToolRect = add_tool(
            "rect", "矩形\nR", "在当前帧拖拽绘制矩形物体框并填写类别；作为人工新增待确认物体，支持撤销。", "R"
        )
        self.btnToolPolygon = add_tool(
            "polygon", "多边形\nP",
            "多边形物体框：左键依次添加顶点（至少 3 点）；点击起点、双击、回车或右键完成；Backspace 退点，Esc 取消。",
            "P",
        )
        self.btnToolRotated = add_tool(
            "rotated_box", "旋转框\nO",
            "旋转框（OBB）：依次点击起点、终点确定一条边，再移动鼠标确定宽度并点击完成；适合细长/倾斜物体。",
            "O",
        )
        self.btnToolQuad = add_tool(
            "quad", "四边形\nQ", "四边形物体框：依次点击 4 个顶点完成标注。", "Q"
        )

        sep = QFrame()
        sep.setFrameShape(QFrame.HLine)
        sep.setStyleSheet("color: #243247;")
        layout.addWidget(sep)

        self.btnSave = QPushButton("保存\nCtrl+S")
        self.btnSave.setObjectName("mcrecToolBtn")
        self.btnSave.setToolTip(self._shortcut_tooltip("保存当前校对项目（只写 overlay 项目文件，不改动录制目录）。", "Ctrl+S"))
        layout.addWidget(self.btnSave)
        self.btnUndo = QPushButton("撤销\nCtrl+Z")
        self.btnUndo.setObjectName("mcrecToolBtn")
        self.btnUndo.setToolTip(self._shortcut_tooltip("撤销上一步操作（回撤）。", "Ctrl+Z"))
        self.btnUndo.setEnabled(False)
        layout.addWidget(self.btnUndo)
        self.btnRedo = QPushButton("重做\nCtrl+Y")
        self.btnRedo.setObjectName("mcrecToolBtn")
        self.btnRedo.setToolTip(self._shortcut_tooltip("重做已撤销的操作。", "Ctrl+Y / Ctrl+Shift+Z"))
        self.btnRedo.setEnabled(False)
        layout.addWidget(self.btnRedo)
        self.btnDelete = QPushButton("删除\nDel")
        self.btnDelete.setObjectName("mcrecToolBtn")
        self.btnDelete.setToolTip(self._shortcut_tooltip("删除选中的新增/AI 建议目标（原始 MCIS 目标请用右侧“恢复原始”）。", "Delete"))
        self.btnDelete.setEnabled(False)
        layout.addWidget(self.btnDelete)
        self.btnFitView = QPushButton("适应\nCtrl+0")
        self.btnFitView.setObjectName("mcrecToolBtn")
        self.btnFitView.setToolTip(self._shortcut_tooltip("适应窗口显示整张图。", "Ctrl+0"))
        layout.addWidget(self.btnFitView)
        layout.addStretch(1)
        return strip

    def _separator(self) -> QFrame:
        line = QFrame()
        line.setObjectName("mcrecSeparator")
        line.setFrameShape(QFrame.VLine)
        return line

    def _connect_signals(self) -> None:
        self.btnOpen.clicked.connect(self._choose_session)
        self.btnModelConfig.clicked.connect(self._open_model_config)
        self.btnFirstData.clicked.connect(self._goto_first_data)
        self.btnPrevData.clicked.connect(self._goto_prev_data)
        self.btnNextData.clicked.connect(self._goto_next_data)
        self.btnExportDetect.clicked.connect(lambda: self._export_yolo("detect"))
        self.btnExportPose.clicked.connect(lambda: self._export_yolo("pose"))
        self.btnDtw.clicked.connect(self._open_dtw_dialog)
        self.btnSapiens.clicked.connect(self._run_sapiens2_current)
        self.btnLocate.clicked.connect(self._open_locateanything_dialog)
        self.btnYoloDetect.clicked.connect(lambda: self._run_yolo_current("detect"))
        self.btnYoloPose.clicked.connect(lambda: self._run_yolo_current("pose"))
        self.btnBatchPrelabel.clicked.connect(self._open_batch_dialog)
        self.btnVlmReview.clicked.connect(self._open_vlm_review)
        self.btnTrainYolo.clicked.connect(self._open_train_dialog)
        self.editQuery.returnPressed.connect(self._open_locateanything_dialog)
        self.btnPrev.clicked.connect(lambda: self._step_frame(-1))
        self.btnNext.clicked.connect(lambda: self._step_frame(1))
        self.spinFrame.valueChanged.connect(self._on_spin_changed)
        self.comboSchema.currentIndexChanged.connect(self._on_schema_changed)
        self.btnImportSchema.clicked.connect(self._import_schema)
        self.chkSkeleton.toggled.connect(self._on_layers_changed)
        self.chkObject.toggled.connect(self._on_layers_changed)
        self.chkRejected.toggled.connect(self._on_layers_changed)
        self.chkRawGhost.toggled.connect(self._on_layers_changed)
        self.listItems.currentItemChanged.connect(self._on_list_selection_changed)
        self.canvas.selectionChanged.connect(self._on_canvas_selection_changed)
        self.canvas.itemEdited.connect(self._on_item_edited)
        self.canvas.boxDrawn.connect(self._on_box_drawn)
        self.canvas.shapeDrawn.connect(self._on_shape_drawn)
        self.canvas.toolChanged.connect(self._on_tool_changed)
        self.canvas.zoomChanged.connect(self._on_zoom_changed)
        self.btnSave.clicked.connect(lambda: self._save_project(manual=True))
        self.btnUndo.clicked.connect(self._undo)
        self.btnRedo.clicked.connect(self._redo)
        self.btnDelete.clicked.connect(self._delete_selected)
        self.btnFitView.clicked.connect(lambda: self.canvas.reset_view())
        self.btnZoomOut.clicked.connect(lambda: self.canvas.zoom_out())
        self.btnZoomIn.clicked.connect(lambda: self.canvas.zoom_in())
        self.btnZoomFit.clicked.connect(lambda: self.canvas.reset_view())
        self.actRtmo.triggered.connect(lambda: self._run_rtm_pose_current("rtmo"))
        self.actRtmpose.triggered.connect(lambda: self._run_rtm_pose_current("rtmpose"))
        self.actRtmw.triggered.connect(lambda: self._run_rtm_pose_current("rtmw"))
        self.btnStopModel.clicked.connect(self._stop_current_model)
        self.chkAutoRelease.toggled.connect(self._on_auto_release_toggled)
        self.btnAddBox.clicked.connect(self._begin_add_box)
        self.btnEditClass.clicked.connect(self._edit_selected_class)
        self.btnConfirm.clicked.connect(lambda: self._set_selected_status(STATUS_CONFIRMED))
        self.btnReject.clicked.connect(lambda: self._set_selected_status(STATUS_REJECTED))
        self.btnReset.clicked.connect(lambda: self._set_selected_status(STATUS_PENDING, advance=False))
        self.btnRevert.clicked.connect(self._revert_selected)
        self.btnConfirmAll.clicked.connect(self._confirm_all_in_camera)
        self.btnRejectSimilar.clicked.connect(self._on_batch_reject_similar)
        self.btnPlaceJoint.clicked.connect(self._on_place_joint_clicked)
        self.chkContinuous.toggled.connect(self._on_continuous_toggled)

    def _shortcuts(self) -> None:
        def bind(key, callback):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.setContext(Qt.WindowShortcut)
            shortcut.activated.connect(callback)

        bind("A", lambda: self._step_frame(-1))
        bind("D", lambda: self._step_frame(1))
        bind("C", lambda: self._set_selected_status(STATUS_CONFIRMED))
        bind("X", lambda: self._set_selected_status(STATUS_REJECTED))
        bind("U", lambda: self._set_selected_status(STATUS_PENDING, advance=False))
        bind("Escape", self._cancel_placement)
        bind("Ctrl+S", lambda: self._save_project(manual=True))
        bind("R", lambda: self._begin_tool("rect"))
        bind("P", lambda: self._begin_tool("polygon"))
        bind("O", lambda: self._begin_tool("rotated_box"))
        bind("Q", lambda: self._begin_tool("quad"))
        bind("V", lambda: self._begin_tool("select"))
        bind("Ctrl+Z", self._undo)
        bind("Ctrl+Y", self._redo)
        bind("Ctrl+Shift+Z", self._redo)
        bind("Delete", self._delete_selected)
        bind("Ctrl+=", lambda: self.canvas.zoom_in())
        bind("Ctrl+-", lambda: self.canvas.zoom_out())
        bind("Ctrl+0", lambda: self.canvas.reset_view())
        bind("Home", self._goto_first_data)
        bind("Shift+Left", self._goto_prev_data)
        bind("Shift+Right", self._goto_next_data)

    # ---------- session/project lifecycle ----------
    def _choose_session(self) -> None:
        start_dir = self._last_dir if self._last_dir and os.path.isdir(self._last_dir) else ""
        folder = QFileDialog.getExistingDirectory(self, "选择 MCRec 会话目录", start_dir)
        if not folder:
            return
        if self.open_session(folder):
            self._last_dir = os.path.dirname(folder)
            QSettings("ZAJX", "MocapAnnotation").setValue("mcrec/last_dir", self._last_dir)

    def open_session(self, session_dir: str, project_path: Optional[str] = None) -> bool:
        if self._batch_job is not None and self._batch_job.is_active():
            QMessageBox.information(self, "正在批量预标注", "请先取消或等待当前批量预标注完成。")
            return False
        if self._vlm_running():
            QMessageBox.information(self, "VLM 预审进行中", "请先取消或等待当前 VLM 预审结束后再切换会话。")
            return False
        if self._export_worker is not None and self._export_worker.isRunning():
            QMessageBox.information(self, "正在导出", "请等待当前导出任务完成后再切换会话。")
            return False
        try:
            session = MCRecSession(session_dir)
        except (MCRecFormatError, OSError) as exc:
            QMessageBox.warning(self, "无法打开会话", str(exc))
            return False

        overlay_path = project_path or default_project_path(session.root)
        try:
            project = OverlayProject(overlay_path, session_info(session))
        except ProjectFormatError as exc:
            QMessageBox.critical(self, "无法打开校对项目", f"{exc}\n\n{overlay_path}")
            return False

        self.session = session
        self.project = project
        self._vlm_job = None
        self._vlm_undo_snapshot = None
        self._vlm_view_dirty = False
        if self._vlm_dialog is not None:
            self._vlm_dialog.close()
        self.schemas = load_schemas()
        if not self.schemas:
            QMessageBox.critical(self, "缺少骨架定义", "未找到可用骨架定义，请检查 zajx_mocap_annotation/config/skeletons。")
            return False

        ui_state = project.ui_state
        active_schema_id = str(ui_state.get("schema_id") or "")
        if active_schema_id not in self.schemas:
            active_schema_id = "coco17" if "coco17" in self.schemas else next(iter(self.schemas))
        self._syncing = True
        self._populate_schema_combo(active_schema_id)
        self._syncing = False
        self.schema = self.schemas[active_schema_id]

        self._rebuild_camera_buttons()
        cam = ui_state.get("cam_id")
        self.cam_id = int(cam) if isinstance(cam, int) and cam in session.cameras else session.cameras[0]
        frame = ui_state.get("frame_index")
        frame_valid = isinstance(frame, int) and 0 <= frame < session.total_frames
        self.frame_index = int(frame) if frame_valid else 0
        if not frame_valid:
            # New project / no saved position: open at the first frame with data in any camera.
            first_data = find_first_data_frame(session, project, 0)
            if first_data is not None:
                self.frame_index = first_data
                ordered_cams = [self.cam_id] + [c for c in session.cameras if c != self.cam_id]
                chosen_cam = first_camera_with_data(session, project, first_data, ordered_cams)
                if chosen_cam is not None:
                    self.cam_id = chosen_cam
                project.set_ui_state(frame_index=self.frame_index, cam_id=self.cam_id)
        self.selected_id = None
        self._last_saved_text = "已加载项目" if os.path.isfile(overlay_path) else "新建项目，尚未保存"

        self.setWindowTitle(f"ZAJX Mocap Annotation 动捕标注平台 — {session.name}")
        self.lblSession.setText(f"{session.name}    {session.image_width}×{session.image_height} · {len(session.cameras)} 相机 · {session.total_frames} 帧")
        self.lblSession.setToolTip(session.root)
        self.lblSave.setText(self._last_saved_text)
        self.lblSave.setToolTip(f"校对项目文件: {overlay_path}")
        self.lblStatus.setText(f"项目文件: {overlay_path}")
        self.canvas.set_schema(self.schema)
        self._refresh_action_buttons()
        self._reload_view(keep_selection=False)
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._batch_undo_snapshot = None
        self._update_history_buttons()
        self.canvas.reset_view()
        self._update_vlm_button()
        if self._continuous_enabled():
            self._start_continuous_review(fresh=not frame_valid)
        return True

    # ---------- schema/camera UI ----------
    def _populate_schema_combo(self, active_id: str) -> None:
        self.comboSchema.blockSignals(True)
        self.comboSchema.clear()
        for schema_id, schema in self.schemas.items():
            self.comboSchema.addItem(f"{schema.name} ({schema.kpt_count}点)", schema_id)
        index = self.comboSchema.findData(active_id)
        if index >= 0:
            self.comboSchema.setCurrentIndex(index)
        self.comboSchema.blockSignals(False)

    def _on_schema_changed(self, index: int) -> None:
        if self._syncing or index < 0 or self.project is None:
            return
        schema_id = self.comboSchema.itemData(index)
        if not schema_id or schema_id not in self.schemas:
            return
        self.schema = self.schemas[schema_id]
        self.project.set_ui_state(schema_id=schema_id)
        self.canvas.set_schema(self.schema)
        self._cancel_placement()
        self._reload_view(keep_selection=True)

    def _import_schema(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "导入骨架定义", self._last_dir or "", "骨架定义 (*.json)")
        if not path:
            return
        try:
            schema = load_schema_file(path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            QMessageBox.warning(self, "骨架定义无效", str(exc))
            return
        user_dir = default_user_skeleton_dir()
        os.makedirs(user_dir, exist_ok=True)
        safe_id = "".join(ch if (ch.isalnum() or ch in "_.-") else "_" for ch in schema.id).strip(".")
        if not safe_id:
            safe_id = "custom_schema"
        target = os.path.join(user_dir, f"{safe_id}.json")
        if os.path.exists(target) and not os.path.isfile(target):
            QMessageBox.warning(self, "无法导入", f"目标路径不是文件: {target}")
            return
        if os.path.exists(target):
            reply = QMessageBox.question(
                self,
                "覆盖骨架定义",
                f"用户骨架定义 {schema.id} 已存在，是否覆盖？",
            )
            if reply != QMessageBox.Yes:
                return
        try:
            if os.path.abspath(path) != os.path.abspath(target):
                shutil.copyfile(path, target)
        except OSError as exc:
            QMessageBox.warning(self, "导入失败", str(exc))
            return
        self.schemas = load_schemas()
        if schema.id not in self.schemas:
            QMessageBox.warning(self, "导入失败", "骨架定义保存后未能重新加载。")
            return
        self._populate_schema_combo(schema.id)
        self._on_schema_changed(self.comboSchema.currentIndex())
        self.lblStatus.setText(f"已导入骨架定义: {schema.name} ({schema.kpt_count} 点) -> {target}")

    def _rebuild_camera_buttons(self) -> None:
        while self.camLayout.count():
            child = self.camLayout.takeAt(0)
            widget = child.widget()
            if widget is not None:
                widget.deleteLater()
        self._cam_buttons = {}
        if self.session is None:
            return
        for cam_id in self.session.cameras:
            button = QPushButton(f"cam {cam_id}")
            button.setObjectName("mcrecCamBtn")
            button.setCheckable(True)
            button.setToolTip(f"切换到相机 {cam_id}")
            button.clicked.connect(lambda checked=False, cid=cam_id: self._set_camera(cid))
            self.camLayout.addWidget(button)
            self._cam_buttons[cam_id] = button

    def _set_camera(self, cam_id: int) -> None:
        if self.session is None or cam_id not in self.session.cameras:
            return
        if cam_id == self.cam_id:
            self._update_camera_buttons()
            return
        self.cam_id = cam_id
        self.selected_id = None
        self._cancel_placement()
        if self.project is not None:
            self.project.set_ui_state(cam_id=cam_id)
        self._reload_view(keep_selection=False)
        if self._continuous_enabled():
            self._select_first_pending()

    def _update_camera_buttons(self, frame=None) -> None:
        if self.session is None:
            return
        for cam_id, button in self._cam_buttons.items():
            if frame is not None:
                persons = len(frame.poses_by_cam.get(cam_id, []))
                objects = len(frame.objects_by_cam.get(cam_id, []))
                button.setText(f"cam {cam_id}\n{persons}人 {objects}物")
            button.setChecked(cam_id == self.cam_id)

    # ---------- frame navigation ----------
    def _step_frame(self, delta: int) -> None:
        if self.session is None:
            return
        self._goto_frame(self.frame_index + delta)

    def _goto_frame(self, frame_index: int) -> None:
        if self.session is None:
            return
        target = max(0, min(self.session.total_frames - 1, int(frame_index)))
        if target == self.frame_index:
            self._sync_frame_controls()
            return
        self._cancel_placement()
        self.frame_index = target
        self.selected_id = None
        if self.project is not None:
            self.project.set_ui_state(frame_index=target)
        self._reload_view(keep_selection=False)
        if self._continuous_enabled():
            self._select_first_pending()

    def _jump_to_data_frame(self, target: Optional[int], prefix: str = "") -> bool:
        if self.session is None or self.project is None:
            return False
        if target is None:
            self.lblStatus.setText(f"{prefix}没有找到有数据的帧")
            return False
        self._cancel_placement()
        self.frame_index = int(target)
        if self.cam_id is None or not camera_has_data(self.session, self.project, self.frame_index, self.cam_id):
            ordered = ([self.cam_id] if self.cam_id is not None else []) + [c for c in self.session.cameras if c != self.cam_id]
            chosen = first_camera_with_data(self.session, self.project, self.frame_index, ordered)
            if chosen is not None:
                self.cam_id = chosen
        self.selected_id = None
        self.project.set_ui_state(frame_index=self.frame_index, cam_id=self.cam_id)
        self._reload_view(keep_selection=False)
        if self._continuous_enabled():
            self._select_first_pending()
        self.lblStatus.setText(f"{prefix}有数据帧 {self.frame_index} · cam {self.cam_id}")
        return True

    def _goto_first_data(self) -> None:
        if self.session is None or self.project is None:
            return
        target = find_first_data_frame(self.session, self.project, 0)
        if target is None:
            self.lblStatus.setText("会话中没有任何预标注数据")
            return
        self._jump_to_data_frame(target, "已跳到首个")

    def _goto_next_data(self) -> None:
        if self.session is None or self.project is None:
            return
        target = find_next_data_frame(self.session, self.project, self.frame_index, wrap=False)
        if target is None:
            self.lblStatus.setText("当前帧之后没有更多有数据帧")
            return
        self._jump_to_data_frame(target, "已跳到下一")

    def _goto_prev_data(self) -> None:
        if self.session is None or self.project is None:
            return
        target = find_prev_data_frame(self.session, self.project, self.frame_index, wrap=False)
        if target is None:
            self.lblStatus.setText("当前帧之前没有更多有数据帧")
            return
        self._jump_to_data_frame(target, "已跳到上一")

    def _on_spin_changed(self, value: int) -> None:
        if self._syncing:
            return
        self._goto_frame(value)

    def _sync_frame_controls(self) -> None:
        if self.session is None:
            return
        self._syncing = True
        self.spinFrame.setRange(0, max(0, self.session.total_frames - 1))
        self.spinFrame.setValue(self.frame_index)
        self.lblFrameTotal.setText(f"/ {max(0, self.session.total_frames - 1)}")
        self.btnPrev.setEnabled(self.frame_index > 0)
        self.btnNext.setEnabled(self.frame_index < self.session.total_frames - 1)
        self._syncing = False

    def _load_source_visibility(self) -> None:
        raw = str(QSettings("ZAJX", "MocapAnnotation").value("mcrec/hidden_sources", "") or "")
        hidden = {part.strip() for part in raw.split(",") if part.strip()}
        self._hidden_sources = {key for key in hidden if key in self._source_checks}
        for key, check in self._source_checks.items():
            check.blockSignals(True)
            check.setChecked(key not in self._hidden_sources)
            check.blockSignals(False)
        self._apply_source_visibility()

    def _is_source_visible(self, source: Optional[str]) -> bool:
        return normalize_source(source) not in self._hidden_sources

    def _apply_source_visibility(self) -> None:
        self.canvas.set_hidden_sources(self._hidden_sources)
        show_ghost = self.chkRawGhost.isChecked() and self._is_source_visible("mcrec")
        self.canvas.set_show_raw_ghost(show_ghost)

    def _on_sources_changed(self, *_args) -> None:
        hidden = {key for key, check in self._source_checks.items() if not check.isChecked()}
        self._hidden_sources = hidden
        QSettings("ZAJX", "MocapAnnotation").setValue("mcrec/hidden_sources", ",".join(sorted(hidden)))
        self._apply_source_visibility()
        if self.selected_id:
            item = self._item_by_id(self.selected_id)
            if item is None or not self._visible_in_ui(item):
                self._select_item(None)
        self._refresh_list()

    def _set_all_sources(self, visible: bool) -> None:
        for check in self._source_checks.values():
            check.blockSignals(True)
            check.setChecked(bool(visible))
            check.blockSignals(False)
        self._on_sources_changed()

    def _ensure_source_visible(self, source: str) -> None:
        key = normalize_source(source)
        check = self._source_checks.get(key)
        if check is not None and not check.isChecked():
            check.setChecked(True)

    def _ensure_relabel_display_sources(self, source: str) -> None:
        """Show both the original MCIS skeleton (blue) and the new relabel result."""
        self._ensure_source_visible(source)
        self._ensure_source_visible("mcrec")
        if not self.chkRawGhost.isChecked():
            self.chkRawGhost.setChecked(True)
        else:
            self._apply_source_visibility()

    def _on_auto_release_toggled(self, checked: bool) -> None:
        QSettings("ZAJX", "MocapAnnotation").setValue("mcrec/auto_release_model", "true" if checked else "false")

    def _on_continuous_toggled(self, checked: bool) -> None:
        QSettings("ZAJX", "MocapAnnotation").setValue("mcrec/continuous_review", "true" if checked else "false")
        if checked and self.session is not None and self.project is not None and self.selected_id is None:
            self._select_first_pending()

    def _on_layers_changed(self, *_args) -> None:
        if self._syncing:
            return
        show_rejected = self.chkRejected.isChecked()
        self.canvas.set_layers(self.chkSkeleton.isChecked(), self.chkObject.isChecked(), show_rejected)
        self._apply_source_visibility()
        if self.selected_id:
            item = self._item_by_id(self.selected_id)
            if item is None or not self._visible_in_ui(item):
                self._select_item(None)
        self._refresh_list()

    # ---------- view refresh ----------
    def _apply_schema_padding(self, items: list[ReviewItem]) -> None:
        if self.schema is None:
            return
        for item in items:
            if item.kind == KIND_SKELETON and item.keypoints is not None and len(item.keypoints) < self.schema.kpt_count:
                item.keypoints = pad_keypoints(item.keypoints, self.schema.kpt_count)

    def _reload_view(self, keep_selection: bool = True, select_id: Optional[str] = None) -> None:
        if self.session is None or self.project is None or self.cam_id is None:
            return
        frame = self.session.load_frame(self.frame_index)
        raw_items = items_for_camera(frame, self.cam_id, self.project)
        self._apply_schema_padding(raw_items)
        self.items = raw_items

        if select_id is not None:
            self.selected_id = select_id
        if not keep_selection or self._item_by_id(self.selected_id) is None:
            self.selected_id = None

        self._sync_frame_controls()
        self._update_camera_buttons(frame)

        image_path = self.session.image_path(self.cam_id, self.frame_index)
        image = QImage(image_path) if os.path.isfile(image_path) else None
        self.canvas.set_schema(self.schema)
        self.canvas.set_image(image)
        self.canvas.set_layers(self.chkSkeleton.isChecked(), self.chkObject.isChecked(), self.chkRejected.isChecked())
        self._apply_source_visibility()
        self.canvas.set_items(self.items)
        self.canvas.set_selected(self.selected_id)
        self._refresh_list()
        self._update_detail()
        self._update_frame_info(frame)
        self._update_data_nav(frame)

    def _update_data_nav(self, frame=None) -> None:
        if self.session is None or self.project is None:
            self.lblDataState.setText("当前帧：-")
            return
        try:
            if frame is None:
                frame = self.session.load_frame(self.frame_index)
            has_data = frame_has_raw_data(frame) or bool(extras_for_frame(self.project, self.frame_index))
        except Exception:
            has_data = False
        if has_data:
            self.lblDataState.setText("当前帧：有数据")
            self.lblDataState.setStyleSheet("color: #4ade80; font-size: 11px;")
        else:
            self.lblDataState.setText("当前帧：无预标注数据")
            self.lblDataState.setStyleSheet("color: #94a3b8; font-size: 11px;")

    def _visible_in_ui(self, item: ReviewItem) -> bool:
        if item.kind == KIND_SKELETON and not self.chkSkeleton.isChecked():
            return False
        if item.kind == KIND_OBJECT and not self.chkObject.isChecked():
            return False
        if item.status == STATUS_REJECTED and not self.chkRejected.isChecked():
            return False
        if not self._is_source_visible(item.source):
            return False
        return True

    def _sorted_visible_items(self) -> list[ReviewItem]:
        order = {STATUS_PENDING: 0, STATUS_CONFIRMED: 1, STATUS_REJECTED: 2}
        visible = [item for item in self.items if self._visible_in_ui(item)]
        return sorted(visible, key=lambda it: (order.get(it.status, 3), 0 if it.kind == KIND_SKELETON else 1, it.id))

    def _item_by_id(self, obs_id: Optional[str]) -> Optional[ReviewItem]:
        if not obs_id:
            return None
        return next((item for item in self.items if item.id == obs_id), None)

    @staticmethod
    def _list_text(item: ReviewItem) -> str:
        label = "骨架" if item.kind == KIND_SKELETON else "物体"
        source_prefix = ""
        if normalize_source(item.source) != "mcrec":
            source_prefix = f"[{source_label(item.source)}] "
        if item.kind == KIND_OBJECT and item.shape != "box":
            source_prefix += f"[{FrameCanvas.shape_label(item.shape)}] "
        if item.score is None:
            score_text = "VLM"
        elif item.kind == KIND_SKELETON:
            score_text = f"均值 {item.score:.2f}"
        else:
            score_text = f"{item.score:.2f}"
        edited = "  *" if item.edited else ""
        global_note = ""
        if item.kind == KIND_SKELETON and item.global_person_id is not None:
            global_note = f"  ·  全局#{item.global_person_id}"
        return f"{source_prefix}{label}  {item.title}{global_note}  ·  {score_text}  ·  {STATUS_LABELS.get(item.status, item.status)}{edited}"

    @staticmethod
    def _list_color(item: ReviewItem) -> QColor:
        if item.status == STATUS_REJECTED:
            return QColor(REJECTED_COLOR)
        if item.status == STATUS_CONFIRMED:
            return QColor(CONFIRMED_COLOR)
        return QColor(source_color_hex(item.source, item.kind))

    def _refresh_list(self) -> None:
        self._syncing = True
        self.listItems.blockSignals(True)
        self.listItems.clear()
        current_row = -1
        visible = self._sorted_visible_items()
        for row, item in enumerate(visible):
            entry = QListWidgetItem(self._list_text(item))
            entry.setData(Qt.UserRole, item.id)
            entry.setForeground(self._list_color(item))
            entry.setToolTip(f"ID: {item.id}")
            self.listItems.addItem(entry)
            if item.id == self.selected_id:
                current_row = row
        if current_row >= 0:
            self.listItems.setCurrentRow(current_row)
        else:
            self.listItems.setCurrentRow(-1)
        self.listItems.blockSignals(False)
        self._syncing = False

        counts = frame_status_counts(self.items)
        self.lblListTitle.setText(
            f"本相机预标注  ·  待确认 {counts[STATUS_PENDING]} / 已确认 {counts[STATUS_CONFIRMED]} / 已弃用 {counts[STATUS_REJECTED]}"
        )

    def _update_frame_info(self, frame) -> None:
        if self.session is None:
            return
        counts = frame_status_counts(self.items)
        sk_count = sum(1 for item in self.items if item.kind == KIND_SKELETON)
        obj_count = sum(1 for item in self.items if item.kind == KIND_OBJECT)
        skeleton_note = "" if frame.has_skeleton_file else "  [缺少骨架文件]"
        object_note = ""
        if not frame.has_object_file:
            object_note = "  [该帧无物体文件]"
        recon = frame.reconstruction_status or "-"
        obj_status = frame.object_status or "-"
        self.lblFrameInfo.setText(
            f"帧 {self.frame_index} · cam {self.cam_id}{skeleton_note}{object_note}\n"
            f"本相机：骨架 {sk_count} · 物体 {obj_count}  |  待确认 {counts[STATUS_PENDING]} · 已确认 {counts[STATUS_CONFIRMED]} · 已弃用 {counts[STATUS_REJECTED]}\n"
            f"3D 结果：骨架 {len(frame.skeletons_3d)}（{recon}）· 物体 {len(frame.objects_3d)}（{obj_status}）"
        )

    def _sync_list_selection(self) -> None:
        self._syncing = True
        self.listItems.blockSignals(True)
        row = -1
        for i in range(self.listItems.count()):
            entry = self.listItems.item(i)
            if entry.data(Qt.UserRole) == self.selected_id:
                row = i
                break
        self.listItems.setCurrentRow(row)
        self.listItems.blockSignals(False)
        self._syncing = False

    def _select_item(self, obs_id: Optional[str]) -> None:
        obs_id = obs_id or None
        item = self._item_by_id(obs_id)
        self.selected_id = item.id if item is not None else None
        self.canvas.set_selected(self.selected_id)
        self._sync_list_selection()
        self._update_detail()

    # ---------- selection / detail / joint controls ----------
    def _on_list_selection_changed(self, current, previous) -> None:
        if self._syncing:
            return
        obs_id = current.data(Qt.UserRole) if current is not None else None
        if obs_id == self.selected_id:
            self._update_detail()
            return
        self.selected_id = obs_id
        self.canvas.set_selected(obs_id)
        self._update_detail()

    def _on_canvas_selection_changed(self, obs_id: str) -> None:
        obs_id = obs_id or None
        if obs_id == self.selected_id:
            self._update_detail()
            return
        self.selected_id = obs_id
        self._sync_list_selection()
        self._update_detail()

    def _update_detail(self) -> None:
        item = self._item_by_id(self.selected_id)
        if item is None:
            self.lblDetail.setText("未选中目标。点击画布或列表选择；滚轮缩放，拖动关节/框调整；C 确认，X 弃用。")
            self._refresh_joint_controls(None)
            self.btnConfirm.setEnabled(False)
            self.btnReject.setEnabled(False)
            self.btnReset.setEnabled(False)
            self.btnRevert.setText("恢复原始")
            self.btnRevert.setEnabled(False)
            self.btnEditClass.setEnabled(False)
            self.btnRejectSimilar.setEnabled(False)
            self.btnDelete.setEnabled(False)
            return

        status = STATUS_LABELS.get(item.status, item.status)
        source_text = source_label(item.source)
        lines = [
            f"已选：{item.title}（{item.id}）",
            f"状态：{status}    修改：{'是' if item.edited else '否'}    来源：{source_text}",
        ]
        if item.kind == KIND_OBJECT and item.shape != "box":
            lines.append(f"形状：{self.canvas.shape_label(item.shape)}（{len(item.polygon)} 个顶点；导出 YOLO 检测时使用外接矩形）")
        if item.kind == KIND_SKELETON:
            total = max(len(item.keypoints or []), self.schema.kpt_count if self.schema else 0)
            present = sum(1 for p in (item.keypoints or []) if p is not None)
            lines.append(f"关节：已有 {present} / {total}" + (f"（骨架定义 {self.schema.name} {self.schema.kpt_count} 点）" if self.schema else ""))
            if item.global_person_id is not None:
                lines.append(f"全局人物：#{item.global_person_id}（MCIS 3D camera_links）")
        else:
            label_text = item.class_name if item.class_name not in (None, "") else item.raw_label
            confidence_text = f"{item.score:.3f}" if item.score is not None else "模型未提供"
            lines.append(f"标签：{label_text}    置信度：{confidence_text}")
            if abs(item.angle_rad) > 1e-6 and not item.bbox_overridden:
                lines.append(f"原始旋转框 angle_rad={item.angle_rad:.3f}；拖动修正后按轴对齐框保存")
        self.lblDetail.setText("\n".join(lines))

        self.btnConfirm.setEnabled(item.status != STATUS_CONFIRMED)
        self.btnReject.setEnabled(item.status != STATUS_REJECTED)
        self.btnReset.setEnabled(item.status != STATUS_PENDING or item.edited)
        if item.is_extra:
            self.btnRevert.setText("删除建议")
            self.btnRevert.setToolTip("从校对项目中删除这条模型添加的预标注建议")
            self.btnRevert.setEnabled(True)
        else:
            self.btnRevert.setText("恢复原始")
            self.btnRevert.setToolTip("清除该目标的人工/AI 修改并恢复 MCRec 原始预标注")
            has_overlay = self.project is not None and self.project.get_entry(item.id) is not None
            self.btnRevert.setEnabled(bool(has_overlay))
        self.btnDelete.setEnabled(bool(item is not None and item.is_extra and not self._ai_busy and not self._export_active))
        self.btnEditClass.setEnabled(item.kind == KIND_OBJECT and not self._ai_busy and not self._export_active)
        self.btnRejectSimilar.setEnabled(item.kind == KIND_OBJECT and not self._ai_busy and not self._export_active)
        self._refresh_joint_controls(item)

    def _joint_slot_count(self, item: ReviewItem) -> int:
        count = len(item.keypoints or [])
        if self.schema:
            count = max(count, self.schema.kpt_count)
        return count

    def _refresh_joint_controls(self, item: Optional[ReviewItem]) -> None:
        self.comboJoint.blockSignals(True)
        self.comboJoint.clear()
        is_skeleton = item is not None and item.kind == KIND_SKELETON
        self.lblJoint.setVisible(is_skeleton)
        self.comboJoint.setVisible(is_skeleton)
        self.btnPlaceJoint.setVisible(is_skeleton)
        if not is_skeleton:
            self.comboJoint.setEnabled(False)
            self.btnPlaceJoint.setEnabled(False)
            self.comboJoint.blockSignals(False)
            return
        first_missing = -1
        total = self._joint_slot_count(item)
        for index in range(total):
            point = item.keypoints[index] if item.keypoints and index < len(item.keypoints) else None
            name = self.schema.keypoint_name(index) if self.schema else f"关节 {index}"
            suffix = "（缺失）" if point is None else ""
            self.comboJoint.addItem(f"{index}: {name}{suffix}", index)
            if point is None and first_missing < 0:
                first_missing = index
        if first_missing >= 0:
            idx = self.comboJoint.findData(first_missing)
            if idx >= 0:
                self.comboJoint.setCurrentIndex(idx)
        self.comboJoint.setEnabled(True)
        self.btnPlaceJoint.setEnabled(True)
        self.comboJoint.blockSignals(False)

    def _on_place_joint_clicked(self) -> None:
        item = self._item_by_id(self.selected_id)
        if item is None or item.kind != KIND_SKELETON:
            return
        if self.canvas.placing_joint() is not None:
            self._cancel_placement()
            return
        index = self.comboJoint.currentData()
        if index is None:
            return
        self.canvas.begin_place_joint(item.id, int(index))
        name = self.schema.keypoint_name(int(index)) if self.schema else f"关节 {index}"
        self.lblStatus.setText(f"放置关节 {int(index)}: {name} —— 在图像上点击目标位置，Esc 取消")

    def _cancel_placement(self) -> None:
        cancelled = False
        if self.canvas.placing_joint() is not None:
            self.canvas.cancel_place_joint()
            cancelled = True
        if self.canvas.is_drawing_box():
            self.canvas.cancel_box_draw()
            cancelled = True
        if cancelled:
            self.lblStatus.setText("已取消当前操作")

    def _begin_tool(self, tool: str) -> None:
        if self._ai_busy or self.session is None or self.project is None or self.cam_id is None:
            self._on_tool_changed(self.canvas.current_tool())
            return
        if self.canvas.placing_joint() is not None:
            self.canvas.cancel_place_joint()
        self.canvas.begin_tool(tool)
        hints = {
            "select": "选择工具：拖动关节/框角/框内修改已有目标；左侧快捷栏可选择标注形状",
            "rect": "矩形框：在图像上按住左键拖拽绘制矩形，Esc 取消",
            "polygon": "多边形：左键依次加点（≥3 点），点起点/双击/回车/右键完成，Backspace 退点，Esc 取消",
            "rotated_box": "旋转框：依次点击起点、终点定边，再移动鼠标注宽度并点击完成，Esc 取消",
            "quad": "四边形：依次点击 4 个顶点，Esc 取消",
        }
        self.lblStatus.setText(hints.get(tool, "选择标注工具"))

    def _on_tool_changed(self, tool: str) -> None:
        button = self._tool_buttons.get(tool)
        if button is not None:
            button.setChecked(True)

    def _on_zoom_changed(self, percent: int) -> None:
        self.lblZoom.setText(f"缩放 {int(percent)}%")

    def _begin_add_box(self) -> None:
        self._begin_tool("rect")

    def _next_manual_class_name(self) -> str:
        return str(QSettings("ZAJX", "MocapAnnotation").value("mcrec/manual_class", "object") or "object")

    def _on_box_drawn(self, bbox) -> None:
        if self.session is None or self.project is None or self.cam_id is None:
            return
        try:
            x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
        except (TypeError, ValueError):
            return
        if x2 - x1 < 2.0 or y2 - y1 < 2.0:
            return
        self._add_manual_object([x1, y1, x2, y2], shape="box", polygon=None)

    def _on_shape_drawn(self, payload) -> None:
        if self.session is None or self.project is None or self.cam_id is None or not isinstance(payload, dict):
            return
        shape = str(payload.get("shape") or "box")
        if shape not in ("polygon", "rotated_box", "quad"):
            shape = "box"
        try:
            bbox = [float(v) for v in (payload.get("bbox") or [])[:4]]
        except (TypeError, ValueError):
            return
        if len(bbox) < 4 or bbox[2] - bbox[0] < 1.0 or bbox[3] - bbox[1] < 1.0:
            return
        points = payload.get("points") or []
        if shape != "box" and len(points) < 3:
            return
        self._add_manual_object(bbox, shape=shape, polygon=points)

    def _add_manual_object(self, bbox: list[float], shape: str = "box", polygon=None) -> None:
        if self.session is None or self.project is None or self.cam_id is None:
            return
        default_name = self._next_manual_class_name()
        shape_label = self.canvas.shape_label(shape) if shape != "box" else "物体"
        name, ok = QInputDialog.getText(self, "新增物体", f"{shape_label}类别名称:", text=default_name)
        name = (name or "").strip()
        if not ok or not name:
            self.lblStatus.setText("已取消新增物体")
            return
        frame_index, cam_id = self.frame_index, self.cam_id
        snapshot = self._snapshot_project()
        try:
            extra_id = self.project.add_extra(
                KIND_OBJECT,
                frame_index,
                cam_id,
                bbox,
                label=0,
                label_name=name,
                score=None,
                source="manual",
                shape=shape,
                polygon=polygon,
            )
        except ValueError as exc:
            self.lblStatus.setText(f"新增失败: {exc}")
            return
        self._commit_undo(snapshot, f"新增{self.canvas.shape_label(shape)}")
        QSettings("ZAJX", "MocapAnnotation").setValue("mcrec/manual_class", name)
        self._ensure_source_visible("manual")
        self._save_project()
        self._reload_view(keep_selection=True, select_id=extra_id)
        self._select_item(extra_id)
        extra = self._item_by_id(extra_id)
        self.lblStatus.setText(f"已新增{self.canvas.shape_label(shape)}：{extra.title if extra else name}（待确认）")

    def _edit_selected_class(self) -> None:
        item = self._item_by_id(self.selected_id)
        if item is None or item.kind != KIND_OBJECT or self.project is None:
            return
        current = item.class_name if item.class_name else f"class_{item.raw_label}"
        name, ok = QInputDialog.getText(self, "修改类别", "类别名称:", text=current)
        name = (name or "").strip()
        if not ok or not name:
            return
        snapshot = self._snapshot_project()
        self.project.apply_class_name(item.id, name)
        self._commit_undo(snapshot, "修改类别")
        self._save_project()
        self._reload_view(keep_selection=True, select_id=item.id)
        self.lblStatus.setText(f"已修改类别: {item.title} -> {name}")

    # ---------- undo / redo history ----------
    def _snapshot_project(self) -> Optional[dict]:
        if self.project is None:
            return None
        return copy.deepcopy(self.project.data)

    def _push_undo(self, snapshot: Optional[dict], label: str) -> None:
        if snapshot is None or self.project is None:
            return
        self._undo_stack.append({"label": label, "data": snapshot})
        if len(self._undo_stack) > self._history_limit:
            del self._undo_stack[: len(self._undo_stack) - self._history_limit]
        self._redo_stack.clear()
        self._update_history_buttons()

    def _ensure_vlm_undo_open(self) -> None:
        if self._vlm_undo_snapshot is None and self.project is not None:
            self._vlm_undo_snapshot = self._snapshot_project()

    def _flush_vlm_undo(self) -> None:
        snapshot = self._vlm_undo_snapshot
        self._vlm_undo_snapshot = None
        if snapshot is None or self.project is None:
            return
        if snapshot.get("revision") != self.project.data.get("revision"):
            self._push_undo(snapshot, "VLM 预审")

    def _commit_undo(self, snapshot: Optional[dict], label: str = "编辑") -> None:
        if snapshot is None or self.project is None:
            return
        # Preserve ordering when manual edits interleave with a background VLM review.
        self._flush_vlm_undo()
        self._push_undo(snapshot, label)

    def _update_history_buttons(self) -> None:
        if hasattr(self, "btnUndo"):
            self.btnUndo.setEnabled(bool(self._undo_stack))
        if hasattr(self, "btnRedo"):
            self.btnRedo.setEnabled(bool(self._redo_stack))

    def _restore_project_snapshot(self, snapshot: dict) -> None:
        if self.project is None:
            return
        self.project.data = copy.deepcopy(snapshot)
        self._save_project()
        if self.session is not None:
            self._reload_view(keep_selection=True)
        self._update_history_buttons()
        self._refresh_action_buttons()

    def _history_busy(self) -> bool:
        if self._ai_busy or self._export_active:
            return True
        if self._export_worker is not None and self._export_worker.isRunning():
            return True
        if self._batch_job is not None and self._batch_job.is_active():
            return True
        return False

    def _undo(self) -> None:
        if self.project is None or self.session is None:
            return
        if self._history_busy():
            self.lblStatus.setText("任务运行中，暂不能撤销")
            return
        self._flush_vlm_undo()
        if not self._undo_stack:
            self.lblStatus.setText("没有可撤销的操作")
            return
        entry = self._undo_stack.pop()
        self._redo_stack.append({"label": entry["label"], "data": copy.deepcopy(self.project.data)})
        self._restore_project_snapshot(entry["data"])
        self.lblStatus.setText(f"已撤销：{entry['label']}")

    def _redo(self) -> None:
        if self.project is None or self.session is None:
            return
        if self._history_busy():
            self.lblStatus.setText("任务运行中，暂不能重做")
            return
        self._flush_vlm_undo()
        if not self._redo_stack:
            self.lblStatus.setText("没有可重做的操作")
            return
        entry = self._redo_stack.pop()
        self._undo_stack.append({"label": entry["label"], "data": copy.deepcopy(self.project.data)})
        self._restore_project_snapshot(entry["data"])
        self.lblStatus.setText(f"已重做：{entry['label']}")

    def _commit_batch_undo(self) -> None:
        snapshot = self._batch_undo_snapshot
        self._batch_undo_snapshot = None
        if snapshot is None or self.project is None:
            return
        if snapshot.get("revision") != self.project.data.get("revision"):
            self._commit_undo(snapshot, "批量预标注")

    def _delete_selected(self) -> None:
        item = self._item_by_id(self.selected_id)
        if item is None:
            self.lblStatus.setText("未选中要删除的目标")
            return
        if not item.is_extra:
            self.lblStatus.setText("原始 MCIS 目标不能删除；如需撤销修改请用右侧“恢复原始”")
            return
        self._revert_selected()

    # ---------- edits and status ----------
    def _on_item_edited(self, obs_id: str, payload: dict) -> None:
        item = self._item_by_id(obs_id)
        if item is None or self.project is None:
            return
        snapshot = self._snapshot_project()
        try:
            bbox = payload.get("bbox")
            keypoints = payload.get("keypoints") if item.kind == KIND_SKELETON else None
            raw_keypoints = None
            if item.kind == KIND_SKELETON:
                raw_keypoints = pad_keypoints(item.raw_keypoints, len(keypoints or []))
            if item.is_extra and item.kind == KIND_OBJECT and (
                item.shape in ("polygon", "rotated_box", "quad")
                or payload.get("shape") in ("polygon", "rotated_box", "quad")
                or payload.get("polygon")
            ):
                self.project.apply_extra_shape(
                    obs_id,
                    bbox if bbox is not None else item.bbox,
                    polygon=payload.get("polygon"),
                    shape=payload.get("shape") or item.shape,
                )
            else:
                self.project.apply_geometry(
                    obs_id,
                    item.raw_bbox,
                    raw_keypoints,
                    bbox,
                    keypoints,
                    raw_has_keypoints=item.kind == KIND_SKELETON,
                )
        except (KeyError, TypeError, ValueError) as exc:
            self.lblStatus.setText(f"保存修改失败: {exc}")
            return
        self._commit_undo(snapshot, "修改几何")
        self._save_project()
        self._reload_view(keep_selection=True, select_id=obs_id)
        self.lblStatus.setText(f"已记录修改（{STATUS_LABELS[STATUS_PENDING]}）: {item.title}")

    # ---------- continuous review (triage) ----------
    def _continuous_enabled(self) -> bool:
        return bool(self.chkContinuous.isChecked())

    def _select_first_pending(self) -> bool:
        pending = [it for it in self._sorted_visible_items() if it.status == STATUS_PENDING]
        if not pending:
            return False
        self._select_item(pending[0].id)
        return True

    def _goto_view(self, frame_index: int, cam_id: int) -> None:
        if self.session is None or self.project is None or cam_id not in self.session.cameras:
            return
        self._cancel_placement()
        self.frame_index = max(0, min(self.session.total_frames - 1, int(frame_index)))
        self.cam_id = int(cam_id)
        self.selected_id = None
        self.project.set_ui_state(frame_index=self.frame_index, cam_id=self.cam_id)
        self._reload_view(keep_selection=False)

    @staticmethod
    def _review_complete_text(confirmed: int, rejected: int, hidden: int = 0) -> str:
        text = f"连续校对：本会话待确认项已全部处理完成（已确认 {confirmed} · 已弃用 {rejected}）"
        if hidden:
            text += f"；另有 {hidden} 个待确认被当前筛选隐藏"
        return text

    def _start_continuous_review(self, fresh: bool = False) -> None:
        if not self._continuous_enabled() or self.session is None or self.project is None or self.cam_id is None:
            return
        if fresh:
            view, confirmed, rejected, hidden = find_first_pending_view(
                self.session, self.project, self._visible_in_ui
            )
            if view is None:
                self.lblStatus.setText(self._review_complete_text(confirmed, rejected, hidden))
                return
            if view != (self.cam_id, self.frame_index):
                self._goto_view(view[1], view[0])
            self._select_first_pending()
            return
        if self._select_first_pending():
            return
        self._advance_to_next_pending_view()

    def _advance_to_next_pending_view(self, prefix: str = "") -> bool:
        """Jump to the next view with pending items (camera-major order, wraps around)."""
        view, confirmed, rejected, hidden = find_next_pending_view(
            self.session, self.project, self.cam_id, self.frame_index, self._visible_in_ui
        )
        if view is None:
            self.lblStatus.setText(prefix + self._review_complete_text(confirmed, rejected, hidden))
            return False
        self._goto_view(view[1], view[0])
        self._select_first_pending()
        pending_count = sum(1 for it in self._sorted_visible_items() if it.status == STATUS_PENDING)
        self.lblStatus.setText(
            prefix + f"连续校对：下一待确认视图 帧 {self.frame_index} · cam {self.cam_id}（待确认 {pending_count}）"
        )
        return True

    def _set_selected_status(self, status: str, advance: bool = True) -> None:
        item = self._item_by_id(self.selected_id)
        if item is None or self.project is None:
            return
        if item.status == status and status != STATUS_PENDING:
            return
        obs_id = item.id
        if status != STATUS_PENDING and self.project.get_status(obs_id) != item.status:
            # Background task (e.g. VLM pre-review) changed this item after the view was loaded.
            self._reload_view(keep_selection=True, select_id=obs_id)
            self.lblStatus.setText("该目标状态已被后台任务更新，已刷新视图，请核对后再操作")
            return
        snapshot = self._snapshot_project()
        self.project.apply_status(obs_id, status)
        self._commit_undo(snapshot, f"标记为{STATUS_LABELS.get(status, status)}")
        self._save_project()
        if status == STATUS_PENDING:
            self._reload_view(keep_selection=True, select_id=obs_id)
            self.lblStatus.setText(f"已重置为待确认: {item.title}")
            return
        batch_note = ""
        if status == STATUS_REJECTED and item.kind == KIND_OBJECT:
            batch_count = self._maybe_suggest_similar_after_reject(item)
            if batch_count:
                batch_note = f"；已批量弃用同位置相似误检 {batch_count} 个"

        # Move to the next pending item in this camera/frame after a review decision.
        self._reload_view(keep_selection=True, select_id=obs_id)
        label = STATUS_LABELS.get(status, status)
        next_id = None
        if advance:
            pending = [it.id for it in self._sorted_visible_items() if it.status == STATUS_PENDING]
            next_id = pending[0] if pending else None
        if next_id is not None:
            self._select_item(next_id)
            self.lblStatus.setText(f"已标记为{label}: {item.title}{batch_note}；下一项: {self._item_by_id(next_id).title}")
            return
        if advance and self._continuous_enabled():
            self._advance_to_next_pending_view(f"已标记为{label}: {item.title}{batch_note}；")
            return
        self._select_item(obs_id)
        self.lblStatus.setText(f"已标记为{label}: {item.title}{batch_note}；本相机当前帧已无待确认项")

    # ---------- bulk reject same-position false positives ----------
    def _similar_matches_for(self, ref_item) -> tuple[list[dict], list[dict], list[dict]]:
        """Return (pending, confirmed, rejected) object boxes similar to ref_item in the current camera."""
        if self.session is None or self.project is None or self.cam_id is None:
            return [], [], []
        matches = find_similar_objects(
            self.session, self.project, int(self.cam_id), list(ref_item.bbox)
        )
        pending = [m for m in matches if m["status"] == STATUS_PENDING]
        confirmed = [m for m in matches if m["status"] == STATUS_CONFIRMED]
        rejected = [m for m in matches if m["status"] == STATUS_REJECTED]
        return pending, confirmed, rejected

    def _preview_similar_reject_text(self, ref_item, pending: list[dict], confirmed: list[dict], rejected: list[dict]) -> str:
        b = [float(v) for v in ref_item.bbox[:4]]
        frames = sorted({m["frame_index"] for m in pending})
        sample_frames = ", ".join(str(x) for x in frames[:10]) + (" …" if len(frames) > 10 else "")
        return "\n".join(
            [
                f"参考框：{ref_item.title}（cam {self.cam_id}）",
                f"位置：({min(b[0], b[2]):.0f}, {min(b[1], b[3]):.0f}) – ({max(b[0], b[2]):.0f}, {max(b[1], b[3]):.0f})，"
                f"大小 {abs(b[2] - b[0]):.0f}×{abs(b[3] - b[1]):.0f} 像素",
                f"同相机、同位置相似的待确认框：{len(pending)} 个，跨 {len(frames)} 帧（示例帧号：{sample_frames or '无'}）",
                f"相似但不会被修改：已确认 {len(confirmed)} 个；已弃用 {len(rejected)} 个",
                "",
                "是否将上述待确认相似框全部标记为「已弃用」？（整批一步 Ctrl+Z 可撤销）",
            ]
        )

    def _batch_reject_items(self, ids: list[str]) -> int:
        if self.project is None or not ids:
            return 0
        snapshot = self._snapshot_project()
        changed = 0
        for obs_id in ids:
            if self.project.get_status(obs_id) == STATUS_PENDING:
                self.project.apply_status(obs_id, STATUS_REJECTED)
                changed += 1
        if changed:
            self._commit_undo(snapshot, "批量弃用同位置误检")
            self._save_project()
        return changed

    def _batch_reject_similar_to(self, ref_item, interactive: bool = True) -> int:
        if self.project is None or self.session is None or self.cam_id is None:
            return 0
        pending, confirmed, rejected = self._similar_matches_for(ref_item)
        if not pending:
            if interactive:
                QMessageBox.information(
                    self,
                    "批量弃用同位置误检",
                    f"没有找到待确认的同位置相似框。\n（已确认 {len(confirmed)} 个、已弃用 {len(rejected)} 个相似框不会被修改）",
                )
            return 0
        if interactive:
            reply = QMessageBox.question(
                self,
                "批量弃用同位置误检",
                self._preview_similar_reject_text(ref_item, pending, confirmed, rejected),
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return 0
        changed = self._batch_reject_items([m["id"] for m in pending])
        if changed:
            self._reload_view(keep_selection=True)
            self.lblStatus.setText(
                f"已批量弃用 {changed} 个同位置相似误检（cam {self.cam_id}）；已确认相似框未改动，Ctrl+Z 可撤销"
            )
        return changed

    def _on_batch_reject_similar(self) -> None:
        item = self._item_by_id(self.selected_id)
        if item is None or item.kind != KIND_OBJECT or self.project is None:
            self.lblStatus.setText("请先选中一个物体框，再批量弃用同位置相似误检")
            return
        self._batch_reject_similar_to(item, interactive=True)

    def _maybe_suggest_similar_after_reject(self, ref_item) -> int:
        """After a manual object reject, offer to reject the remaining similar pending boxes."""
        if self.project is None or self.session is None or ref_item.kind != KIND_OBJECT:
            return 0
        pending, confirmed, rejected = self._similar_matches_for(ref_item)
        if len(rejected) < 2 or len(pending) < 3:
            return 0
        reply = QMessageBox.question(
            self,
            "批量弃用同位置误检",
            f"检测到同一位置的重复误检（cam {self.cam_id}）：该位置已有 {len(rejected)} 个相似框被弃用。\n\n"
            + self._preview_similar_reject_text(ref_item, pending, confirmed, rejected),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return 0
        return self._batch_reject_items([m["id"] for m in pending])

    def _confirm_all_in_camera(self, skip_dialog: bool = False) -> None:
        if self.project is None:
            return
        targets = [item for item in self.items if item.status != STATUS_REJECTED]
        if not targets:
            self.lblStatus.setText("当前相机本帧没有可确认的目标")
            return
        if not skip_dialog:
            reply = QMessageBox.question(
                self,
                "确认本相机本帧全部目标",
                f"将当前帧 cam {self.cam_id} 下 {len(targets)} 个骨架/物体的全部预标注确认为真值（不改动几何）。是否继续？",
            )
            if reply != QMessageBox.Yes:
                return
        snapshot = self._snapshot_project()
        changed = 0
        for item in targets:
            if item.status != STATUS_CONFIRMED:
                self.project.apply_status(item.id, STATUS_CONFIRMED)
                changed += 1
        if changed:
            self._commit_undo(snapshot, "确认本帧全部目标")
        self._save_project()
        self._reload_view(keep_selection=True, select_id=self.selected_id)
        self.lblStatus.setText(f"已确认本相机本帧 {changed} 个目标")

    def _revert_selected(self) -> None:
        item = self._item_by_id(self.selected_id)
        if item is None or self.project is None:
            return
        if item.is_extra:
            if item.status == STATUS_CONFIRMED:
                reply = QMessageBox.question(
                    self,
                    "删除已确认建议",
                    f"“{item.title}”已标记为已确认，删除后无法恢复为真值。是否继续？",
                )
                if reply != QMessageBox.Yes:
                    return
            snapshot = self._snapshot_project()
            self.project.remove_extra(item.id)
            self._commit_undo(snapshot, "删除建议")
            self._save_project()
            self.selected_id = None
            self.canvas.set_selected(None)
            self._reload_view(keep_selection=False)
            self._select_item(None)
            self.lblStatus.setText(f"已删除预标注建议: {item.title}")
            return
        obs_id = item.id
        snapshot = self._snapshot_project()
        self.project.reset_item(obs_id)
        self._commit_undo(snapshot, "恢复原始")
        self._save_project()
        self._reload_view(keep_selection=True, select_id=obs_id)
        self.lblStatus.setText(f"已恢复 MCRec 原始预标注: {item.title}")

    # ---------- action availability ----------
    def _refresh_action_buttons(self) -> None:
        has_session = self.session is not None and self.project is not None
        export_running = self._export_active or (self._export_worker is not None and self._export_worker.isRunning())
        can_export = bool(has_session and not export_running and not self._ai_busy)
        can_ai = bool(has_session and not export_running and not self._ai_busy)
        self.btnExportDetect.setEnabled(can_export)
        self.btnExportPose.setEnabled(can_export)
        self.btnDtw.setEnabled(bool(has_session and not export_running and not self._ai_busy))
        self.btnSapiens.setEnabled(can_ai)
        self.btnLocate.setEnabled(can_ai)
        self.btnYoloDetect.setEnabled(can_ai)
        self.btnYoloPose.setEnabled(can_ai)
        self.btnRtmPose.setEnabled(can_ai)
        self.btnBatchPrelabel.setEnabled(can_ai)
        self.btnVlmReview.setEnabled(
            bool(has_session and not export_running and ((not self._ai_busy) or self._vlm_running()))
        )
        self.btnTrainYolo.setEnabled(bool(can_ai or self._train_dialog is not None))
        self.btnAddBox.setEnabled(can_ai)
        self.btnFirstData.setEnabled(can_ai)
        self.btnPrevData.setEnabled(can_ai)
        self.btnNextData.setEnabled(can_ai)
        item = self._item_by_id(self.selected_id)
        self.btnEditClass.setEnabled(bool(can_ai and item is not None and item.kind == KIND_OBJECT))
        self.btnRejectSimilar.setEnabled(bool(can_ai and item is not None and item.kind == KIND_OBJECT))
        for button in self._tool_buttons.values():
            button.setEnabled(can_ai)
        if not can_ai and self.canvas.is_drawing_box():
            self.canvas.cancel_box_draw()
        self.btnSave.setEnabled(bool(has_session and not export_running))
        self.btnDelete.setEnabled(bool(item is not None and item.is_extra and not self._ai_busy and not self._export_active))
        self.editQuery.setEnabled(can_ai)
        self.btnModelConfig.setEnabled(not self._ai_busy and not export_running)
        self._update_model_service_controls()

    def _set_ai_busy(self, busy: bool) -> None:
        self._ai_busy = bool(busy)
        self._refresh_action_buttons()

    # ---------- YOLO export ----------
    def _export_yolo(self, task: str) -> None:
        if self.session is None or self.project is None:
            return
        if self._batch_job is not None and self._batch_job.is_active():
            self.lblStatus.setText("批量预标注运行中，请完成或取消后再导出。")
            return
        if self._export_worker is not None and self._export_worker.isRunning():
            self.lblStatus.setText("当前已有导出任务在运行，请稍候。")
            return
        if not self._save_project():
            QMessageBox.warning(self, "导出前保存失败", "无法保存当前校对项目，已取消导出。")
            return

        settings = QSettings("ZAJX", "MocapAnnotation")
        try:
            last_ratio = float(settings.value("mcrec/val_ratio", 0.2) or 0.2)
        except (TypeError, ValueError):
            last_ratio = 0.2
        val_ratio, ok = QInputDialog.getDouble(
            self,
            "验证集比例",
            "按帧号末尾留出的验证集比例（0 = 全部训练；单帧时无法形成验证集）:",
            last_ratio,
            0.0,
            0.9,
            2,
        )
        if not ok:
            return
        settings.setValue("mcrec/val_ratio", val_ratio)
        start_dir = str(settings.value("mcrec/export_dir", "") or "")
        if not start_dir or not os.path.isdir(start_dir):
            start_dir = os.path.dirname(self.session.root)
        base_dir = QFileDialog.getExistingDirectory(self, "选择导出目标文件夹（将在其中创建数据集子目录）", start_dir)
        if not base_dir:
            return
        task_tag = "yolo_pose" if task == "pose" else "yolo_detect"
        target_dir = os.path.join(base_dir, f"{self.session.name}_{task_tag}")
        overwrite = False
        if os.path.isfile(target_dir):
            QMessageBox.warning(self, "无法导出", f"目标路径是一个文件而不是文件夹:\n{target_dir}")
            return
        if os.path.isdir(target_dir) and os.listdir(target_dir):
            task_name = "YOLO 姿态" if task == "pose" else "YOLO 检测"
            reply = QMessageBox.question(
                self,
                "覆盖已有导出",
                f"导出目录已存在:\n{target_dir}\n\n继续将清空该目录中本工具生成的 images/、labels/ 和 data*.yaml 后重新导出"
                f"（不会删除其他文件；若存在其他文件将中止）。\n\n任务: {task_name}",
            )
            if reply != QMessageBox.Yes:
                return
            overwrite = True

        settings.setValue("mcrec/export_dir", base_dir)
        self._export_active = True
        self._refresh_action_buttons()
        dialog = QProgressDialog("准备导出 YOLO 数据集...", "", 0, 100, self)
        dialog.setWindowTitle("导出 YOLO 数据集")
        dialog.setCancelButton(None)
        dialog.setWindowModality(Qt.WindowModal)
        dialog.setMinimumDuration(0)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        dialog.setValue(0)
        dialog.show()
        self._export_dialog = dialog

        worker = _YoloExportWorker(
            session_dir=self.session.root,
            project_path=self.project.path,
            out_dir=target_dir,
            task=task,
            schema=self.schema,
            overwrite=overwrite,
            val_ratio=val_ratio,
            visible_threshold=0.5,
            parent=self,
        )
        worker.progress.connect(self._on_export_progress)
        worker.succeeded.connect(self._on_export_succeeded)
        worker.failed.connect(self._on_export_failed)
        self._export_worker = worker
        self.lblStatus.setText(f"正在导出 {('YOLO 姿态' if task == 'pose' else 'YOLO 检测')} 数据集: {target_dir}")
        worker.start()

    def _on_export_progress(self, done: int, total: int, message: str) -> None:
        if self._export_dialog is None:
            return
        percent = int(max(0, min(100, round(done * 100.0 / max(1, total)))))
        self._export_dialog.setValue(percent)
        self._export_dialog.setLabelText(message)

    def _finish_export_ui(self) -> None:
        dialog = self._export_dialog
        self._export_dialog = None
        if dialog is not None:
            dialog.close()
            dialog.deleteLater()
        worker = self._export_worker
        self._export_worker = None
        self._export_active = False
        if worker is not None:
            worker.deleteLater()
        self._refresh_action_buttons()

    def _on_export_succeeded(self, result: ExportResult) -> None:
        self._finish_export_ui()
        try:
            record_export(
                result,
                self.session.name if self.session is not None else "",
                self.schema.id if self.schema is not None else "",
            )
        except OSError as exc:
            self.lblStatus.setText(f"已导出但写入导出注册表失败: {exc}")
        else:
            self.lblStatus.setText(f"已导出 YOLO 数据集并登记到训练平台: {result.out_dir}")
        QMessageBox.information(self, "导出完成", self._format_export_result(result))

    def _on_export_failed(self, message: str) -> None:
        self._finish_export_ui()
        self.lblStatus.setText(f"导出失败: {message}")
        QMessageBox.warning(self, "导出失败", message)

    @staticmethod
    def _format_export_result(result: ExportResult) -> str:
        task_name = "YOLO 姿态" if result.task == "pose" else "YOLO 检测"
        lines = [
            f"{task_name} 数据集导出完成",
            "",
            f"导出目录: {result.out_dir}",
            f"配置文件: {result.yaml_path}",
            f"训练图像: {result.train_images}    验证图像: {result.val_images}",
            f"目标实例: {result.instances}    涉及帧数: {result.exported_frames}",
            f"划分方式: 按帧号时间留出 {int(round(result.val_ratio * 100))}% 末尾帧作为验证集（验证帧 {result.val_frames} 个）",
        ]
        if result.kpt_shape:
            lines.append(f"关键点形状: {result.kpt_shape[0]} 点 × 3（kpt_shape）")
        if result.class_names:
            lines.append(f"类别: {', '.join(f'{i}:{name}' for i, name in enumerate(result.class_names))}")
        if result.skipped_items or result.missing_images:
            lines.append(f"跳过无效目标: {result.skipped_items}    缺少图像: {result.missing_images}")
        lines.extend(
            [
                "",
                "仅包含已确认真值（待确认/已弃用不导出）。",
                "可在训练平台中选择该目录下的 data.yaml / data-pose.yaml 作为数据集配置。",
            ]
        )
        return "\n".join(lines)

    # ---------- AI pre-annotation ----------
    def _on_model_status(self, text: str) -> None:
        self.lblStatus.setText(text)
        self._update_model_service_controls()

    def _open_model_config(self) -> None:
        if self._ai_busy or self._export_active or (self._export_worker is not None and self._export_worker.isRunning()):
            return
        self.runtime_manager.device = (self.model_settings.device or "cuda:0").strip() or "cuda:0"
        dialog = ModelConfigDialog(
            self.runtime_manager,
            self.model_settings,
            self._apply_runtime_settings,
            controller=self.runtime_tasks,
            parent=self,
        )
        try:
            dialog.exec()
        finally:
            dialog.deleteLater()

    def _apply_runtime_settings(self, settings) -> None:
        if self.model_service is not None:
            self.model_service.stop(silent=True)
        self.model_settings = settings
        self.runtime_manager.device = (settings.device or "cuda:0").strip() or "cuda:0"
        try:
            save_model_settings(settings)
        except OSError as exc:
            QMessageBox.warning(self, "保存模型配置失败", str(exc))
            return
        self._refresh_action_buttons()
        self._update_model_service_controls()
        self.lblStatus.setText("模型配置已更新并保存到 runs/mcrec_models.json")

    # ---------- background runtime tasks ----------
    def _runtime_button_default_tooltip(self) -> str:
        return "下载/安装/卸载模型，或为每个模型选择本地权重（运行环境自动管理，无需手动配置）"

    def _on_runtime_task_progress(self, done: int, total: int, message: str) -> None:
        self.lblStatus.setText(f"后台模型任务：{message}")
        button = getattr(self, "btnModelConfig", None)
        if button is not None and self.runtime_tasks.is_busy():
            pct = self.runtime_tasks.progress_percent()
            button.setText(f"模型配置（{pct}%）")
            button.setToolTip(
                f"后台任务进行中：{message}\n点击打开模型配置查看进度或取消（关闭弹窗不会中断任务）"
            )

    def _on_runtime_busy_changed(self, busy: bool) -> None:
        button = getattr(self, "btnModelConfig", None)
        if button is None:
            return
        if busy:
            button.setText("模型配置（任务中）")
            last_message = self.runtime_tasks.last_progress()[2]
            button.setToolTip(
                f"后台任务进行中：{last_message or self.runtime_tasks.current_title()}\n"
                "点击打开模型配置查看进度或取消（关闭弹窗不会中断任务）"
            )
        else:
            button.setText("模型配置")
            button.setToolTip(self._runtime_button_default_tooltip())

    def _on_runtime_task_succeeded(self, action: str, result) -> None:
        title = ""
        if isinstance(result, dict):
            title = str(result.get("title") or "")
        if action == "install_bundle":
            message = f"后台模型任务完成：{title or '模型'} 已安装并通过自检"
        elif action == "install_base":
            message = "后台模型任务完成：共享运行环境已安装"
        elif action == "install_addon":
            message = "后台模型任务完成：RTM 姿态运行组件已安装"
        elif action == "uninstall_bundle":
            message = "后台模型任务完成：模型已卸载"
        elif action == "uninstall_base":
            message = "后台模型任务完成：共享运行环境已卸载"
        else:
            message = "后台模型任务完成"
        self.lblStatus.setText(message)
        self._update_model_service_controls()

    def _on_runtime_task_failed(self, action: str, message: str) -> None:
        first_line = (message or "").splitlines()[0] if message else "未知错误"
        self.lblStatus.setText(f"后台模型任务失败/取消：{first_line}")

    # ---------- model service / GPU protection ----------
    def _update_model_service_controls(self) -> None:
        button = getattr(self, "btnStopModel", None)
        if button is None or self.model_service is None:
            return
        active_fn = getattr(self.model_service, "active_provider", None)
        active = bool(active_fn()) if active_fn is not None else False
        batch_active = self._batch_job is not None and self._batch_job.is_active()
        button.setEnabled(bool(active and not batch_active))
        if active:
            provider = active_fn() or ""
            label = ModelService._provider_label(provider)
            button.setToolTip(
                f"当前已加载 {label}。点击立即停止模型进程并释放显存（不关闭软件，不影响其他训练任务）。\n"
                "单帧推理后若勾选“单帧后释放显存”会自动执行同样操作。"
            )
        else:
            button.setToolTip(
                "停止当前加载的外部模型进程并释放显存（不关闭软件，不终止其他进程/训练任务）；\n"
                "单帧推理后默认已自动释放，批量预标注请用进度窗口取消。"
            )

    def _stop_current_model(self) -> None:
        if self._batch_job is not None and self._batch_job.is_active():
            self.lblStatus.setText("批量预标注运行中：请在批量进度窗口点击“取消”，会停止模型并保存已完成结果。")
            return
        if self.model_service is not None:
            self.model_service.stop(silent=True)
        if self._ai_busy:
            self._set_ai_busy(False)
        self._update_model_service_controls()
        self.lblStatus.setText("已停止模型服务并释放显存（未关闭软件，不影响其他训练任务）")

    def _maybe_auto_release_model(self) -> None:
        chk = getattr(self, "chkAutoRelease", None)
        if chk is not None and chk.isChecked() and self.model_service is not None:
            self.model_service.stop(silent=True)
        self._update_model_service_controls()

    def _ensure_gpu_budget(self, provider: str) -> bool:
        if self.model_service is not None:
            active_fn = getattr(self.model_service, "active_provider", None)
            if active_fn is None:
                return True  # test doubles / non-managed services
            active = active_fn()
            if active == provider:
                return True
            if active is not None:
                self.model_service.stop(silent=True)
                self._update_model_service_controls()
        warning = check_vram_before_load(self.model_settings.device or "cuda:0", provider)
        if warning:
            self.lblStatus.setText("当前显存余量不足，已取消启动该模型以保护训练任务；可稍后重试或将推理设备改为 cpu。")
            QMessageBox.warning(self, "显存保护", warning)
            return False
        return True

    @staticmethod
    def _oom_hint(message: str) -> str:
        lower = (message or "").lower()
        if "out of memory" in lower or "cuda error: out of memory" in lower or "cuda oom" in lower:
            return (
                message
                + "\n\n模型进程已退出，不会影响其他训练任务；可释放显存后重试，或把推理设备改为 cpu 使用 RTMO/RTMPose/RTMW。"
            )
        return message

    def _parse_locate_categories(self, raw: str) -> list[str]:
        return parse_query_categories(raw)

    def _open_locateanything_dialog(self) -> None:
        if self._ai_busy or self.session is None or self.project is None or self.cam_id is None:
            return
        if self._export_active or (self._export_worker is not None and self._export_worker.isRunning()):
            return
        dialog = LocateAnythingDialog(self.editQuery.text(), self)
        try:
            if dialog.exec() != QDialog.Accepted:
                return
            categories = dialog.categories()
        finally:
            dialog.deleteLater()
        if not categories:
            return
        query = "</c>".join(categories)
        self.editQuery.setText(query)
        QSettings("ZAJX", "MocapAnnotation").setValue("mcrec/locate_query", query)
        self._run_locateanything_current(categories)

    def _run_sapiens2_current(self) -> None:
        if self._ai_busy or self.session is None or self.project is None or self.cam_id is None:
            return
        instances, snapshot = prepare_sapiens2_request(self.items, self.project)
        if not instances:
            QMessageBox.information(
                self,
                "Sapiens2 预标注",
                "当前相机本帧没有“待确认”的骨架目标。已确认或已弃用的目标不会被覆盖。",
            )
            return
        image_path = self.session.image_path(self.cam_id, self.frame_index)
        if not os.path.isfile(image_path):
            QMessageBox.warning(self, "Sapiens2 预标注", f"当前相机帧图像不存在:\n{image_path}")
            return
        if not self._ensure_gpu_budget("sapiens2"):
            return
        frame_index, cam_id = self.frame_index, self.cam_id
        payload = {"image_path": image_path, "instances": instances}
        self._set_ai_busy(True)
        self.lblStatus.setText("正在请求 Sapiens2 重标当前帧当前相机的待确认骨架...")
        try:
            self.model_service.request(
                "sapiens2",
                payload,
                lambda result: self._apply_sapiens2_result(snapshot, result, frame_index, cam_id),
                lambda message: self._on_ai_failed("Sapiens2 预标注", message),
            )
        except Exception as exc:
            self._set_ai_busy(False)
            QMessageBox.warning(self, "无法启动 Sapiens2", str(exc))

    def _apply_sapiens2_result(self, snapshot: dict, result, frame_index: int, cam_id: int) -> None:
        history_snapshot = self._snapshot_project()
        try:
            applied, skipped = apply_sapiens2_result(self.project, snapshot, result)
        except ValueError as exc:
            self._on_ai_failed("Sapiens2 预标注", str(exc))
            return
        if applied:
            self._commit_undo(history_snapshot, "Sapiens2 重标")
            self._ensure_relabel_display_sources("sapiens2")
            self._save_project()
        if self.session is not None and self.frame_index == frame_index and self.cam_id == cam_id:
            self._reload_view(keep_selection=True)
        self._set_ai_busy(False)
        message = f"Sapiens2 已重标 {applied} 个待确认骨架（粉色），请人工校对后确认"
        if skipped:
            message += f"（跳过已确认/已弃用 {skipped} 个）"
        self.lblStatus.setText(message)
        self._maybe_auto_release_model()

    def _run_locateanything_current(self, categories: Optional[list[str]] = None) -> None:
        if self._ai_busy or self.session is None or self.project is None or self.cam_id is None:
            return
        if categories is None:
            categories = self._parse_locate_categories(self.editQuery.text())
        if not categories:
            QMessageBox.information(self, "LocateAnything3B 预标注", "请输入至少一个查询类别，例如：person</c>box")
            return
        image_path = self.session.image_path(self.cam_id, self.frame_index)
        if not os.path.isfile(image_path):
            QMessageBox.warning(self, "LocateAnything3B 预标注", f"当前相机帧图像不存在:\n{image_path}")
            return
        if not self._ensure_gpu_budget("locateanything"):
            return
        QSettings("ZAJX", "MocapAnnotation").setValue("mcrec/locate_query", self.editQuery.text().strip())
        frame_index, cam_id = self.frame_index, self.cam_id
        payload = {"image_path": image_path, "categories": categories}
        self._set_ai_busy(True)
        self.lblStatus.setText("正在请求 LocateAnything3B 检测当前帧当前相机的物体...")
        try:
            self.model_service.request(
                "locateanything",
                payload,
                lambda result: self._apply_locateanything_result(result, frame_index, cam_id, categories),
                lambda message: self._on_ai_failed("LocateAnything3B 预标注", message),
            )
        except Exception as exc:
            self._set_ai_busy(False)
            QMessageBox.warning(self, "无法启动 LocateAnything3B", str(exc))

    def _apply_locateanything_result(self, result, frame_index: int, cam_id: int, categories: list[str]) -> None:
        history_snapshot = self._snapshot_project()
        try:
            added, removed = apply_locateanything_result(self.project, result, frame_index, cam_id, categories)
        except ValueError as exc:
            self._on_ai_failed("LocateAnything3B 预标注", str(exc))
            return
        if added or removed:
            self._commit_undo(history_snapshot, "LocateAnything3B 粗标")
        if added:
            self._ensure_source_visible("locateanything")
            self._save_project()
        if self.session is not None and self.frame_index == frame_index and self.cam_id == cam_id:
            self._reload_view(keep_selection=True)
        message = f"LocateAnything3B 已添加 {added} 个物体建议（紫色，待确认）"
        if removed:
            message += f"，替换旧待确认建议 {removed} 个"
        self.lblStatus.setText(message)
        self._set_ai_busy(False)
        self._maybe_auto_release_model()

    def _run_yolo_current(self, task: str) -> None:
        if self._ai_busy or self.session is None or self.project is None or self.cam_id is None:
            return
        provider = "yolo_detect" if task == "detect" else "yolo_pose"
        task_label = "YOLO 检测" if task == "detect" else "YOLO 姿态"
        image_path = self.session.image_path(self.cam_id, self.frame_index)
        if not os.path.isfile(image_path):
            QMessageBox.warning(self, f"{task_label} 预标注", f"当前相机帧图像不存在:\n{image_path}")
            return
        if not self._ensure_gpu_budget(provider):
            return
        frame_index, cam_id = self.frame_index, self.cam_id
        payload = {"image_path": image_path}
        self._set_ai_busy(True)
        self.lblStatus.setText(f"正在请求 {task_label} 预标注当前帧当前相机...")
        try:
            self.model_service.request(
                provider,
                payload,
                lambda result: self._apply_yolo_result(task, result, frame_index, cam_id),
                lambda message: self._on_ai_failed(f"{task_label} 预标注", message),
            )
        except Exception as exc:
            self._set_ai_busy(False)
            QMessageBox.warning(self, f"无法启动 {task_label}", str(exc))

    def _apply_yolo_result(self, task: str, result, frame_index: int, cam_id: int) -> None:
        title = "YOLO 检测 预标注" if task == "detect" else "YOLO 姿态 预标注"
        history_snapshot = self._snapshot_project()
        try:
            if task == "detect":
                added, removed = apply_yolo_detect_result(self.project, result, frame_index, cam_id)
                skipped = 0
                noun = "物体建议"
            else:
                added, removed, skipped = apply_yolo_pose_result(self.project, result, frame_index, cam_id)
                noun = "骨架建议"
        except ValueError as exc:
            self._on_ai_failed(title, str(exc))
            return
        if added or removed:
            self._commit_undo(history_snapshot, "YOLO 检测预标注" if task == "detect" else "YOLO 姿态预标注")
        if added:
            self._ensure_source_visible("yolo_detect" if task == "detect" else "yolo_pose")
            self._save_project()
        if self.session is not None and self.frame_index == frame_index and self.cam_id == cam_id:
            self._reload_view(keep_selection=True)
        message = f"{title.strip()}已添加 {added} 个{noun}（待确认）"
        if removed:
            message += f"，替换旧待确认建议 {removed} 个"
        if skipped:
            message += f"，跳过无效 {skipped} 个"
        self.lblStatus.setText(message)
        self._set_ai_busy(False)
        self._maybe_auto_release_model()

    def _run_rtm_pose_current(self, provider: str) -> None:
        if self._ai_busy or self.session is None or self.project is None or self.cam_id is None:
            return
        provider_label = {"rtmo": "RTMO", "rtmpose": "RTMPose", "rtmw": "RTMW"}.get(provider, provider)
        image_path = self.session.image_path(self.cam_id, self.frame_index)
        if not os.path.isfile(image_path):
            QMessageBox.warning(self, f"{provider_label} 预标注", f"当前相机帧图像不存在:\n{image_path}")
            return
        if provider == "rtmo":
            snapshot = prepare_rtmo_snapshot(self.items, self.project)
            payload = {"image_path": image_path}
            busy_text = "正在请求 RTMO 检测并重标当前帧当前相机（CUDA 优先，显存不足会提示）..."
        else:
            instances, snapshot = prepare_sapiens2_request(self.items, self.project)
            if not instances:
                QMessageBox.information(
                    self,
                    f"{provider_label} 预标注",
                    "当前相机本帧没有“待确认”的骨架目标。已确认或已弃用的目标不会被覆盖。",
                )
                return
            payload = {"image_path": image_path, "instances": instances}
            busy_text = f"正在请求 {provider_label} 重标当前帧当前相机（CUDA 优先，显存不足会提示）..."
        if not self._ensure_gpu_budget(provider):
            return
        frame_index, cam_id = self.frame_index, self.cam_id
        self._set_ai_busy(True)
        self.lblStatus.setText(busy_text)
        try:
            if provider == "rtmo":
                callback = lambda result: self._apply_rtmo_result(snapshot, result, frame_index, cam_id)
            else:
                callback = lambda result: self._apply_rtm_pose_result(provider, snapshot, result, frame_index, cam_id)
            self.model_service.request(
                provider,
                payload,
                callback,
                lambda message: self._on_ai_failed(f"{provider_label} 预标注", message),
            )
        except Exception as exc:
            self._set_ai_busy(False)
            QMessageBox.warning(self, f"无法启动 {provider_label}", str(exc))

    def _apply_rtm_pose_result(self, provider: str, snapshot: dict, result, frame_index: int, cam_id: int) -> None:
        provider_label = {"rtmpose": "RTMPose", "rtmw": "RTMW"}.get(provider, provider)
        history_snapshot = self._snapshot_project()
        try:
            applied, skipped = apply_sapiens2_result(self.project, snapshot, result, source=provider)
        except ValueError as exc:
            self._on_ai_failed(f"{provider_label} 预标注", str(exc))
            return
        if applied:
            self._commit_undo(history_snapshot, f"{provider_label} 重标")
            self._ensure_relabel_display_sources(provider)
            self._save_project()
        if self.session is not None and self.frame_index == frame_index and self.cam_id == cam_id:
            self._reload_view(keep_selection=True)
        self._set_ai_busy(False)
        message = f"{provider_label} 已重标 {applied} 个待确认骨架，请人工校对后确认"
        if skipped:
            message += f"（跳过已确认/已弃用 {skipped} 个）"
        self.lblStatus.setText(message)
        self._maybe_auto_release_model()

    def _apply_rtmo_result(self, snapshot: dict, result, frame_index: int, cam_id: int) -> None:
        history_snapshot = self._snapshot_project()
        try:
            updated, added, removed, skipped = apply_rtmo_result(
                self.project, snapshot, result, frame_index, cam_id
            )
        except ValueError as exc:
            self._on_ai_failed("RTMO 预标注", str(exc))
            return
        if updated or added or removed:
            self._commit_undo(history_snapshot, "RTMO 重标")
            if updated:
                self._ensure_relabel_display_sources("rtmo")
            else:
                self._ensure_source_visible("rtmo")
            self._save_project()
        if self.session is not None and self.frame_index == frame_index and self.cam_id == cam_id:
            self._reload_view(keep_selection=True)
        self._set_ai_busy(False)
        message = f"RTMO 已重标 {updated} 个待确认骨架，新增 {added} 个骨架建议（待确认）"
        if removed:
            message += f"，替换旧 RTMO 建议 {removed} 个"
        if skipped:
            message += f"（跳过已确认/已弃用 {skipped} 个）"
        self.lblStatus.setText(message)
        self._maybe_auto_release_model()

    def _on_ai_failed(self, title: str, message: str) -> None:
        self._set_ai_busy(False)
        friendly = self._oom_hint(message)
        self.lblStatus.setText(f"{title}失败: {friendly.splitlines()[0]}")
        QMessageBox.warning(self, f"{title}失败", friendly)
        self._maybe_auto_release_model()

    def _open_dtw_dialog(self) -> None:
        if self.session is None or self.project is None or self._ai_busy:
            return
        if self._export_active or (self._export_worker is not None and self._export_worker.isRunning()):
            return
        self._save_project()
        dialog = DtwDialog(
            self.session,
            self.project,
            self.schema,
            current_frame=self.frame_index,
            selected_item=self._item_by_id(self.selected_id),
            parent=self,
        )
        try:
            dialog.exec()
        finally:
            dialog.deleteLater()
            self._refresh_action_buttons()
            self.lblStatus.setText(f"DTW 动作片段已更新: 当前 {len(self.project.actions)} 个片段")

    # ---------- batch AI pre-annotation ----------
    def _open_batch_dialog(self) -> None:
        if self._ai_busy or self.session is None or self.project is None:
            return
        settings = self.model_settings
        yolo_python_ok = bool(settings.yolo_python and os.path.isfile(settings.yolo_python))
        rtm_python_ok = bool(getattr(settings, "rtm_python", "") and os.path.isfile(settings.rtm_python))
        dialog = BatchPrelabelDialog(
            self.session.total_frames,
            self.frame_index,
            self.session.cameras,
            default_query=self.editQuery.text(),
            yolo_detect_available=bool(yolo_python_ok and settings.yolo_detect_weights and os.path.isfile(settings.yolo_detect_weights)),
            yolo_pose_available=bool(yolo_python_ok and settings.yolo_pose_weights and os.path.isfile(settings.yolo_pose_weights)),
            rtmo_available=bool(rtm_python_ok and getattr(settings, "rtmo_model_path", "") and os.path.isfile(settings.rtmo_model_path)),
            rtmpose_available=bool(rtm_python_ok and getattr(settings, "rtmpose_model_path", "") and os.path.isfile(settings.rtmpose_model_path)),
            rtmw_available=bool(rtm_python_ok and getattr(settings, "rtmw_model_path", "") and os.path.isfile(settings.rtmw_model_path)),
            parent=self,
        )
        if dialog.exec() != QDialog.Accepted:
            return
        options = dialog.options()
        if options.get("run_locate") and options.get("categories"):
            query_text = "</c>".join(options["categories"])
            self.editQuery.setText(query_text)
            QSettings("ZAJX", "MocapAnnotation").setValue("mcrec/locate_query", query_text)
        self._start_batch(options)

    def _open_vlm_review(self) -> None:
        if self._vlm_dialog is not None:
            self._vlm_dialog.show()
            self._vlm_dialog.raise_()
            self._vlm_dialog.activateWindow()
            return
        if self.session is None or self.project is None:
            return
        if not self._vlm_running():
            if self._ai_busy:
                return
            if self._batch_job is not None and self._batch_job.is_active():
                self.lblStatus.setText("批量预标注运行中，请完成或取消后再做 VLM 预审。")
                return
            if self._export_worker is not None and self._export_worker.isRunning():
                self.lblStatus.setText("当前有导出任务在运行，请稍候。")
                return
        dialog = VlmReviewDialog(self)
        self._vlm_dialog = dialog
        dialog.finished.connect(lambda _code, d=dialog: self._on_vlm_dialog_closed(d))
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _on_vlm_dialog_closed(self, dialog: VlmReviewDialog) -> None:
        if self._vlm_dialog is dialog:
            self._vlm_dialog = None
        dialog.deleteLater()

    def _open_train_dialog(self) -> None:
        if self._train_dialog is not None:
            self._train_dialog.show()
            self._train_dialog.raise_()
            self._train_dialog.activateWindow()
            return
        if self._ai_busy or self._export_active or (self._export_worker is not None and self._export_worker.isRunning()):
            return
        if self._batch_job is not None and self._batch_job.is_active():
            self.lblStatus.setText("批量预标注运行中，请完成或取消后再训练。")
            return
        dialog = TrainYoloDialog(self)
        dialog.progressChanged.connect(self._on_train_progress)
        dialog.stateChanged.connect(self._on_train_state)
        self._train_dialog = dialog
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _on_train_progress(self, epoch: int, total: int) -> None:
        if hasattr(self, "btnTrainYolo"):
            self.btnTrainYolo.setText(f"训练 YOLO {int(epoch)}/{int(total)}…")

    def _on_train_state(self, running: bool, text: str) -> None:
        if hasattr(self, "btnTrainYolo"):
            if running:
                self.btnTrainYolo.setText("训练 YOLO 中…")
            else:
                self.btnTrainYolo.setText("训练 YOLO…")
        if not running and text:
            self.lblStatus.setText(text)
        self._refresh_action_buttons()

    # ---------- background VLM pre-review job ----------
    def _vlm_running(self) -> bool:
        worker = self._vlm_worker
        return bool(worker is not None and worker.isRunning())

    def start_vlm_review(self, options: dict, items: list[dict]) -> bool:
        if self._vlm_running() or self.session is None or self.project is None or not items:
            return False
        settings = self.model_settings
        model = str(getattr(settings, "vlm_model", "") or "").strip()
        self._vlm_job = {
            "active": True,
            "threshold": int(options.get("threshold", 80)),
            "auto_confirm": bool(options.get("auto_confirm", True)),
            "auto_reject": bool(options.get("auto_reject", True)),
            "model": model,
            "total": len(items),
            "done": 0,
            "counts": {"confirmed": 0, "rejected": 0, "kept": 0, "errors": 0},
            "last_label": "",
            "pending_save": 0,
            "cancelling": False,
            "summary": "",
        }
        self._vlm_undo_snapshot = None
        worker = VlmReviewWorker(
            items,
            str(getattr(settings, "vlm_base_url", "") or "").strip(),
            model,
            str(getattr(settings, "vlm_api_key", "") or ""),
            float(getattr(settings, "vlm_timeout", 60.0) or 60.0),
            int(getattr(settings, "vlm_concurrency", 1) or 1),
            parent=self,
        )
        worker.progress.connect(self._on_vlm_progress)
        worker.decided.connect(self._on_vlm_decided)
        worker.completed.connect(self._on_vlm_completed)
        worker.failed.connect(self._on_vlm_failed)
        worker.finished.connect(lambda w=worker: self._on_vlm_worker_finished(w))
        self._vlm_worker = worker
        self._update_vlm_button()
        self._refresh_action_buttons()
        worker.start()
        return True

    def cancel_vlm_review(self) -> None:
        worker = self._vlm_worker
        if worker is not None and worker.isRunning():
            worker.cancel()
            if self._vlm_job is not None:
                self._vlm_job["cancelling"] = True
            self._refresh_vlm_dialog()

    def _refresh_vlm_dialog(self) -> None:
        dialog = self._vlm_dialog
        if dialog is not None and dialog.isVisible():
            dialog.sync_from_window()

    def _update_vlm_button(self) -> None:
        if not hasattr(self, "btnVlmReview"):
            return
        job = self._vlm_job
        if job and job.get("active"):
            total = max(1, int(job.get("total") or 1))
            done = int(job.get("done") or 0)
            pct = min(100, int(done * 100 / total))
            self.btnVlmReview.setText(f"VLM 预审 {pct}%…")
        else:
            self.btnVlmReview.setText("VLM 预审…")

    def _on_vlm_progress(self, done: int, total: int, label: str) -> None:
        job = self._vlm_job
        if job is not None:
            job["done"] = int(done)
            job["total"] = int(total)
            job["last_label"] = str(label)
        self._update_vlm_button()
        self._refresh_vlm_dialog()

    def _record_vlm_seen(self, obs_id: str, verdict: str, confidence: int, model: str) -> None:
        if self.project is None:
            return
        seen = self.project.data.get("vlm_seen")
        if not isinstance(seen, dict):
            seen = {}
            self.project.data["vlm_seen"] = seen
        seen[obs_id] = {
            "verdict": str(verdict),
            "confidence": int(confidence),
            "model": str(model),
            "at": datetime.now().isoformat(timespec="seconds"),
        }

    def _vlm_item_still_pending(self, obs_id: str) -> bool:
        if self.project is None:
            return False
        if obs_id.startswith("extra:") and obs_id not in self.project.extras:
            return False
        return self.project.get_status(obs_id) == STATUS_PENDING

    def _on_vlm_decided(self, obs_id: str, verdict: str, confidence: int) -> None:
        job = self._vlm_job
        if job is None or self.project is None:
            return
        counts = job["counts"]
        changed = False
        if verdict == "error":
            counts["errors"] += 1
        elif self._vlm_item_still_pending(obs_id):
            action = decide_action(verdict, confidence, job["threshold"], job["auto_confirm"], job["auto_reject"])
            if action is None:
                self._ensure_vlm_undo_open()
                self._record_vlm_seen(obs_id, verdict, confidence, job["model"])
                counts["kept"] += 1
                changed = True
            else:
                status = STATUS_CONFIRMED if action == "confirmed" else STATUS_REJECTED
                self._ensure_vlm_undo_open()
                if self._apply_vlm_status(obs_id, status, verdict, confidence, job["model"]):
                    counts["confirmed" if action == "confirmed" else "rejected"] += 1
                else:
                    counts["errors"] += 1
                changed = True
        else:
            # The user already confirmed/rejected/removed this item while the review ran.
            counts["kept"] += 1
        if changed:
            job["pending_save"] = int(job.get("pending_save") or 0) + 1
            if job["pending_save"] >= 25:
                job["pending_save"] = 0
                self._save_project()
            self._schedule_vlm_view_refresh(obs_id)
        self._refresh_vlm_dialog()

    def _schedule_vlm_view_refresh(self, obs_id: str) -> None:
        parts = str(obs_id).split(":")
        try:
            if parts[0] in ("obj", "sk"):
                frame_index, cam_id = int(parts[1]), int(parts[2])
            elif parts[0] == "extra":
                frame_index, cam_id = int(parts[2]), int(parts[3])
            else:
                return
        except (IndexError, ValueError):
            return
        if frame_index != self.frame_index or cam_id != self.cam_id:
            return
        self._vlm_view_dirty = True
        if not self._vlm_refresh_timer.isActive():
            self._vlm_refresh_timer.start(350)

    def _on_vlm_refresh_timer(self) -> None:
        if not self._vlm_view_dirty:
            return
        if QApplication.mouseButtons() != Qt.NoButton:
            self._vlm_refresh_timer.start(350)
            return
        self._vlm_view_dirty = False
        if self.session is not None and self.project is not None:
            self._reload_view(keep_selection=True)

    def _finish_vlm_job(self, summary: str) -> None:
        job = self._vlm_job
        if job is not None:
            job["active"] = False
            job["cancelling"] = False
            job["summary"] = summary
        self._flush_vlm_undo()
        self._save_project()
        if self.session is not None:
            self._vlm_view_dirty = False
            self._reload_view(keep_selection=True)
        self._update_vlm_button()
        self._refresh_action_buttons()
        self.lblStatus.setText(summary)
        dialog = self._vlm_dialog
        if dialog is not None and dialog.isVisible():
            dialog.on_job_finished()

    def _on_vlm_completed(self, counts: dict) -> None:
        job = self._vlm_job
        if job is None:
            return
        c = job["counts"]
        if counts.get("cancelled"):
            summary = (
                f"VLM 预审已取消（已完成部分已保存）：确认 {c['confirmed']} · 弃用 {c['rejected']} · "
                f"留待人工 {c['kept']} · 失败 {c['errors']}（本次 {job.get('total', 0)} 框）"
            )
        else:
            summary = (
                f"VLM 预审完成：确认 {c['confirmed']} · 弃用 {c['rejected']} · "
                f"留待人工 {c['kept']} · 失败 {c['errors']}（本次 {job.get('total', 0)} 框）"
            )
        self._finish_vlm_job(summary)

    def _on_vlm_failed(self, message: str) -> None:
        self._finish_vlm_job(f"VLM 预审失败：{message}")

    def _on_vlm_worker_finished(self, worker: VlmReviewWorker) -> None:
        if self._vlm_worker is worker:
            self._vlm_worker = None
        self._update_vlm_button()
        self._refresh_action_buttons()
        self._refresh_vlm_dialog()

    def _apply_vlm_status(
        self,
        obs_id: str,
        status: str,
        verdict: str,
        confidence: int,
        model: str,
    ) -> bool:
        """Apply one VLM verdict to the overlay and keep the verdict as audit metadata."""
        if self.project is None:
            return False
        if obs_id.startswith("extra:") and obs_id not in self.project.extras:
            return False
        if self.project.get_status(obs_id) != STATUS_PENDING:
            return False
        try:
            self.project.apply_status(obs_id, status)
        except Exception:  # noqa: BLE001 - unknown id or invalid target stays pending
            return False
        entry = self.project.extras.get(obs_id)
        if entry is None:
            entry = self.project.items.get(obs_id)
        if isinstance(entry, dict):
            entry["vlm"] = {
                "verdict": verdict,
                "confidence": int(confidence),
                "model": model,
                "at": datetime.now().isoformat(timespec="seconds"),
            }
        return True

    def _ensure_batch_gpu_budget(self, options: dict) -> bool:
        active_fn = getattr(self.model_service, "active_provider", None)
        if active_fn is None:
            return True  # test doubles / non-managed service
        providers: list[str] = []
        if options.get("run_sapiens2"):
            providers.append("sapiens2")
        if options.get("run_locate"):
            providers.append("locateanything")
        if options.get("run_yolo_detect"):
            providers.append("yolo_detect")
        if options.get("run_yolo_pose"):
            providers.append("yolo_pose")
        if options.get("run_rtmo"):
            providers.append("rtmo")
        if options.get("run_rtmpose"):
            providers.append("rtmpose")
        if options.get("run_rtmw"):
            providers.append("rtmw")
        if not providers:
            return True
        device = (self.model_settings.device or "cuda:0").strip() or "cuda:0"
        if active_fn() is not None:
            self.model_service.stop(silent=True)
            self._update_model_service_controls()
        warning = check_vram_for_providers(device, providers)
        if warning:
            self.lblStatus.setText("当前显存余量不足，已取消启动批量预标注以保护训练任务。")
            QMessageBox.warning(self, "显存保护", warning)
            return False
        return True

    def _start_batch(self, options: dict) -> bool:
        if self._ai_busy or self.session is None or self.project is None:
            return False
        if self._batch_job is not None and self._batch_job.is_active():
            self.lblStatus.setText("已有批量预标注任务在运行。")
            return False
        if not self._ensure_batch_gpu_budget(options):
            return False
        if not self._save_project():
            QMessageBox.warning(self, "无法开始批量预标注", "保存当前校对项目失败。")
            return False
        try:
            job = BatchPrelabelJob(self.session, self.project, self.model_service, options, parent=self)
        except ValueError as exc:
            QMessageBox.warning(self, "批量预标注", str(exc))
            return False

        dialog = QProgressDialog("准备批量预标注...", "取消", 0, max(1, job.total_tasks), self)
        dialog.setWindowTitle("批量 AI 预标注")
        dialog.setWindowModality(Qt.WindowModal)
        dialog.setWindowFlags(dialog.windowFlags() & ~Qt.WindowCloseButtonHint)
        dialog.setMinimumDuration(0)
        dialog.setAutoClose(False)
        dialog.setAutoReset(False)
        dialog.setValue(0)
        dialog.show()
        self._batch_job = job
        self._batch_dialog = dialog
        self._set_ai_busy(True)
        job.progress.connect(self._on_batch_progress)
        job.finished.connect(self._on_batch_finished)
        job.failed.connect(self._on_batch_failed)
        job.dataChanged.connect(self._on_batch_data_changed)
        dialog.canceled.connect(self._cancel_batch)
        self.lblStatus.setText(
            f"批量预标注开始: 帧 {options['start_frame']}~{options['end_frame']}，"
            f"相机 {','.join(str(c) for c in options['cameras'])}，共 {job.total_tasks} 个任务"
        )
        self._batch_undo_snapshot = self._snapshot_project()
        job.start()
        return True

    def _on_batch_progress(self, done: int, total: int, message: str) -> None:
        dialog = self._batch_dialog
        if dialog is None:
            return
        dialog.setMaximum(max(1, total))
        dialog.setValue(max(0, min(total, done)))
        dialog.setLabelText(message)

    def _on_batch_data_changed(self, frame_index: int, cam_id: int) -> None:
        # Live-refresh the visible frame/camera while the modal batch runs.
        if self._batch_job is None or self.session is None or self.project is None:
            return
        if frame_index == self.frame_index and cam_id == self.cam_id:
            self._reload_view(keep_selection=True)

    def _detach_batch_signals(self, job: BatchPrelabelJob, dialog: Optional[QProgressDialog]) -> None:
        if dialog is not None:
            try:
                dialog.canceled.disconnect(self._cancel_batch)
            except (RuntimeError, TypeError):
                pass
        for signal, slot in (
            (job.progress, self._on_batch_progress),
            (job.finished, self._on_batch_finished),
            (job.failed, self._on_batch_failed),
            (job.dataChanged, self._on_batch_data_changed),
        ):
            try:
                signal.disconnect(slot)
            except (RuntimeError, TypeError):
                pass

    def _cleanup_batch_ui(self) -> None:
        job = self._batch_job
        dialog = self._batch_dialog
        self._batch_job = None
        self._batch_dialog = None
        if job is not None:
            self._detach_batch_signals(job, dialog)
        if dialog is not None:
            dialog.close()
            dialog.deleteLater()
        if job is not None:
            job.deleteLater()
        self._set_ai_busy(False)

    def _on_batch_finished(self, summary: dict) -> None:
        if self._batch_job is None:
            return
        self._cleanup_batch_ui()
        self.model_service.stop(silent=True)
        self._update_model_service_controls()
        self._commit_batch_undo()
        if self.session is not None:
            self._reload_view(keep_selection=True)
        rtm_updated = (
            int(summary.get("rtmo_updated", 0))
            + int(summary.get("rtmpose_applied", 0))
            + int(summary.get("rtmw_applied", 0))
        )
        self.lblStatus.setText(
            f"批量预标注完成: 更新骨架 {summary['sapiens_applied'] + rtm_updated} 个，添加物体 {summary['locate_added']} 个（均为待确认，已完成结果已保存；已释放模型/显存）"
        )
        QMessageBox.information(self, "批量预标注完成", self._format_batch_summary(summary))

    def _on_batch_failed(self, message: str) -> None:
        job = self._batch_job
        if job is None:
            return
        summary = job.summary()
        self._cleanup_batch_ui()
        self.model_service.stop(silent=True)
        self._update_model_service_controls()
        self._save_project()
        self._commit_batch_undo()
        if self.session is not None:
            self._reload_view(keep_selection=True)
        self.lblStatus.setText(f"批量预标注失败: {message.splitlines()[0]}")
        QMessageBox.warning(
            self,
            "批量预标注失败",
            f"{message}\n\n已完成部分的结果已保存：\n{self._format_batch_summary(summary, title='批量预标注中断')}",
        )

    def _cancel_batch(self) -> None:
        job = self._batch_job
        if job is None:
            return
        summary = job.summary()
        job.cancel()
        self.model_service.stop(silent=True)
        self._cleanup_batch_ui()
        self._update_model_service_controls()
        self._save_project()
        self._commit_batch_undo()
        if self.session is not None:
            self._reload_view(keep_selection=True)
        rtm_updated = (
            int(summary.get("rtmo_updated", 0))
            + int(summary.get("rtmpose_applied", 0))
            + int(summary.get("rtmw_applied", 0))
        )
        self.lblStatus.setText(
            f"批量预标注已取消: 完成 {summary['completed']}/{summary['total_tasks']}，"
            f"更新骨架 {summary['sapiens_applied'] + rtm_updated} 个，添加物体 {summary['locate_added']} 个；已完成结果已保存，模型已释放"
        )

    @staticmethod
    def _format_batch_summary(summary: dict, title: str = "批量预标注完成") -> str:
        step = max(1, int(summary.get("frame_step", 1)))
        frame_count = (summary["end_frame"] - summary["start_frame"]) // step + 1
        step_note = f"，每 {step} 帧取 1 帧" if step > 1 else ""
        lines = [
            title,
            "",
            f"帧范围: {summary['start_frame']} ~ {summary['end_frame']}（{frame_count} 帧{step_note}）",
            f"相机: {', '.join(f'cam {c}' for c in summary['cameras'])}",
            f"任务进度: {summary['completed']} / {summary['total_tasks']}，耗时 {summary['elapsed_seconds']} 秒",
        ]
        if summary.get("run_sapiens2"):
            text = f"Sapiens2: 更新 {summary['sapiens_applied']} 个待确认骨架"
            if summary.get("sapiens_skipped"):
                text += f"，跳过已确认/已弃用 {summary['sapiens_skipped']} 个"
            if summary.get("skipped_no_target"):
                text += f"，无待确认骨架跳过 {summary['skipped_no_target']} 个相机帧"
            lines.append(text)
        if summary.get("run_rtmo"):
            lines.append(
                f"RTMO: 重标骨架 {summary.get('rtmo_updated', 0)} 个，新增骨架建议 {summary.get('rtmo_added', 0)} 个，"
                f"替换旧建议 {summary.get('rtmo_removed', 0)} 个"
            )
        if summary.get("run_rtmpose"):
            lines.append(f"RTMPose: 重标 {summary.get('rtmpose_applied', 0)} 个待确认骨架")
        if summary.get("run_rtmw"):
            lines.append(f"RTMW: 重标 {summary.get('rtmw_applied', 0)} 个待确认骨架")
        if summary.get("run_yolo_detect"):
            lines.append(
                f"YOLO 检测: 添加 {summary.get('yolo_detect_added', 0)} 个物体建议，"
                f"替换旧待确认建议 {summary.get('yolo_detect_removed', 0)} 个"
            )
        if summary.get("run_yolo_pose"):
            text = (
                f"YOLO 姿态: 添加 {summary.get('yolo_pose_added', 0)} 个骨架建议，"
                f"替换旧待确认建议 {summary.get('yolo_pose_removed', 0)} 个"
            )
            if summary.get("yolo_pose_skipped"):
                text += f"，跳过无效姿态 {summary['yolo_pose_skipped']} 个"
            lines.append(text)
        if summary.get("run_locate"):
            lines.append(
                f"LocateAnything3B: 处理 {summary['locate_requests_ok']} 个相机帧，"
                f"添加 {summary['locate_added']} 个物体建议，替换旧待确认建议 {summary['locate_removed']} 个"
            )
        if summary.get("resumed_skipped"):
            lines.append(f"断点续跑跳过已完成任务: {summary['resumed_skipped']} 个")
        if summary.get("skipped_missing_image"):
            lines.append(f"缺少图像跳过: {summary['skipped_missing_image']} 个相机帧")
        lines.extend(
            [
                "",
                "所有 AI 结果均为待确认状态，不会覆盖已确认/已弃用目标；",
                "请在校对工作台检查/微调后确认，只有已确认结果会进入 YOLO 导出。",
            ]
        )
        return "\n".join(lines)

    # ---------- persistence ----------
    def _save_project(self, manual: bool = False) -> bool:
        if self.project is None:
            return False
        try:
            self.project.save()
        except OSError as exc:
            self.lblSave.setText("保存失败")
            self.lblStatus.setText(f"保存失败: {exc}")
            if manual:
                QMessageBox.warning(self, "保存失败", str(exc))
            return False
        stamp = datetime.now().strftime("%H:%M:%S")
        self._last_saved_text = f"已保存 {stamp}"
        self.lblSave.setText(self._last_saved_text)
        if manual:
            self.lblStatus.setText(f"已保存项目: {self.project.path}")
        return True

    def closeEvent(self, event) -> None:
        if self._batch_job is not None and self._batch_job.is_active():
            QMessageBox.information(self, "正在批量预标注", "请先取消或等待当前批量预标注完成后再关闭窗口。")
            event.ignore()
            return
        if self._export_worker is not None and self._export_worker.isRunning():
            QMessageBox.information(self, "正在导出", "导出任务尚未完成，请等待导出结束后再关闭窗口。")
            event.ignore()
            return
        if self._vlm_running():
            if QMessageBox.question(
                self,
                "VLM 预审进行中",
                "VLM 预审仍在后台运行。退出将取消预审并保存已完成结果，是否继续退出？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            ) != QMessageBox.Yes:
                event.ignore()
                return
            worker = self._vlm_worker
            if worker is not None:
                worker.cancel()
                self._flush_vlm_undo()
                try:
                    self._save_project()
                except Exception:  # noqa: BLE001 - best effort save on exit
                    pass
                if not worker.wait(4000):
                    worker.terminate()
                    worker.wait(500)
        if self._train_dialog is not None and self._train_dialog.is_running():
            if QMessageBox.question(
                self,
                "YOLO 训练进行中",
                "YOLO 训练仍在后台运行。退出将终止训练进程（未写出的权重可能不完整），是否继续退出？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            ) != QMessageBox.Yes:
                event.ignore()
                return
            self._train_dialog.stop_for_close()
        if self.runtime_tasks.is_busy():
            if QMessageBox.question(
                self,
                "后台模型任务进行中",
                f"后台模型任务（{self.runtime_tasks.current_title() or '模型任务'}）仍在进行。\n"
                "退出软件将取消该任务并清理临时文件，是否继续退出？",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            ) != QMessageBox.Yes:
                event.ignore()
                return
            self.runtime_tasks.wait_for_stop(6000)
        if self.model_service is not None:
            self.model_service.stop(silent=True)
        if self.project is not None:
            self.project.set_ui_state(
                frame_index=self.frame_index,
                cam_id=self.cam_id,
                schema_id=self.schema.id if self.schema else "",
            )
            try:
                self.project.save()
            except OSError:
                pass
        super().closeEvent(event)
