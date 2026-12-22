# -*- coding: utf-8 -*-
"""Unified model configuration dialog.

Downloads/installs/uninstalls model bundles in a background controller that
keeps running when the dialog is closed. Python environments are hidden from
users; local weight selection is available for every model including RTMO /
RTMPose / RTMW pose models (CUDA first, CPU fallback).
"""
from __future__ import annotations

import os
from datetime import datetime
from typing import Callable, Optional

from PySide6.QtCore import QThread, QTimer, Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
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
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from zajx_mocap_annotation.config.paths import get_app_root_dir

from .branding import app_icon, logo_pixmap
from .providers.vlm_client import test_connection
from .runtime_manager import (
    CATALOG_BUNDLE_IDS,
    RTM_POSE_VARIANTS,
    RTM_WEIGHT_ATTRS,
    RuntimeManager,
)
from .runtime_tasks import RuntimeTaskController

_DIALOG_QSS = """
QDialog { background: #0b1220; color: #e2e8f0; }
QLabel { color: #cbd5e1; }
QLabel#rtTitle { color: #f8fafc; font-size: 15px; font-weight: 600; }
QLabel#rtCardTitle { color: #f8fafc; font-size: 13px; font-weight: 600; }
QLabel#rtHint { color: #94a3b8; font-size: 11px; }
QFrame#rtCard { background: #111827; border: 1px solid #334155; border-radius: 8px; }
QScrollArea { background: transparent; border: none; }
QWidget#rtCards { background: transparent; }
QLineEdit, QComboBox {
    background: #0f172a; color: #e2e8f0; border: 1px solid #334155;
    border-radius: 5px; padding: 4px 7px;
}
QLineEdit:read-only { color: #cbd5e1; }
QComboBox::drop-down { border: none; width: 18px; }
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
    "sapiens2-pose-1b": "官方模型仓库 facebook/sapiens2-pose-1b，权重约 6.08 GB；用于骨架关键点重标（GPU）。",
    "locateanything3b": "官方/社区仓库 nv-community/LocateAnything-3B，约 7.66 GB（下载约 7.1 GiB）；用于按类别定位物体框（GPU）。",
    "yolo11s-detect": "官方仓库 Ultralytics/YOLO11 的 yolo11s.pt（约 19 MB）；用于快速物体框预标注（GPU）。",
    "yolo11s-pose": "官方仓库 Ultralytics/YOLO11 的 yolo11s-pose.pt（约 20 MB）；用于快速骨架姿态预标注（GPU）。",
}
WEIGHT_ATTRS = {
    "sapiens2-pose-1b": "sapiens2_checkpoint",
    "locateanything3b": "locateanything_model_dir",
    "yolo11s-detect": "yolo_detect_weights",
    "yolo11s-pose": "yolo_pose_weights",
}
RTM_FAMILIES = {
    "rtmo": {
        "title": "RTMO 姿态（多人一阶段 · CUDA/CPU）",
        "desc": "官方 OpenMMLab 一阶段多人姿态 ONNX：自动检出人物并重标配对骨架，未配对的检测作为新骨架建议；"
                "优先 CUDA，无可用 GPU 时回退 CPU。启动前检查空闲显存，单帧/批量结束自动释放，不常驻显存。",
        "variants": [
            ("rtmo-s", "s（约 35 MB）"),
            ("rtmo-m", "m（约 79 MB）"),
            ("rtmo-l", "l（约 156 MB）"),
        ],
    },
    "rtmpose": {
        "title": "RTMPose 姿态（逐人精标 · CUDA/CPU）",
        "desc": "官方 OpenMMLab RTMPose body7（COCO-17）ONNX：按待确认骨架框逐人重标关键点；"
                "优先 CUDA，无可用 GPU 时回退 CPU。启动前检查空闲显存，单帧/批量结束自动释放，不常驻显存。",
        "variants": [
            ("rtmpose-t", "t · 256×192（约 12 MB）"),
            ("rtmpose-s", "s · 256×192（约 20 MB）"),
            ("rtmpose-m", "m · 256×192（约 48 MB）"),
            ("rtmpose-l-256", "l · 256×192（约 98 MB）"),
            ("rtmpose-l-384", "l · 384×288（约 99 MB）"),
            ("rtmpose-x", "x · 384×288（约 176 MB）"),
        ],
    },
    "rtmw": {
        "title": "RTMW 姿态（全身 133 点取 COCO-17 · CUDA/CPU）",
        "desc": "官方 OpenMMLab RTMW wholebody ONNX（取前 17 个 COCO 身体关键点）：按待确认骨架框逐人重标；"
                "优先 CUDA，无可用 GPU 时回退 CPU。启动前检查空闲显存，单帧/批量结束自动释放，不常驻显存。",
        "variants": [
            ("rtmw-m", "m · 256×192（约 55 MB）"),
            ("rtmw-l-256", "l · 256×192（约 203 MB）"),
            ("rtmw-l-384", "l · 384×288（约 204 MB）"),
            ("rtmw-x", "x · 384×288（约 327 MB）"),
        ],
    },
}
RTM_BUNDLE_TITLES = {
    bid: f"{provider.upper() if provider != 'rtmpose' else 'RTMPose'} 姿态 · {label.split('（')[0]}"
    for provider, spec in RTM_FAMILIES.items()
    for bid, label in spec["variants"]
}
BUNDLE_TITLES_ALL = {**BUNDLE_TITLES, **RTM_BUNDLE_TITLES}


def _bundle_title(bundle_id: str) -> str:
    return BUNDLE_TITLES_ALL.get(bundle_id, bundle_id)


def _weight_attr(bundle_id: str) -> str:
    if bundle_id in RTM_POSE_VARIANTS:
        return RTM_WEIGHT_ATTRS[RTM_POSE_VARIANTS[bundle_id]["provider"]]
    return WEIGHT_ATTRS[bundle_id]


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


class _VlmTestWorker(QThread):
    done = Signal(bool, str)

    def __init__(self, base_url: str, model: str, api_key: str, timeout: float = 8.0, parent=None):
        super().__init__(parent)
        self.base_url = base_url
        self.model = model
        self.api_key = api_key
        self.timeout = float(timeout)

    def run(self) -> None:
        try:
            ok, message = test_connection(self.base_url, self.model, self.api_key, timeout=self.timeout)
        except Exception as exc:  # noqa: BLE001 - report any error in the status label
            ok, message = False, f"连接失败：{exc}"
        self.done.emit(bool(ok), str(message))


class ModelConfigDialog(QDialog):
    """Merged “模型配置”: model install/uninstall + local weights; background tasks survive closing."""

    def __init__(
        self,
        manager: RuntimeManager,
        settings,
        on_settings_changed: Optional[Callable] = None,
        controller: Optional[RuntimeTaskController] = None,
        parent=None,
    ):
        super().__init__(parent)
        self.manager = manager
        self.settings = settings
        self._on_settings_changed = on_settings_changed
        if controller is None:
            controller = RuntimeTaskController(
                manager,
                lambda: self.settings,
                on_settings_changed,
                parent=self,
            )
        self.controller = controller
        self._settings_dirty = False
        self._ui_busy = False
        self._rtm_synced: set[str] = set()
        self._vlm_test_worker: Optional[_VlmTestWorker] = None
        self.setWindowTitle("模型配置")
        self.setMinimumWidth(920)
        self.resize(960, 780)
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
        header_pixmap = logo_pixmap(40)
        if not header_pixmap.isNull():
            logo.setPixmap(header_pixmap)
            logo.setFixedSize(40, 40)
            header.addWidget(logo)
        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        title = QLabel("模型配置", objectName="rtTitle")
        intro = QLabel(
            "下载并安装模型即可使用，也可以为每个模型选择本地权重；运行环境由软件自动管理，无需手动配置。\n"
            "GPU 模型与 RTM 姿态模型启动前都会检查显存余量，推理结束默认自动释放；RTM 优先 CUDA、无可用 GPU 回退 CPU。\n"
            "下载/安装任务在后台运行：关闭本窗口不会中断，主界面可看到进度，重新打开本窗口可继续查看或取消。",
            objectName="rtHint",
        )
        intro.setWordWrap(True)
        title_col.addWidget(title)
        title_col.addWidget(intro)
        header.addLayout(title_col, 1)
        root.addLayout(header)

        # Scrollable cards (shared runtime, GPU/object models, RTM pose models)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        cards_widget = QWidget(objectName="rtCards")
        cards_layout = QVBoxLayout(cards_widget)
        cards_layout.setContentsMargins(0, 0, 4, 0)
        cards_layout.setSpacing(8)
        scroll.setWidget(cards_widget)
        root.addWidget(scroll, 1)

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
        self.btn_install_base.clicked.connect(lambda: self._start_task("install_base", title="共享运行环境"))
        self.btn_uninstall_base = QPushButton("卸载运行环境")
        self.btn_uninstall_base.clicked.connect(lambda: self._start_task("uninstall_base", title="共享运行环境"))
        base_layout.addWidget(self.btn_install_base)
        base_layout.addWidget(self.btn_uninstall_base)
        cards_layout.addWidget(base_card)

        # GPU model cards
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
            btn_install.clicked.connect(lambda checked=False, bid=bundle_id: self._start_task("install_bundle", bid, _bundle_title(bid)))
            btn_uninstall = QPushButton("卸载")
            btn_uninstall.clicked.connect(lambda checked=False, bid=bundle_id: self._start_task("uninstall_bundle", bid, _bundle_title(bid)))
            top_row.addWidget(btn_install)
            top_row.addWidget(btn_uninstall)
            card_layout.addLayout(top_row)

            if bundle_id in ("sapiens2-pose-1b", "locateanything3b"):
                hint = QLabel("GPU 模型：单帧推理后默认自动释放显存，批量结束自动卸载；也可随时点“停止模型”释放，不打断训练任务。", objectName="rtHint")
            else:
                hint = QLabel("GPU 模型：单帧推理后默认自动释放显存，批量结束自动卸载；也可随时点“停止模型”释放。", objectName="rtHint")
            hint.setWordWrap(True)
            card_layout.addWidget(hint)

            local_row = QHBoxLayout()
            local_row.setSpacing(6)
            local_row.addWidget(QLabel("本地权重:", objectName="rtHint"))
            edit_local = QLineEdit()
            edit_local.setReadOnly(True)
            edit_local.setPlaceholderText("未选择（使用在线模型）")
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

            cards_layout.addWidget(card)
            self._bundle_widgets[bundle_id] = {
                "status": lbl_status,
                "install": btn_install,
                "uninstall": btn_uninstall,
                "local_edit": edit_local,
                "local_pick": btn_pick,
                "local_recent": btn_recent,
                "local_clear": btn_clear,
            }

        # RTM pose family cards (variant combo + install/uninstall + local weight)
        self._rtm_widgets: dict[str, dict] = {}
        for provider, spec in RTM_FAMILIES.items():
            card, card_layout = self._make_card(vertical=True)
            top_row = QHBoxLayout()
            top_row.setSpacing(8)
            text_col = QVBoxLayout()
            text_col.setSpacing(2)
            lbl_title = QLabel(spec["title"], objectName="rtCardTitle")
            lbl_desc = QLabel(spec["desc"], objectName="rtHint")
            lbl_desc.setWordWrap(True)
            lbl_status = QLabel("状态：未安装", objectName="rtHint")
            lbl_status.setWordWrap(True)
            text_col.addWidget(lbl_title)
            text_col.addWidget(lbl_desc)
            text_col.addWidget(lbl_status)
            top_row.addLayout(text_col, 1)
            top_row.addWidget(QLabel("版本:", objectName="rtHint"))
            combo = QComboBox()
            for bundle_id, label in spec["variants"]:
                combo.addItem(label, bundle_id)
            combo.setMinimumWidth(170)
            top_row.addWidget(combo)
            btn_install = QPushButton("下载并安装")
            btn_install.clicked.connect(lambda checked=False, p=provider: self._install_selected_rtm(p))
            btn_uninstall = QPushButton("卸载")
            btn_uninstall.clicked.connect(lambda checked=False, p=provider: self._uninstall_selected_rtm(p))
            top_row.addWidget(btn_install)
            top_row.addWidget(btn_uninstall)
            card_layout.addLayout(top_row)

            local_row = QHBoxLayout()
            local_row.setSpacing(6)
            local_row.addWidget(QLabel("本地权重:", objectName="rtHint"))
            edit_local = QLineEdit()
            edit_local.setReadOnly(True)
            edit_local.setPlaceholderText("未选择（可选本地 .onnx 权重）")
            local_row.addWidget(edit_local, 1)
            btn_pick = QPushButton("选择本地权重…")
            btn_pick.clicked.connect(lambda checked=False, p=provider: self._pick_rtm_local_weight(p))
            local_row.addWidget(btn_pick)
            btn_clear = QPushButton("清除本地")
            btn_clear.clicked.connect(
                lambda checked=False, p=provider: self._clear_local_weight(RTM_FAMILIES[p]["variants"][0][0])
            )
            local_row.addWidget(btn_clear)
            card_layout.addLayout(local_row)

            cards_layout.addWidget(card)
            combo.currentIndexChanged.connect(lambda _idx, p=provider: self._on_rtm_variant_changed(p))
            self._rtm_widgets[provider] = {
                "combo": combo,
                "status": lbl_status,
                "install": btn_install,
                "uninstall": btn_uninstall,
                "local_edit": edit_local,
                "local_pick": btn_pick,
                "local_clear": btn_clear,
            }

        # VLM pre-review endpoint card (LAN OpenAI-compatible server; config only)
        vlm_card, vlm_layout = self._make_card(vertical=True)
        lbl_vlm = QLabel("VLM 预审（局域网大模型，如 Qwen4-VL）", objectName="rtCardTitle")
        lbl_vlm_desc = QLabel(
            "仅保存连接配置，供后续 VLM 预审检测框调用；API Key 使用 Windows DPAPI 加密保存"
            "（仅当前 Windows 用户可解密），不会明文写入配置文件。",
            objectName="rtHint",
        )
        lbl_vlm_desc.setWordWrap(True)
        vlm_layout.addWidget(lbl_vlm)
        vlm_layout.addWidget(lbl_vlm_desc)

        vlm_row1 = QHBoxLayout()
        vlm_row1.setSpacing(6)
        vlm_row1.addWidget(QLabel("服务地址:", objectName="rtHint"))
        self.edit_vlm_base_url = QLineEdit()
        self.edit_vlm_base_url.setPlaceholderText("http://192.168.1.10:8000/v1")
        self.edit_vlm_base_url.setToolTip("OpenAI 兼容接口的 base URL，例如 http://<局域网IP>:<端口>/v1")
        vlm_row1.addWidget(self.edit_vlm_base_url, 1)
        vlm_row1.addWidget(QLabel("模型名:", objectName="rtHint"))
        self.edit_vlm_model = QLineEdit()
        self.edit_vlm_model.setPlaceholderText("qwen4-vl")
        self.edit_vlm_model.setFixedWidth(190)
        self.edit_vlm_model.setToolTip("服务端注册的多模态模型名（需支持图片输入）")
        vlm_row1.addWidget(self.edit_vlm_model)
        vlm_layout.addLayout(vlm_row1)

        vlm_row2 = QHBoxLayout()
        vlm_row2.setSpacing(6)
        vlm_row2.addWidget(QLabel("API Key:", objectName="rtHint"))
        self.edit_vlm_api_key = QLineEdit()
        self.edit_vlm_api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.edit_vlm_api_key.setPlaceholderText("未设置")
        self.edit_vlm_api_key.setToolTip("只显示本次输入内容；失去焦点/保存后字段清空并以 DPAPI 加密写入配置")
        vlm_row2.addWidget(self.edit_vlm_api_key, 1)
        self.lbl_vlm_key_state = QLabel("", objectName="rtHint")
        vlm_row2.addWidget(self.lbl_vlm_key_state)
        self.btn_vlm_key_clear = QPushButton("清除密钥")
        self.btn_vlm_key_clear.clicked.connect(self._clear_vlm_api_key)
        vlm_row2.addWidget(self.btn_vlm_key_clear)
        vlm_layout.addLayout(vlm_row2)

        vlm_row3 = QHBoxLayout()
        vlm_row3.setSpacing(6)
        vlm_row3.addWidget(QLabel("并发请求:", objectName="rtHint"))
        self.spin_vlm_concurrency = QSpinBox()
        self.spin_vlm_concurrency.setRange(1, 32)
        self.spin_vlm_concurrency.setFixedWidth(64)
        self.spin_vlm_concurrency.setToolTip("同时发往 VLM 服务的最大请求数；单卡局域网服务端建议 1（并发只会让每个请求互相拖慢）")
        vlm_row3.addWidget(self.spin_vlm_concurrency)
        vlm_row3.addSpacing(12)
        vlm_row3.addWidget(QLabel("超时(秒):", objectName="rtHint"))
        self.spin_vlm_timeout = QSpinBox()
        self.spin_vlm_timeout.setRange(5, 600)
        self.spin_vlm_timeout.setSingleStep(5)
        self.spin_vlm_timeout.setFixedWidth(72)
        self.spin_vlm_timeout.setToolTip("单次 VLM 请求超时时间（秒）")
        vlm_row3.addWidget(self.spin_vlm_timeout)
        vlm_row3.addStretch(1)
        vlm_layout.addLayout(vlm_row3)

        vlm_row4 = QHBoxLayout()
        vlm_row4.setSpacing(6)
        self.btn_vlm_test = QPushButton("测试连通")
        self.btn_vlm_test.setToolTip("用当前填写的服务地址/模型名/API Key 请求 {base}/models，校验连通性与模型是否存在（不改动设置）")
        self.btn_vlm_test.clicked.connect(self._on_vlm_test_clicked)
        vlm_row4.addWidget(self.btn_vlm_test)
        self.lbl_vlm_test = QLabel("", objectName="rtHint")
        self.lbl_vlm_test.setWordWrap(True)
        vlm_row4.addWidget(self.lbl_vlm_test, 1)
        vlm_layout.addLayout(vlm_row4)
        cards_layout.addWidget(vlm_card)

        # Non-environment options (device, YOLO confidence threshold)
        options_row = QHBoxLayout()
        options_row.setSpacing(8)
        options_row.addWidget(QLabel("推理设备:"))
        self.edit_device = QLineEdit()
        self.edit_device.setPlaceholderText("cuda:0")
        self.edit_device.setFixedWidth(90)
        self.edit_device.setToolTip("推理设备，默认 cuda:0；无 GPU 可填 cpu（RTM 姿态模型优先 CUDA，无可用 GPU 自动回退 CPU）")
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
        self.btn_cancel_task = QPushButton("取消后台任务")
        self.btn_cancel_task.setEnabled(False)
        self.btn_cancel_task.clicked.connect(self._cancel_current)
        self.btn_close = QPushButton("关闭")
        self.btn_close.setToolTip("关闭窗口不会中断后台下载/安装任务")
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

        self.edit_vlm_base_url.setText(str(getattr(settings, "vlm_base_url", "") or ""))
        self.edit_vlm_model.setText(str(getattr(settings, "vlm_model", "") or ""))
        self.spin_vlm_concurrency.setValue(max(1, int(getattr(settings, "vlm_concurrency", 1) or 1)))
        self.spin_vlm_timeout.setValue(max(5, int(float(getattr(settings, "vlm_timeout", 60.0) or 60.0))))
        self._refresh_vlm_key_state()
        for widget in (
            self.edit_vlm_base_url,
            self.edit_vlm_model,
            self.edit_vlm_api_key,
            self.spin_vlm_concurrency,
            self.spin_vlm_timeout,
        ):
            widget.editingFinished.connect(self._on_advanced_changed)

        self.controller.progress.connect(self._on_progress)
        self.controller.busyChanged.connect(self._on_busy_changed)
        self.controller.succeeded.connect(self._on_succeeded)
        self.controller.failed.connect(self._on_failed)
        self._refresh_status()
        if self.controller.is_busy():
            self._on_busy_changed(True)
        else:
            self._set_busy(False)
        QTimer.singleShot(0, self._offer_missing_rtm_addon_on_open)

    # ---------- card helpers ----------
    def _make_card(self, vertical: bool = False):
        card = QFrame(objectName="rtCard")
        if vertical:
            layout = QVBoxLayout(card)
        else:
            layout = QHBoxLayout(card)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(7)
        return card, layout

    def _selected_rtm_bundle(self, provider: str) -> str:
        widgets = self._rtm_widgets[provider]
        combo = widgets["combo"]
        value = combo.currentData()
        if value:
            return str(value)
        return RTM_FAMILIES[provider]["variants"][0][0]

    def _rtm_variant_label(self, provider: str, bundle_id: str) -> str:
        for bid, label in RTM_FAMILIES[provider]["variants"]:
            if bid == bundle_id:
                return label.split("（")[0]
        return bundle_id

    def _on_rtm_variant_changed(self, provider: str) -> None:
        if self._ui_busy:
            return
        self._refresh_status()

    def _install_selected_rtm(self, provider: str) -> None:
        bundle_id = self._selected_rtm_bundle(provider)
        self._start_task("install_bundle", bundle_id, _bundle_title(bundle_id))

    def _uninstall_selected_rtm(self, provider: str) -> None:
        bundle_id = self._selected_rtm_bundle(provider)
        self._start_task("uninstall_bundle", bundle_id, _bundle_title(bundle_id))

    # ---------- settings / persistence ----------
    def _refresh_vlm_key_state(self) -> None:
        stored = bool(str(getattr(self.settings, "vlm_api_key", "") or ""))
        self.lbl_vlm_key_state.setText("已保存（加密）" if stored else "未设置")
        self.edit_vlm_api_key.setPlaceholderText("已加密保存；留空保持不变" if stored else "未设置（保存后加密存储）")
        self.btn_vlm_key_clear.setEnabled((not self._ui_busy) and stored)

    def _sync_vlm_fields(self) -> bool:
        changed = False
        for attr, widget in (
            ("vlm_base_url", self.edit_vlm_base_url),
            ("vlm_model", self.edit_vlm_model),
        ):
            value = widget.text().strip()
            if str(getattr(self.settings, attr, "") or "") != value:
                setattr(self.settings, attr, value)
                changed = True
        key = self.edit_vlm_api_key.text().strip()
        if key and key != str(getattr(self.settings, "vlm_api_key", "") or ""):
            self.settings.vlm_api_key = key
            self.edit_vlm_api_key.clear()
            changed = True
        concurrency = int(self.spin_vlm_concurrency.value())
        if int(getattr(self.settings, "vlm_concurrency", 1) or 1) != concurrency:
            self.settings.vlm_concurrency = concurrency
            changed = True
        timeout = float(self.spin_vlm_timeout.value())
        if abs(float(getattr(self.settings, "vlm_timeout", 60.0) or 60.0) - timeout) > 1e-9:
            self.settings.vlm_timeout = timeout
            changed = True
        if changed:
            self._refresh_vlm_key_state()
        return changed

    def _clear_vlm_api_key(self) -> None:
        if not str(getattr(self.settings, "vlm_api_key", "") or ""):
            return
        self.settings.vlm_api_key = ""
        self.edit_vlm_api_key.clear()
        self._settings_dirty = True
        self._refresh_vlm_key_state()
        self._persist_settings()

    def _on_vlm_test_clicked(self) -> None:
        if self._vlm_test_worker is not None and self._vlm_test_worker.isRunning():
            return
        base = self.edit_vlm_base_url.text().strip()
        model = self.edit_vlm_model.text().strip()
        if not base or not model:
            self.lbl_vlm_test.setStyleSheet("color: #f87171; font-size: 11px;")
            self.lbl_vlm_test.setText("请先填写服务地址和模型名")
            return
        key = self.edit_vlm_api_key.text().strip() or str(getattr(self.settings, "vlm_api_key", "") or "")
        self.btn_vlm_test.setEnabled(False)
        self.lbl_vlm_test.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self.lbl_vlm_test.setText("测试中…")
        worker = _VlmTestWorker(base, model, key, parent=self)
        worker.done.connect(self._on_vlm_test_done)
        self._vlm_test_worker = worker
        worker.start()

    def _on_vlm_test_done(self, ok: bool, message: str) -> None:
        self.btn_vlm_test.setEnabled(not self._ui_busy)
        self.lbl_vlm_test.setStyleSheet(
            f"color: {'#4ade80' if ok else '#f87171'}; font-size: 11px;"
        )
        self.lbl_vlm_test.setText(message)

    def _wait_vlm_test(self) -> None:
        worker = getattr(self, "_vlm_test_worker", None)
        if worker is not None and worker.isRunning():
            worker.wait(9000)

    def _sync_advanced_fields(self) -> bool:
        changed = self._sync_vlm_fields()
        device = self.edit_device.text().strip() or "cuda:0"
        self.edit_yolo_conf.interpretText()
        conf = float(self.edit_yolo_conf.value())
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
        self.btn_uninstall_base.setEnabled(not self._ui_busy and bool(base["installed"]))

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
            widgets["local_edit"].setToolTip(local if local else "未选择本地权重，使用已安装的在线模型")
            widgets["local_clear"].setEnabled(not self._ui_busy and bool(local))
            widgets["uninstall"].setEnabled(not self._ui_busy and installed)

        for provider, family in RTM_FAMILIES.items():
            widgets = self._rtm_widgets[provider]
            combo = widgets["combo"]
            installed_list = []
            for bundle_id, _label in family["variants"]:
                if self.manager.bundle_installed(bundle_id):
                    info = self.manager.installed_info(bundle_id) or {}
                    installed_list.append((str(info.get("installed_at") or ""), bundle_id, info))
            installed_list.sort(key=lambda item: item[0])
            active_bundle = installed_list[-1][1] if installed_list else ""
            if active_bundle and provider not in self._rtm_synced:
                index = combo.findData(active_bundle)
                if index >= 0:
                    combo.blockSignals(True)
                    combo.setCurrentIndex(index)
                    combo.blockSignals(False)
                self._rtm_synced.add(provider)
            selected_bundle = self._selected_rtm_bundle(provider)
            selected_installed = self.manager.bundle_installed(selected_bundle)
            manifest = self.manager.installed_info(selected_bundle) or {}
            local = self.manager.custom_weight(selected_bundle, self.settings)
            if selected_installed:
                repo = str(manifest.get("repo_id") or "")
                revision = str(manifest.get("revision") or "")[:10]
                text = f"状态：已安装（{repo}@{revision}）" if repo else "状态：已安装"
            elif active_bundle:
                text = f"状态：未安装（当前生效版本：{self._rtm_variant_label(provider, active_bundle)}）"
            else:
                text = "状态：未安装"
            if local:
                text += " · 当前使用本地权重"
                if not base["installed"] and not active_bundle:
                    text += " · 使用本地权重前需下载共享运行环境"
                elif base["installed"] and not self.manager.addon_installed("rtm"):
                    text += " · 还需 RTM 姿态运行组件（重新打开弹窗或重新选择本地权重会提示安装）"
            widgets["status"].setText(text)
            widgets["local_edit"].setText(local)
            widgets["local_edit"].setToolTip(local if local else "未选择本地权重，使用已安装的在线 RTM 模型")
            widgets["install"].setText("重新下载/校验" if selected_installed else "下载并安装")
            widgets["local_clear"].setEnabled(not self._ui_busy and bool(local))
            widgets["uninstall"].setEnabled(not self._ui_busy and selected_installed)

    def _set_busy(self, busy: bool) -> None:
        self._ui_busy = bool(busy)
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
        for provider in RTM_FAMILIES:
            widgets = self._rtm_widgets[provider]
            widgets["combo"].setEnabled(not busy)
            widgets["install"].setEnabled(not busy)
            widgets["uninstall"].setEnabled(
                not busy and self.manager.bundle_installed(self._selected_rtm_bundle(provider))
            )
            widgets["local_pick"].setEnabled(not busy)
            widgets["local_clear"].setEnabled(
                not busy and bool(self.manager.custom_weight(self._selected_rtm_bundle(provider), self.settings))
            )
        self.edit_device.setEnabled(not busy)
        self.edit_yolo_conf.setEnabled(not busy)
        for widget in (
            self.edit_vlm_base_url,
            self.edit_vlm_model,
            self.edit_vlm_api_key,
            self.spin_vlm_concurrency,
            self.spin_vlm_timeout,
        ):
            widget.setEnabled(not busy)
        self.btn_vlm_key_clear.setEnabled(
            not busy and bool(str(getattr(self.settings, "vlm_api_key", "") or ""))
        )
        self.btn_vlm_test.setEnabled(not busy)
        self.btn_cancel_task.setEnabled(busy)
        # Closing remains allowed while a background task is running.

    # ---------- local weights ----------
    def _set_local_weight(self, bundle_id: str, path: str) -> None:
        path = (path or "").strip()
        if not path:
            return
        setattr(self.settings, _weight_attr(bundle_id), path)
        self._sync_advanced_fields()
        self._settings_dirty = True
        self._persist_settings()

    def _clear_local_weight(self, bundle_id: str) -> None:
        setattr(self.settings, _weight_attr(bundle_id), "")
        self._sync_advanced_fields()
        self._settings_dirty = True
        self._persist_settings()

    def _has_rtm_local_weight(self) -> bool:
        for attr in RTM_WEIGHT_ATTRS.values():
            value = str(getattr(self.settings, attr, "") or "").strip()
            if value and os.path.isfile(value):
                return True
        return False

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
        elif bundle_id in RTM_POSE_VARIANTS:
            provider = RTM_POSE_VARIANTS[bundle_id]["provider"]
            self._pick_rtm_local_weight(provider)

    def _pick_rtm_local_weight(self, provider: str) -> None:
        attr = RTM_WEIGHT_ATTRS[provider]
        current = str(getattr(self.settings, attr, "") or "").strip()
        start = os.path.dirname(current) if current and os.path.isfile(current) else ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            f"选择 {provider.upper() if provider != 'rtmpose' else 'RTMPose'} 本地 ONNX 权重",
            start,
            "ONNX 模型 (*.onnx);;所有文件 (*.*)",
        )
        if path:
            self._set_local_weight(RTM_FAMILIES[provider]["variants"][0][0], path)
            self._maybe_offer_rtm_runtime()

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
        if self.controller.is_busy():
            return
        if QMessageBox.question(
            self,
            "需要共享运行环境",
            "已选择本地权重。运行模型还需要下载并安装共享运行环境（约 3.59 GiB，所有模型通用）。\n是否现在下载安装？",
        ) == QMessageBox.Yes:
            self._start_task("install_base", title="共享运行环境")

    def _maybe_offer_rtm_addon(self) -> None:
        if not self._has_rtm_local_weight() or self.controller.is_busy():
            return
        if not self.manager.base_installed():
            self._maybe_offer_base_runtime()
            return
        if self.manager.addon_installed("rtm"):
            return
        if QMessageBox.question(
            self,
            "需要 RTM 姿态运行组件",
            "使用本地 RTMO / RTMPose / RTMW 权重需要安装 RTM 姿态运行组件（exe 内置 ONNX Runtime GPU/CPU + rtmlib，"
            "约 205 MB，解压到共享运行环境；CUDA 优先，无可用 GPU 回退 CPU，不常驻显存）。\n是否现在安装？",
        ) == QMessageBox.Yes:
            self._start_task("install_addon", title="RTM 姿态运行组件")

    def _maybe_offer_rtm_runtime(self) -> None:
        if not self._has_rtm_local_weight():
            return
        if not self.manager.base_installed():
            self._maybe_offer_base_runtime()
            return
        if not self.manager.addon_installed("rtm"):
            self._maybe_offer_rtm_addon()

    def _offer_missing_rtm_addon_on_open(self) -> None:
        if not self.isVisible() or self.controller.is_busy():
            return
        if not self._has_rtm_local_weight():
            return
        if self.manager.base_installed() and not self.manager.addon_installed("rtm"):
            self._maybe_offer_rtm_addon()

    # ---------- async tasks (background controller) ----------
    def _start_task(self, action: str, bundle_id: Optional[str] = None, title: str = "") -> None:
        if self.controller.is_busy():
            return
        self._sync_advanced_fields()
        # UI-level guards / confirmations before spawning the worker.
        if action == "uninstall_bundle" and bundle_id and self.manager.bundle_installed(bundle_id):
            if QMessageBox.question(
                self,
                "卸载模型",
                f"将删除 {_bundle_title(bundle_id)} 的模型文件与独立运行环境，"
                "其他模型和共享运行环境不受影响（已选择的本地权重路径会保留）。是否继续？",
            ) != QMessageBox.Yes:
                return
        if action == "uninstall_base":
            status = self.manager.status()["bundles"]
            dependents = [bid for bid in CATALOG_BUNDLE_IDS if (status.get(bid) or {}).get("installed")]
            if dependents:
                QMessageBox.information(
                    self,
                    "无法卸载运行环境",
                    "以下模型仍依赖共享运行环境，请先卸载它们：\n"
                    + "\n".join(_bundle_title(b) for b in dependents),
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
        if not self.controller.start(action, bundle_id, title=title):
            self._set_busy(False)

    def _cancel_current(self) -> None:
        if self.controller.is_busy():
            self.controller.cancel()
            self.btn_cancel_task.setEnabled(False)
            self.lbl_progress.setText("正在取消（等待当前分块结束并清理临时文件）...")

    def _on_progress(self, done: int, total: int, message: str) -> None:
        if total > 0:
            self.progress.setValue(max(0, min(1000, int(round(done * 1000.0 / total)))))
        self.lbl_progress.setText(message)

    def _on_busy_changed(self, busy: bool) -> None:
        if busy:
            self._set_busy(True)
            self.progress.setValue(self.controller.progress_percent())
            last_message = self.controller.last_progress()[2]
            if last_message:
                self.lbl_progress.setText(last_message)
        else:
            self._set_busy(False)
            self._refresh_status()

    def _on_succeeded(self, action: str, result) -> None:
        self._set_busy(False)
        self._refresh_status()
        if action == "install_base":
            self.lbl_progress.setText("共享运行环境安装完成")
            if self.isVisible():
                QMessageBox.information(self, "共享运行环境", "共享运行环境安装完成，所有模型可自动使用。")
            if (
                self.isVisible()
                and self._has_rtm_local_weight()
                and not self.manager.addon_installed("rtm")
                and not self.controller.is_busy()
            ):
                self._maybe_offer_rtm_addon()
        elif action == "install_bundle":
            title = result.get("title", "") if isinstance(result, dict) else ""
            license_text = result.get("license", "") if isinstance(result, dict) else ""
            self.lbl_progress.setText(f"{title} 安装并自检完成")
            if self.isVisible():
                QMessageBox.information(
                    self,
                    "模型安装完成",
                    f"{title} 已安装并通过自检，已自动配置使用。\n"
                    "如需改用其他权重，可在该模型卡片中点击“选择本地权重…”。\n"
                    f"许可: {license_text}",
                )
        elif action == "install_addon":
            self.lbl_progress.setText("RTM 姿态运行组件安装完成")
            if self.isVisible():
                QMessageBox.information(
                    self,
                    "RTM 姿态运行组件",
                    "RTM 姿态运行组件（ONNX Runtime GPU/CPU + rtmlib）已安装完成，本地 RTMO/RTMPose/RTMW 权重可使用。",
                )
        elif action == "uninstall_bundle":
            self.lbl_progress.setText("模型已卸载")
        elif action == "uninstall_base":
            self.lbl_progress.setText("共享运行环境已卸载")

    def _on_failed(self, action: str, message: str) -> None:
        self._set_busy(False)
        self._refresh_status()
        self.lbl_progress.setText(f"操作失败/取消: {message}")
        if self.isVisible():
            QMessageBox.warning(self, "模型配置操作失败", message)

    # ---------- close handling (never blocks on background tasks) ----------
    def accept(self) -> None:
        self._finalize_settings()
        self._wait_vlm_test()
        super().accept()

    def reject(self) -> None:
        self._finalize_settings()
        self._wait_vlm_test()
        super().reject()

    def closeEvent(self, event) -> None:
        self._finalize_settings()
        self._wait_vlm_test()
        super().closeEvent(event)
