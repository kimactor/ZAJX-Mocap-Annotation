# -*- coding: utf-8 -*-
"""Fine-tune YOLO detect from the GUI.

Runs the bundled ``providers/yolo_train_worker.py`` with an external training
Python (torch + ultralytics, e.g. LocalTrainServer env pp) in a QProcess,
starting from a chosen base checkpoint (default: the current YOLO detect local
weight, e.g. detect_v3_field best.pt) on the dataset YAML exported by the
MCRec review window. Shows the ultralytics log, epoch progress/mAP and can stop
the process tree; on success the new best.pt can be applied as the YOLO detect
local weight in one click.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from datetime import datetime
from typing import Optional

from PySide6.QtCore import QProcess, QProcessEnvironment, QSettings, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from zajx_mocap_annotation.config.paths import get_app_root_dir

from .export_registry import recent_exports
from .gpu import query_free_vram_mb
from .providers.process_client import worker_script_path

WORKER_SCRIPT = "yolo_train_worker.py"
_ORG = "ZAJX"
_APP = "MocapAnnotation"


def default_train_python() -> str:
    """Shared app runtime base (torch cu128 + ultralytics) when installed; works on RTX 50 series."""
    root = os.path.join(get_app_root_dir(), "data", "runtime-base")
    try:
        for name in sorted(os.listdir(root)):
            candidate = os.path.join(root, name, "python.exe")
            if os.path.isfile(candidate):
                return candidate
    except OSError:
        pass
    return ""


def default_dataset_yaml() -> str:
    """Latest exported MCRec YOLO detect dataset YAML from the export registry."""
    try:
        for entry in recent_exports():
            if str(entry.get("task") or "") == "detect":
                path = str(entry.get("yaml_path") or "")
                if path and os.path.isfile(path):
                    return path
    except Exception:  # noqa: BLE001 - registry is optional
        pass
    return ""


def validate_train_inputs(
    python_exe: str,
    data_yaml: str,
    base_weights: str,
    project_dir: str,
    name: str,
) -> Optional[str]:
    """Return a user-facing validation error, or None when the inputs look usable."""
    python_exe = (python_exe or "").strip()
    data_yaml = (data_yaml or "").strip()
    base_weights = (base_weights or "").strip()
    project_dir = (project_dir or "").strip()
    name = (name or "").strip()
    if not python_exe or not os.path.isfile(python_exe):
        return "请选择可用的训练环境 Python（需含 torch + ultralytics，如 LocalTrainServer\\env\\pp\\python.exe）"
    if not data_yaml or not os.path.isfile(data_yaml):
        return "数据集 YAML 不存在，请先导出 YOLO 检测数据集或选择 data.yaml"
    if not base_weights or not os.path.isfile(base_weights):
        return "初始权重不存在，请选择微调起点的 .pt 权重（如 detect_v3_field\\weights\\best.pt）"
    if not project_dir:
        return "请选择输出目录"
    if not name:
        return "请填写训练名称"
    if any(ch in name for ch in '\\/:*?"<>|'):
        return '训练名称不能包含 \\ / : * ? " < > | 等字符'
    target = os.path.join(project_dir, name)
    if os.path.isdir(target) and os.listdir(target):
        return f"输出目录中已存在同名训练：{target}\n请更换训练名称"
    return None


def build_train_command(python_exe: str, worker_script: str, params: dict) -> list[str]:
    return [
        str(python_exe),
        str(worker_script),
        "--data",
        str(params["data"]),
        "--base",
        str(params["base"]),
        "--epochs",
        str(int(params["epochs"])),
        "--imgsz",
        str(int(params["imgsz"])),
        "--batch",
        str(int(params["batch"])),
        "--lr0",
        str(float(params["lr0"])),
        "--lrf",
        str(float(params["lrf"])),
        "--patience",
        str(int(params["patience"])),
        "--device",
        str(params["device"]),
        "--project",
        str(params["project"]),
        "--name",
        str(params["name"]),
        "--result-file",
        str(params.get("result_file", "")),
    ]


class TrainYoloDialog(QDialog):
    """GUI wrapper around providers/yolo_train_worker.py (external ultralytics env).

    The dialog is persistent and non-modal: closing only hides it and a running
    training QProcess keeps going in the background (reopen from the main
    window's 训练 YOLO button to view progress/log or stop).
    """

    progressChanged = Signal(int, int)
    stateChanged = Signal(bool, str)

    def __init__(self, window, parent=None):
        super().__init__(parent or window)
        self.window = window
        self.settings = window.model_settings
        self._process: Optional[QProcess] = None
        self._result_file = ""
        self._stdout_buffer = ""
        self._stderr_buffer = ""
        self._done_payload: dict = {}
        self._fail_message = ""
        self._best_path = ""
        self._qs = QSettings(_ORG, _APP)

        self.setWindowTitle("训练 YOLO（微调检测模型）")
        self.setMinimumWidth(880)
        root = QVBoxLayout(self)
        root.setSpacing(7)

        intro = QLabel(
            "在独立进程中用外部训练环境微调 YOLO 检测模型（默认沿用 v3 微调超参：lr0/lrf 0.001、patience 20、aug、close_mosaic 10）。\n"
            "初始权重填要基于的 .pt（如 detect_v3_field\\weights\\best.pt）；训练输出到 <输出目录>/<训练名称>。\n"
            "训练在后台运行：关闭本窗口不会中断，主界面「训练 YOLO…」按钮显示 epoch 进度，可随时重新打开查看日志或停止。"
        )
        intro.setWordWrap(True)
        root.addWidget(intro)

        self.edit_data = QLineEdit(self._initial(
            "mcrec/train_data", "", fallback=default_dataset_yaml()
        ))
        self.edit_data.setPlaceholderText("由 MCRec「导出 YOLO 检测」生成的 data.yaml")
        root.addLayout(self._row("数据集 YAML：", self.edit_data, [
            ("浏览…", self._browse_data, "btn_browse_data"),
            ("最近 MCRec 导出", self._use_recent_export, "btn_recent_data"),
        ]))

        current_weights = str(getattr(self.settings, "yolo_detect_weights", "") or "")
        weights_fallback = current_weights if current_weights and os.path.isfile(current_weights) else ""
        self.edit_base = QLineEdit(self._initial("mcrec/train_base_weights", "", fallback=weights_fallback))
        self.edit_base.setPlaceholderText("微调起点的 .pt 权重（默认当前 YOLO 检测本地权重）")
        root.addLayout(self._row("初始权重（.pt）：", self.edit_base, [
            ("浏览权重…", self._browse_base, "btn_browse_base"),
        ]))

        self.edit_python = QLineEdit(self._initial("mcrec/train_python", "", fallback=default_train_python()))
        self.edit_python.setPlaceholderText(
            "默认共享运行环境（torch cu128 + ultralytics，支持 RTX 50 系）；也可指定其他含 torch + ultralytics 的 python.exe"
        )
        root.addLayout(self._row("训练环境 Python：", self.edit_python, [
            ("浏览…", self._browse_python, "btn_browse_python"),
        ]))

        runs_fallback = os.path.join(get_app_root_dir(), "runs", "yolo_train")
        self.edit_runs = QLineEdit(self._initial("mcrec/train_runs_dir", "", fallback=runs_fallback))
        root.addLayout(self._row("输出目录：", self.edit_runs, [
            ("浏览…", self._browse_runs, "btn_browse_runs"),
        ]))
        hint_out = QLabel("训练结果保存到 <输出目录>/<训练名称>/，含 weights/best.pt；完成后可在「模型配置 → 最近训练」或本窗口一键设为 YOLO 检测权重。")
        hint_out.setStyleSheet("color: #94a3b8; font-size: 11px;")
        hint_out.setWordWrap(True)
        root.addWidget(hint_out)

        default_name = f"detect_{datetime.now():%Y%m%d_%H%M}"
        self.edit_name = QLineEdit(self._initial("mcrec/train_name", "", fallback=default_name))
        root.addLayout(self._row("训练名称：", self.edit_name, []))

        params_row = QHBoxLayout()
        params_row.setSpacing(6)
        self.edit_epochs = self._param_edit(params_row, "epochs", "60")
        self.edit_batch = self._param_edit(params_row, "batch", "16")
        self.edit_imgsz = self._param_edit(params_row, "imgsz", "640")
        self.edit_patience = self._param_edit(params_row, "patience", "20")
        self.edit_lr0 = self._param_edit(params_row, "lr0", "0.001")
        self.edit_lrf = self._param_edit(params_row, "lrf", "0.001")
        params_row.addStretch(1)
        root.addLayout(params_row)

        device = str(getattr(self.settings, "device", "") or "cuda:0")
        self.lbl_device = QLabel(f"训练设备：{device}（与模型配置一致） · 停止训练会结束整个训练进程树")
        self.lbl_device.setStyleSheet("color: #94a3b8; font-size: 11px;")
        root.addWidget(self.lbl_device)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        root.addWidget(self.progress)
        self.lbl_status = QLabel("就绪")
        self.lbl_status.setWordWrap(True)
        root.addWidget(self.lbl_status)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(600)
        self.log.setMinimumHeight(170)
        self.log.setStyleSheet("font-family: Consolas, 'Microsoft YaHei UI'; font-size: 11px;")
        root.addWidget(self.log, 1)

        btn_row = QHBoxLayout()
        self.btn_start = QPushButton("开始训练")
        self.btn_start.clicked.connect(self._on_start)
        self.btn_stop = QPushButton("停止训练")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._on_stop)
        self.btn_apply = QPushButton("设为 YOLO 检测权重")
        self.btn_apply.setEnabled(False)
        self.btn_apply.setToolTip("把训练产出的 best.pt 写为当前 YOLO 检测本地权重并保存配置")
        self.btn_apply.clicked.connect(self._on_apply_best)
        self.btn_close = QPushButton("关闭")
        self.btn_close.setToolTip("关闭窗口不会中断训练，训练继续在后台运行")
        self.btn_close.clicked.connect(self.hide)
        btn_row.addWidget(self.btn_start)
        btn_row.addWidget(self.btn_stop)
        btn_row.addWidget(self.btn_apply)
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_close)
        root.addLayout(btn_row)

    # ---------- helpers ----------
    def _initial(self, key: str, default: str, fallback: str = "") -> str:
        value = str(self._qs.value(key, default) or "").strip()
        if value:
            return value
        return fallback or default

    def _row(self, label: str, edit: QLineEdit, buttons: list) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(6)
        lbl = QLabel(label)
        lbl.setFixedWidth(120)
        row.addWidget(lbl)
        row.addWidget(edit, 1)
        for text, handler, attr in buttons:
            btn = QPushButton(text)
            btn.clicked.connect(handler)
            row.addWidget(btn)
            setattr(self, attr, btn)
        return row

    def _param_edit(self, row: QHBoxLayout, key: str, default: str) -> QLineEdit:
        row.addWidget(QLabel(f"{key}:"))
        edit = QLineEdit(self._initial(f"mcrec/train_{key}", "", fallback=default))
        edit.setFixedWidth(64)
        row.addWidget(edit)
        return edit

    def _browse_data(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择数据集 YAML", self.edit_data.text().strip(), "YAML (*.yaml *.yml)")
        if path:
            self.edit_data.setText(path)

    def _use_recent_export(self) -> None:
        path = default_dataset_yaml()
        if not path:
            QMessageBox.information(self, "训练 YOLO", "没有可用的 MCRec YOLO 检测导出记录，请先在主窗口点击「导出 YOLO 检测」。")
            return
        self.edit_data.setText(path)

    def _browse_base(self) -> None:
        start = os.path.dirname(self.edit_base.text().strip()) if self.edit_base.text().strip() else ""
        path, _ = QFileDialog.getOpenFileName(self, "选择初始权重（微调起点）", start, "PyTorch 权重 (*.pt);;All Files (*.*)")
        if path:
            self.edit_base.setText(path)

    def _browse_python(self) -> None:
        start = os.path.dirname(self.edit_python.text().strip()) if self.edit_python.text().strip() else ""
        path, _ = QFileDialog.getOpenFileName(self, "选择训练环境 Python", start, "Python (python.exe);;All Files (*.*)")
        if path:
            self.edit_python.setText(path)

    def _browse_runs(self) -> None:
        start = self.edit_runs.text().strip() if os.path.isdir(self.edit_runs.text().strip()) else ""
        folder = QFileDialog.getExistingDirectory(self, "选择训练输出目录", start)
        if folder:
            self.edit_runs.setText(folder)

    def _save_settings(self) -> None:
        pairs = (
            ("mcrec/train_data", self.edit_data.text().strip()),
            ("mcrec/train_base_weights", self.edit_base.text().strip()),
            ("mcrec/train_python", self.edit_python.text().strip()),
            ("mcrec/train_runs_dir", self.edit_runs.text().strip()),
            ("mcrec/train_name", self.edit_name.text().strip()),
            ("mcrec/train_epochs", self.edit_epochs.text().strip()),
            ("mcrec/train_batch", self.edit_batch.text().strip()),
            ("mcrec/train_imgsz", self.edit_imgsz.text().strip()),
            ("mcrec/train_patience", self.edit_patience.text().strip()),
            ("mcrec/train_lr0", self.edit_lr0.text().strip()),
            ("mcrec/train_lrf", self.edit_lrf.text().strip()),
        )
        for key, value in pairs:
            if value:
                self._qs.setValue(key, value)

    def _set_running(self, running: bool) -> None:
        widgets = (
            self.edit_data,
            self.edit_base,
            self.edit_python,
            self.edit_runs,
            self.edit_name,
            self.edit_epochs,
            self.edit_batch,
            self.edit_imgsz,
            self.edit_patience,
            self.edit_lr0,
            self.edit_lrf,
            self.btn_browse_data,
            self.btn_recent_data,
            self.btn_browse_base,
            self.btn_browse_python,
            self.btn_browse_runs,
        )
        for widget in widgets:
            widget.setEnabled(not running)
        self.btn_start.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        self.btn_close.setEnabled(True)

    def _append_log(self, line: str) -> None:
        self.log.appendPlainText(line)

    # ---------- start / stop ----------
    def _on_start(self) -> None:
        if self._process is not None and self._process.state() != QProcess.NotRunning:
            return
        data_yaml = self.edit_data.text().strip()
        base_weights = self.edit_base.text().strip()
        python_exe = self.edit_python.text().strip()
        runs_dir = self.edit_runs.text().strip()
        name = self.edit_name.text().strip()
        error = validate_train_inputs(python_exe, data_yaml, base_weights, runs_dir, name)
        if error:
            QMessageBox.warning(self, "训练 YOLO", error)
            return
        try:
            epochs = int(self.edit_epochs.text().strip())
            batch = int(self.edit_batch.text().strip())
            imgsz = int(self.edit_imgsz.text().strip())
            patience = int(self.edit_patience.text().strip())
            lr0 = float(self.edit_lr0.text().strip())
            lrf = float(self.edit_lrf.text().strip())
            if epochs < 1 or batch < 1 or imgsz < 32 or patience < 1 or lr0 <= 0 or lrf <= 0:
                raise ValueError
        except ValueError:
            QMessageBox.warning(
                self, "训练 YOLO", "请检查训练参数：epochs/batch/imgsz/patience 为正整数，lr0/lrf 为正数。"
            )
            return
        device = str(getattr(self.settings, "device", "") or "cuda:0").strip() or "cuda:0"
        if not device.lower().startswith("cpu"):
            free = query_free_vram_mb(device)
            if free is not None and free < 4096:
                reply = QMessageBox.question(
                    self,
                    "显存偏低",
                    f"当前 GPU 空闲显存约 {free / 1024:.1f} GB，训练可能显存不足（OOM）。\n仍要继续训练吗？",
                )
                if reply != QMessageBox.Yes:
                    return
        worker_script = worker_script_path(WORKER_SCRIPT)
        if not os.path.isfile(worker_script):
            QMessageBox.warning(self, "训练 YOLO", f"找不到训练 worker 脚本：{worker_script}")
            return
        try:
            os.makedirs(runs_dir, exist_ok=True)
        except OSError as exc:
            QMessageBox.warning(self, "训练 YOLO", f"无法创建输出目录：{exc}")
            return
        self._save_settings()
        fd, self._result_file = tempfile.mkstemp(prefix="zajx_train_", suffix=".json")
        os.close(fd)
        try:
            os.remove(self._result_file)
        except OSError:
            pass
        params = {
            "data": data_yaml,
            "base": base_weights,
            "epochs": epochs,
            "imgsz": imgsz,
            "batch": batch,
            "lr0": lr0,
            "lrf": lrf,
            "patience": patience,
            "device": device,
            "project": runs_dir,
            "name": name,
            "result_file": self._result_file,
        }
        cmd = build_train_command(python_exe, worker_script, params)
        self._done_payload = {}
        self._fail_message = ""
        self._best_path = ""
        self._stdout_buffer = ""
        self._stderr_buffer = ""
        self.btn_apply.setEnabled(False)
        self.log.clear()
        self._append_log("$ " + " ".join(cmd))
        self.progress.setRange(0, epochs)
        self.progress.setValue(0)
        self.lbl_status.setText("训练启动中…")
        self._set_running(True)
        self.stateChanged.emit(True, "")
        process = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUTF8", "1")
        env.insert("PYTHONIOENCODING", "utf-8")
        process.setProcessEnvironment(env)
        process.setWorkingDirectory(runs_dir)
        process.readyReadStandardOutput.connect(self._on_stdout)
        process.readyReadStandardError.connect(self._on_stderr)
        process.finished.connect(self._on_finished)
        process.errorOccurred.connect(self._on_error)
        self._process = process
        process.start(cmd[0], cmd[1:])

    def _on_stop(self) -> None:
        process = self._process
        if process is None or process.state() == QProcess.NotRunning:
            return
        pid = int(process.processId() or 0)
        self.lbl_status.setText("正在停止训练…")
        if pid > 0 and os.name == "nt":
            try:
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True, timeout=20)
            except Exception:  # noqa: BLE001 - fall back to Qt kill
                process.kill()
        else:
            process.kill()

    # ---------- process output ----------
    def _on_stdout(self) -> None:
        process = self._process
        if process is None:
            return
        self._stdout_buffer += bytes(process.readAllStandardOutput()).decode("utf-8", "replace")
        while "\n" in self._stdout_buffer:
            line, self._stdout_buffer = self._stdout_buffer.split("\n", 1)
            self._handle_line(line.rstrip("\r"))

    def _on_stderr(self) -> None:
        process = self._process
        if process is None:
            return
        self._stderr_buffer += bytes(process.readAllStandardError()).decode("utf-8", "replace")
        while "\n" in self._stderr_buffer:
            line, self._stderr_buffer = self._stderr_buffer.split("\n", 1)
            line = line.rstrip("\r")
            if line.strip():
                self._append_log(line)

    def _handle_line(self, line: str) -> None:
        if line.startswith("__TRAIN_EPOCH__"):
            try:
                data = json.loads(line[len("__TRAIN_EPOCH__"):].strip())
            except ValueError:
                data = {}
            epoch = int(data.get("epoch") or 0)
            total = int(data.get("total") or 0)
            if total > 0:
                self.progress.setRange(0, total)
            self.progress.setValue(max(0, min(epoch, self.progress.maximum())))

            def fmt(value) -> str:
                return f"{value:.3f}" if isinstance(value, (int, float)) else "-"

            self.lbl_status.setText(
                f"训练中：epoch {epoch}/{total} · mAP50 {fmt(data.get('map50'))} · "
                f"mAP50-95 {fmt(data.get('map50_95'))} · P {fmt(data.get('precision'))} · R {fmt(data.get('recall'))}"
            )
            self.progressChanged.emit(epoch, total)
            return
        if line.startswith("__TRAIN_DONE__"):
            try:
                self._done_payload = json.loads(line[len("__TRAIN_DONE__"):].strip())
            except ValueError:
                pass
            return
        if line.startswith("__TRAIN_FAILED__"):
            self._fail_message = line[len("__TRAIN_FAILED__"):].strip()
            return
        self._append_log(line)

    def _flush_buffers(self) -> None:
        for attr, flush in (("_stdout_buffer", self._handle_line), ("_stderr_buffer", None)):
            text = getattr(self, attr, "")
            if text.strip():
                if flush is not None:
                    self._handle_line(text.rstrip("\r\n"))
                else:
                    self._append_log(text.rstrip("\r\n"))
            setattr(self, attr, "")

    def _on_error(self, error) -> None:
        if error == QProcess.FailedToStart:
            self._set_running(False)
            self.lbl_status.setText("训练进程启动失败：请检查训练环境 Python 路径是否可执行")
            self._append_log("[错误] 训练进程启动失败（FailedToStart）")
            self._process = None
            self.stateChanged.emit(False, self.lbl_status.text())

    def _on_finished(self, exit_code: int, exit_status) -> None:
        self._flush_buffers()
        payload = dict(self._done_payload or {})
        if not payload and self._result_file and os.path.isfile(self._result_file):
            try:
                with open(self._result_file, "r", encoding="utf-8") as f:
                    payload = json.load(f)
            except (OSError, ValueError):
                payload = {}
        if self._result_file:
            try:
                os.remove(self._result_file)
            except OSError:
                pass
        self._process = None
        self._set_running(False)
        if exit_code == 0 and payload.get("ok"):
            best = str(payload.get("best") or "")
            save_dir = str(payload.get("save_dir") or "")
            self._best_path = best
            self.btn_apply.setEnabled(bool(best and os.path.isfile(best)))
            self.progress.setValue(self.progress.maximum())
            self.lbl_status.setText(
                f"训练完成：{save_dir}" + (f"\nbest.pt：{best}" if best else "")
            )
            self._append_log(f"[完成] save_dir={save_dir} best={best}")
        else:
            reason = str(payload.get("error") or self._fail_message or "").strip()
            self.lbl_status.setText("训练未成功：" + (reason or f"exit code {exit_code}"))
            self._append_log("[失败] " + (reason or f"exit code {exit_code}"))
        self.stateChanged.emit(False, self.lbl_status.text().replace("\n", " "))

    def _on_apply_best(self) -> None:
        if not self._best_path or not os.path.isfile(self._best_path):
            return
        self.window.model_settings.yolo_detect_weights = self._best_path
        self.window._apply_runtime_settings(self.window.model_settings)
        self.lbl_status.setText(f"已设为当前 YOLO 检测本地权重：{self._best_path}")
        self.btn_apply.setEnabled(False)

    # ---------- background lifecycle / closing ----------
    def is_running(self) -> bool:
        process = self._process
        return bool(process is not None and process.state() != QProcess.NotRunning)

    def stop_for_close(self) -> None:
        """Kill the training process tree when the main window exits."""
        process = self._process
        if process is not None and process.state() != QProcess.NotRunning:
            pid = int(process.processId() or 0)
            if pid > 0 and os.name == "nt":
                try:
                    subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True, timeout=20)
                except Exception:  # noqa: BLE001 - best effort on exit
                    process.kill()
            else:
                process.kill()
            process.waitForFinished(5000)
        self._process = None

    def reject(self) -> None:
        # Closing the dialog only hides it; a running training keeps going in the background.
        self.hide()

    def closeEvent(self, event) -> None:
        event.ignore()
        self.hide()
