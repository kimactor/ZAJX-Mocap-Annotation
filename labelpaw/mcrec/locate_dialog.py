# -*- coding: utf-8 -*-
"""Dialog for entering/suggesting LocateAnything3B coarse-label categories."""
from __future__ import annotations

import re

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

SUGGESTED_CATEGORIES = (
    "person",
    "face",
    "head",
    "hand",
    "box",
    "bag",
    "backpack",
    "suitcase",
    "bottle",
    "cup",
    "bowl",
    "book",
    "cell phone",
    "laptop",
    "chair",
    "dining table",
    "bicycle",
    "car",
    "sports ball",
    "tool",
    "pallet",
    "container",
)
PRESET_QUERIES = {
    "人物 + 随身物品": ("person", "bag", "backpack", "box", "bottle", "cup"),
    "人物 + 场景物体": ("person", "chair", "dining table", "laptop", "book", "bottle"),
    "仅人物": ("person",),
}

_DIALOG_QSS = """
QDialog { background: #0b1220; color: #e2e8f0; }
QLabel { color: #cbd5e1; }
QLabel#locTitle { color: #f8fafc; font-size: 14px; font-weight: 600; }
QLabel#locHint { color: #94a3b8; font-size: 11px; }
QLineEdit {
    background: #111827; color: #e2e8f0; border: 1px solid #334155;
    border-radius: 5px; padding: 5px 8px;
}
QPushButton {
    background: #1e293b; color: #e2e8f0; border: 1px solid #334155;
    border-radius: 6px; padding: 4px 9px;
}
QPushButton:hover { background: #273449; }
QCheckBox { color: #cbd5e1; spacing: 6px; }
QFrame#locCard { background: #111827; border: 1px solid #334155; border-radius: 8px; }
"""


def parse_query_categories(raw: str) -> list[str]:
    parts = re.split(r"</c>|[,，、;\n\r]+", raw or "")
    result: list[str] = []
    seen: set[str] = set()
    for part in parts:
        text = part.strip()
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        result.append(text)
    return result


class LocateAnythingDialog(QDialog):
    def __init__(self, current_query: str = "person</c>box", parent=None):
        super().__init__(parent)
        self.setWindowTitle("LocateAnything3B 粗标")
        self.setMinimumWidth(660)
        self.setStyleSheet(_DIALOG_QSS)
        self._suggestion_checks: dict[str, QCheckBox] = {}

        root = QVBoxLayout(self)
        root.setSpacing(9)
        title = QLabel("LocateAnything3B 物体粗标", objectName="locTitle")
        root.addWidget(title)
        intro = QLabel(
            "输入或勾选要在当前帧当前相机定位的物体类别（建议使用英文单词，多个类别用 </c> 分隔）。\n"
            "检测结果会作为紫色待确认物体框加入，并与原有 MCIS 物体框同时显示；重复运行只替换上次未确认的 "
            "LocateAnything 建议。单帧完成后默认自动释放显存，不长时间占用显存。",
            objectName="locHint",
        )
        intro.setWordWrap(True)
        root.addWidget(intro)

        query_row = QHBoxLayout()
        query_row.setSpacing(6)
        query_row.addWidget(QLabel("查询类别:"))
        self.editQuery = QLineEdit()
        self.editQuery.setPlaceholderText("person</c>box</c>bag")
        self.editQuery.setText(str(current_query or ""))
        self.editQuery.setToolTip("多个类别用 </c> 分隔，也支持逗号或换行；例如 person</c>box</c>bag")
        query_row.addWidget(self.editQuery, 1)
        root.addLayout(query_row)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(6)
        preset_row.addWidget(QLabel("常用组合:"))
        for name, categories in PRESET_QUERIES.items():
            button = QPushButton(name)
            button.clicked.connect(lambda checked=False, cats=categories: self.set_categories(cats))
            preset_row.addWidget(button)
        preset_row.addStretch(1)
        root.addLayout(preset_row)

        suggest_hint = QLabel("建议类别（勾选后自动加入上方查询，可多选；也可直接编辑查询框）:", objectName="locHint")
        suggest_hint.setWordWrap(True)
        root.addWidget(suggest_hint)

        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(6)
        columns = 4
        for index, category in enumerate(SUGGESTED_CATEGORIES):
            check = QCheckBox(category)
            check.setToolTip(f"勾选后将 {category} 加入 LocateAnything3B 查询类别")
            check.toggled.connect(lambda checked, cat=category: self._on_suggestion_toggled(cat, checked))
            grid.addWidget(check, index // columns, index % columns)
            self._suggestion_checks[category] = check
        root.addLayout(grid)

        note = QLabel("提示：LocateAnything3B 按类别文本定位；如果一个物体描述较复杂，可直接输入英文短语，例如 “red box” 或 “water bottle”。", objectName="locHint")
        note.setWordWrap(True)
        root.addWidget(note)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText("开始粗标")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self.editQuery.textChanged.connect(self._sync_checks_from_text)
        self._sync_checks_from_text(self.editQuery.text())

    def categories(self) -> list[str]:
        return parse_query_categories(self.editQuery.text())

    def query_text(self) -> str:
        return "</c>".join(self.categories())

    def set_categories(self, categories) -> None:
        cleaned = parse_query_categories("</c>".join(str(c) for c in categories))
        self.editQuery.blockSignals(True)
        self.editQuery.setText("</c>".join(cleaned))
        self.editQuery.blockSignals(False)
        self._sync_checks_from_text(self.editQuery.text())

    def _sync_checks_from_text(self, text: str) -> None:
        selected = {cat.casefold() for cat in parse_query_categories(text)}
        for category, check in self._suggestion_checks.items():
            wanted = category.casefold() in selected
            if check.isChecked() != wanted:
                check.blockSignals(True)
                check.setChecked(wanted)
                check.blockSignals(False)

    def _on_suggestion_toggled(self, category: str, checked: bool) -> None:
        current = self.categories()
        key = category.casefold()
        remaining = [item for item in current if item.casefold() != key]
        if checked:
            remaining.append(category)
        self.set_categories(remaining)

    def _on_accept(self) -> None:
        if not self.categories():
            QMessageBox.warning(self, "未选择类别", "请至少输入或勾选一个查询类别，例如 person</c>box。")
            return
        self.accept()
