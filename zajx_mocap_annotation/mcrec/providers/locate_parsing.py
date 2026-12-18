# -*- coding: utf-8 -*-
"""Stdlib-only parsing helpers for LocateAnything-3B answers."""
from __future__ import annotations

import re

_REF_BOX_RE = re.compile(r"<ref>(.*?)</ref>\s*<box>(.*?)</box>", re.DOTALL)
_INT_RE = re.compile(r"<(\d+)>")


def normalize_categories(raw) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        items = re.split(r"</c>|[,，、]", raw)
    elif isinstance(raw, (list, tuple)):
        items = [str(v) for v in raw]
    else:
        return []
    return [item.strip() for item in items if item and item.strip()]


def parse_answer(answer: str, width: int, height: int) -> list[dict]:
    """Parse ``<ref>label</ref><box><x1><y1><x2><y2></box>`` pairs into pixel boxes."""
    boxes: list[dict] = []
    if not answer or width <= 0 or height <= 0:
        return boxes
    for ref, content in _REF_BOX_RE.findall(answer):
        label = ref.strip() or "object"
        if content.strip().lower() in ("", "none"):
            continue
        numbers = [int(n) for n in _INT_RE.findall(content)]
        if len(numbers) < 4:
            continue
        x1, y1, x2, y2 = numbers[:4]
        px1 = max(0.0, min(float(width), x1 / 1000.0 * width))
        px2 = max(0.0, min(float(width), x2 / 1000.0 * width))
        py1 = max(0.0, min(float(height), y1 / 1000.0 * height))
        py2 = max(0.0, min(float(height), y2 / 1000.0 * height))
        if px2 - px1 <= 0.5 or py2 - py1 <= 0.5:
            continue
        boxes.append(
            {
                "label": label,
                "bbox": [round(px1, 2), round(py1, 2), round(px2, 2), round(py2, 2)],
            }
        )
    return boxes
