# -*- coding: utf-8 -*-
"""LAN VLM (OpenAI-compatible /v1/chat/completions) helpers for detection-box pre-review.

The service is expected to expose GET {base}/models and POST
{base}/chat/completions with an ``image_url`` data URL in the message content,
matching the configured ``vlm_base_url`` / ``vlm_model`` / ``vlm_api_key`` in
ModelSettings. Verdicts are strict three-way: lantern / not_lantern / uncertain
plus an integer confidence (0-100); only high-confidence decisions should be
applied automatically, everything else stays pending for manual review.
"""
from __future__ import annotations

import base64
import json
import re
import time
import urllib.error
import urllib.request
from typing import Optional

VLM_PROMPT = (
    "这是一张监控/现场录制的局部裁剪画面（暗光/红外，画面偏灰），红色矩形框标出了待判定的目标。\n"
    "请判断红框里的物体是不是要标注的灯笼（lantern）：灯笼/灯笼串/提灯，可能是点亮发光的，也可能是未点亮（暗的）的灯笼外壳/圆筒/椭圆体，常被长杆举着、手提或放在地面，带骨架、外壳、提手等结构。\n"
    "不是灯笼的情况包括：镜头光晕/眩光/光斑（没有实体结构）、吸顶灯或固定照明灯、反光、人的身体、其他物体。\n"
    "请只做最简短的判断（最多一句理由，不要长篇分析），最后一行只输出：verdict confidence\n"
    "verdict 只能是 lantern、not_lantern、uncertain 之一；confidence 是 0 到 100 的整数。不要输出其他内容。"
)

_VERDICT_RE = re.compile(r"(not_lantern|lantern|uncertain)\D{0,20}(\d{1,3})?")
MAX_TOKENS_FALLBACK = 262144
_MAX_TOKENS_RETRY = 8192


def api_url(base_url: str, path: str) -> str:
    base = (base_url or "").strip().rstrip("/")
    return base + "/" + str(path).lstrip("/")


def _headers(api_key: str) -> dict:
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    key = (api_key or "").strip()
    if key:
        headers["Authorization"] = "Bearer " + key
    return headers


def _request_json(
    method: str,
    url: str,
    payload: Optional[dict],
    api_key: str,
    timeout: float,
) -> dict:
    data = None
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=_headers(api_key), method=method)
    with urllib.request.urlopen(request, timeout=float(timeout)) as response:
        raw = response.read().decode("utf-8", "replace")
    try:
        return json.loads(raw)
    except ValueError as exc:
        raise ValueError("服务返回的不是有效 JSON") from exc


def _http_error_detail(exc: urllib.error.HTTPError) -> str:
    try:
        body = exc.read().decode("utf-8", "replace").strip()
    except Exception:  # noqa: BLE001 - best effort detail only
        body = ""
    if not body:
        return f"HTTP {exc.code}"
    try:
        parsed = json.loads(body)
        message = parsed.get("error", {}).get("message") if isinstance(parsed, dict) else None
        if isinstance(parsed, dict) and isinstance(parsed.get("error"), str):
            message = parsed.get("error")
        if message:
            return f"HTTP {exc.code}: {str(message)[:160]}"
    except ValueError:
        pass
    return f"HTTP {exc.code}: {body[:160]}"


def parse_verdict(content: str) -> tuple[str, int]:
    """Parse ``verdict confidence`` from the VLM final answer; fallback uncertain/-1."""
    text = (content or "").lower()
    match = _VERDICT_RE.search(text)
    if not match:
        return "uncertain", -1
    verdict = match.group(1)
    confidence = int(match.group(2)) if match.group(2) else -1
    if confidence > 100:
        confidence = -1
    return verdict, confidence


def decide_action(
    verdict: str,
    confidence: int,
    threshold: int,
    auto_confirm: bool,
    auto_reject: bool,
) -> Optional[str]:
    """Map a VLM verdict to an automatic status, or None to keep it pending."""
    if int(confidence) < int(threshold):
        return None
    if verdict == "lantern" and auto_confirm:
        return "confirmed"
    if verdict == "not_lantern" and auto_reject:
        return "rejected"
    return None


def crop_box_data_url(
    image_path: str,
    bbox: list[float],
    pad_factor: float = 1.0,
    min_side: int = 384,
    max_side: int = 896,
) -> str:
    """Crop bbox with context padding, upscale small crops, outline the box, return a JPEG data URL."""
    from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QRect, QRectF, Qt
    from PySide6.QtGui import QColor, QImage, QPainter, QPen

    image = QImage(str(image_path))
    if image.isNull():
        raise ValueError(f"无法读取图像: {image_path}")
    width, height = image.width(), image.height()
    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    bx1, bx2 = sorted((x1, x2))
    by1, by2 = sorted((y1, y2))
    bw = max(1.0, bx2 - bx1)
    bh = max(1.0, by2 - by1)
    cx1 = int(max(0, bx1 - pad_factor * bw))
    cy1 = int(max(0, by1 - pad_factor * bh))
    cx2 = int(min(width, bx2 + pad_factor * bw))
    cy2 = int(min(height, by2 + pad_factor * bh))
    cx2 = max(cx2, min(width, cx1 + 2))
    cy2 = max(cy2, min(height, cy1 + 2))
    cw = max(1, cx2 - cx1)
    ch = max(1, cy2 - cy1)
    crop = image.copy(QRect(cx1, cy1, cw, ch))
    cw, ch = crop.width(), crop.height()
    scale = max(1.0, float(min_side) / max(1, min(cw, ch)))
    if max(cw, ch) * scale > max_side:
        scale = float(max_side) / max(cw, ch)
    if abs(scale - 1.0) > 0.01:
        crop = crop.scaled(
            max(1, int(cw * scale)),
            max(1, int(ch * scale)),
            Qt.IgnoreAspectRatio,
            Qt.SmoothTransformation,
        )
    sx = crop.width() / float(cw)
    sy = crop.height() / float(ch)
    painter = QPainter(crop)
    try:
        painter.setPen(QPen(QColor(255, 0, 0), 3))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(QRectF((bx1 - cx1) * sx, (by1 - cy1) * sy, (bx2 - bx1) * sx, (by2 - by1) * sy))
    finally:
        painter.end()
    byte_array = QByteArray()
    buffer = QBuffer(byte_array)
    buffer.open(QIODevice.WriteOnly)
    crop.save(buffer, "JPEG", 92)
    buffer.close()
    encoded = base64.b64encode(bytes(byte_array)).decode("ascii")
    return "data:image/jpeg;base64," + encoded


def resolve_max_tokens(base_url: str, model: str, api_key: str, timeout: float = 8.0) -> int:
    """Read the model's context length from GET /models; fallback to MAX_TOKENS_FALLBACK."""
    try:
        body = _request_json("GET", api_url(base_url, "models"), None, api_key, timeout)
    except Exception:  # noqa: BLE001 - metadata is optional; fall back to the default budget
        return MAX_TOKENS_FALLBACK
    items = body.get("data") if isinstance(body, dict) else None
    for entry in items or []:
        if not isinstance(entry, dict) or str(entry.get("id") or "") != str(model):
            continue
        meta = entry.get("meta") if isinstance(entry.get("meta"), dict) else {}
        for value in (entry.get("context_length"), entry.get("max_model_len"), meta.get("n_ctx")):
            try:
                number = int(value)
            except (TypeError, ValueError):
                continue
            if number > 0:
                return number
    return MAX_TOKENS_FALLBACK


def classify_box(
    base_url: str,
    model: str,
    api_key: str,
    image_path: str,
    bbox: list[float],
    timeout: float = 60.0,
    max_tokens: int = MAX_TOKENS_FALLBACK,
) -> dict:
    """Ask the VLM whether the boxed object is a lantern; returns verdict/confidence/content."""
    data_url = crop_box_data_url(image_path, bbox)
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": VLM_PROMPT},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
        "max_tokens": int(max_tokens),
        "temperature": 0,
    }
    url = api_url(base_url, "chat/completions")
    try:
        body = _request_json("POST", url, payload, api_key, timeout)
    except urllib.error.HTTPError as exc:
        if exc.code in (502, 503, 504):
            # Transient server busy/unavailable (single-GPU server): one short retry.
            time.sleep(1.5)
            body = _request_json("POST", url, payload, api_key, timeout)
        # Some servers reject max_tokens larger than the remaining context; retry with a modest cap.
        elif exc.code in (400, 413, 422) and int(max_tokens) > _MAX_TOKENS_RETRY:
            payload["max_tokens"] = _MAX_TOKENS_RETRY
            body = _request_json("POST", url, payload, api_key, timeout)
        else:
            raise
    try:
        message = body["choices"][0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("VLM 响应格式异常") from exc
    content = str(message.get("content") or "")
    verdict, confidence = parse_verdict(content)
    return {"verdict": verdict, "confidence": confidence, "content": content.strip()[:200]}


def test_connection(base_url: str, model: str, api_key: str, timeout: float = 12.0) -> tuple[bool, str]:
    """Check GET {base}/models and whether the configured model is served."""
    base = (base_url or "").strip().rstrip("/")
    model_name = (model or "").strip()
    if not base:
        return False, "请先填写服务地址"
    if not model_name:
        return False, "请先填写模型名"
    try:
        body = _request_json("GET", base + "/models", None, api_key, timeout)
    except urllib.error.HTTPError as exc:
        hint = "（API Key 可能无效）" if exc.code in (401, 403) else ""
        return False, f"连接失败：{_http_error_detail(exc)}{hint}"
    except ValueError as exc:
        return False, f"连接失败：{exc}"
    except Exception as exc:  # noqa: BLE001 - network errors/timeouts for the status label
        return False, f"连接失败：{exc}"
    items = body.get("data") if isinstance(body, dict) else None
    ids = [str(item.get("id")) for item in (items or []) if isinstance(item, dict) and item.get("id")]
    if not ids:
        return False, "已连接服务，但当前没有已加载的模型（请先在服务端加载模型）"
    if model_name not in ids:
        sample = ", ".join(ids[:4])
        return False, f"已连接服务，但模型列表中没有 {model_name}（可用：{sample}）"
    return True, f"连接成功：模型 {model_name} 已就绪" + (f"（服务端 {len(ids)} 个模型）" if len(ids) > 1 else "")
