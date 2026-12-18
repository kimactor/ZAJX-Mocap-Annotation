# -*- coding: utf-8 -*-
"""Shared JSON-lines protocol for external model worker processes.

External Python environments may not have ZAJX Mocap Annotation on sys.path, so this file
uses only the standard library. stdout is reserved for protocol messages;
anything printed by model code goes to stderr.
"""
from __future__ import annotations

import json
import sys
import traceback


def run_jsonl_worker(provider: str, load_fn, predict_fn) -> int:
    proto_out = sys.stdout
    try:
        proto_out.reconfigure(encoding="utf-8", newline="\n")
        sys.stdin.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    sys.stdout = sys.stderr

    def emit(event: dict) -> None:
        proto_out.write(json.dumps(event, ensure_ascii=False) + "\n")
        proto_out.flush()

    try:
        runtime = load_fn()
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        emit({"event": "fatal", "provider": provider, "error": f"{type(exc).__name__}: {exc}"})
        return 1

    emit({"event": "ready", "provider": provider, "info": runtime.get("info", {})})

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise ValueError("request must be a JSON object")
        except Exception as exc:
            emit({"id": None, "ok": False, "error": f"invalid request: {exc}"})
            continue
        if request.get("cmd") == "shutdown":
            break
        request_id = request.get("id")
        try:
            result = predict_fn(runtime, request)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            emit({"id": request_id, "ok": False, "error": f"{type(exc).__name__}: {exc}"})
        else:
            emit({"id": request_id, "ok": True, "result": result})
    return 0
