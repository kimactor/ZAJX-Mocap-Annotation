# -*- coding: utf-8 -*-
"""External YOLO training worker for the ZAJX Mocap Annotation train dialog.

Run with an external Python that has torch + ultralytics (for example the
LocalTrainServer ``env/pp`` environment). Mirrors the detect_v3_field lantern
fine-tune hyperparameters and prints machine-readable markers the dialog parses:

    __TRAIN_EPOCH__ {json}    after each validation epoch
    __TRAIN_DONE__ {json}     success (save_dir / best / last)
    __TRAIN_FAILED__ message  failure
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from datetime import datetime


def _parse_args(argv=None):
    ap = argparse.ArgumentParser(description="ZAJX Mocap Annotation YOLO fine-tune worker")
    ap.add_argument("--data", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr0", type=float, default=0.001)
    ap.add_argument("--lrf", type=float, default=0.001)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--project", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--result-file", default="")
    return ap.parse_args(argv)


def _write_result(path: str, payload: dict) -> None:
    if not path:
        return
    try:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    except OSError:
        pass


def _fail(args, message: str, code: int) -> int:
    print("__TRAIN_FAILED__ " + message, flush=True)
    _write_result(
        args.result_file,
        {"ok": False, "error": message, "finished_at": datetime.now().isoformat(timespec="seconds")},
    )
    return code


def main(argv=None) -> int:
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    args = _parse_args(argv)
    for label, path in (("数据集 YAML", args.data), ("初始权重", args.base)):
        if not path or not os.path.isfile(path):
            return _fail(args, f"{label}不存在: {path}", 2)
    try:
        import ultralytics
        from ultralytics import YOLO
    except Exception as exc:  # noqa: BLE001 - explain the environment problem to the dialog
        return _fail(args, f"无法导入 ultralytics（请选择含 torch + ultralytics 的训练环境）: {exc}", 2)
    print(
        f"[train] ultralytics {getattr(ultralytics, '__version__', '?')} | python {sys.executable}",
        flush=True,
    )
    try:
        model = YOLO(args.base)
        total = int(args.epochs)

        def on_fit_epoch_end(trainer):
            try:
                epoch = int(trainer.epoch) + 1
                metrics = getattr(trainer, "metrics", None) or {}
                results = getattr(metrics, "results_dict", {}) or {}

                def _pick(*keys):
                    for key in keys:
                        value = results.get(key)
                        if value is not None:
                            try:
                                return float(value)
                            except (TypeError, ValueError):
                                pass
                    return None

                payload = {
                    "epoch": epoch,
                    "total": total,
                    "map50": _pick("metrics/mAP50(B)", "metrics/mAP50(M)", "metrics/mAP50(P)", "metrics/mAP50"),
                    "map50_95": _pick(
                        "metrics/mAP50-95(B)", "metrics/mAP50-95(M)", "metrics/mAP50-95(P)", "metrics/mAP50-95"
                    ),
                    "precision": _pick("metrics/precision(B)", "metrics/precision(M)", "metrics/precision(P)"),
                    "recall": _pick("metrics/recall(B)", "metrics/recall(M)", "metrics/recall(P)"),
                }
                print("__TRAIN_EPOCH__ " + json.dumps(payload), flush=True)
            except Exception:
                pass

        model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
        model.train(
            data=os.path.abspath(args.data),
            epochs=total,
            imgsz=args.imgsz,
            batch=args.batch,
            patience=args.patience,
            device=args.device,
            project=os.path.abspath(args.project),
            name=args.name,
            exist_ok=False,
            seed=args.seed,
            deterministic=True,
            optimizer="auto",
            lr0=args.lr0,
            lrf=args.lrf,
            momentum=0.937,
            weight_decay=0.0005,
            warmup_epochs=3.0,
            warmup_momentum=0.8,
            warmup_bias_lr=0.1,
            nbs=64,
            hsv_h=0.0,
            hsv_s=0.2,
            hsv_v=0.4,
            degrees=5.0,
            translate=0.1,
            scale=0.4,
            shear=0.0,
            perspective=0.0,
            flipud=0.3,
            fliplr=0.5,
            bgr=0.0,
            mosaic=1.0,
            mixup=0.0,
            cutmix=0.0,
            copy_paste=0.0,
            close_mosaic=10,
            amp=True,
            plots=True,
            workers=args.workers,
            verbose=True,
        )
        trainer = getattr(model, "trainer", None)
        save_dir = str(getattr(trainer, "save_dir", "") or os.path.join(args.project, args.name))
        best = os.path.join(save_dir, "weights", "best.pt")
        last = os.path.join(save_dir, "weights", "last.pt")
        payload = {
            "ok": True,
            "save_dir": save_dir,
            "best": best if os.path.isfile(best) else "",
            "last": last if os.path.isfile(last) else "",
            "finished_at": datetime.now().isoformat(timespec="seconds"),
        }
        _write_result(args.result_file, payload)
        print("__TRAIN_DONE__ " + json.dumps(payload), flush=True)
        return 0
    except Exception as exc:  # noqa: BLE001 - report traceback to the dialog log
        print(traceback.format_exc(), file=sys.stderr, flush=True)
        return _fail(args, f"{type(exc).__name__}: {exc}", 1)


if __name__ == "__main__":
    raise SystemExit(main())
