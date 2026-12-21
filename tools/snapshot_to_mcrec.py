# -*- coding: utf-8 -*-
"""Convert on-site snapshot captures into MCRec session directories.

Snapshot layout (one directory per day, produced by the on-site recorder):

    <snapshots>/<YYYYMMDD>/cam_<i>/HHMMSS_NNN.png   six synchronized cameras
    <snapshots>/<YYYYMMDD>/meta/HHMMSS_NNN.json     per-capture metadata
    <snapshots>/<YYYYMMDD>/config/*.bin             camera/recorder config

Output session (the MCRec format MCRecReviewWindow opens):

    <out-root>/SNAP_<YYYYMMDD>/recording_meta.json
    <out-root>/SNAP_<YYYYMMDD>/cam_<i>/000000.png ...   chronological order
    <out-root>/SNAP_<YYYYMMDD>/object/frame_000000.json ...
    (no skeleton/: snapshots carry person counts only, no keypoints)

Images are MOVED by default (2026-12-21 decision: snapshots are disposable
after verification); --copy / --link are available instead. Every image sha256
is recorded in ``_manifest.json`` before moving and re-verified afterwards, so
an interrupted run can be resumed and "no image lost" can be audited.

Usage:
    python tools/snapshot_to_mcrec.py <snapshots_root> --dates 20261106 \
        [--out-root D:\\data\\snapshots_mcrec] [--mode move|copy|link] \
        [--label-name lantern] [--class-index 0] [--dry-run]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import sys
from datetime import datetime

DAY_RE = re.compile(r"^\d{8}$")
CAM_RE = re.compile(r"^cam_(\d+)$")
IMG_RE = re.compile(r"^(\d{6}_\d{3})\.png$", re.IGNORECASE)

RECORDER_TAG = "snapshots-convert-v1"


def _png_ihdr(path: str) -> tuple[int, int]:
    with open(path, "rb") as f:
        head = f.read(33)
    if len(head) < 24 or head[:8] != b"\x89PNG\r\n\x1a\n" or head[12:16] != b"IHDR":
        raise ValueError(f"not a PNG file: {path}")
    w, h = struct.unpack(">II", head[16:24])
    return int(w), int(h)


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_day(day_dir: str) -> dict:
    cams: dict[int, list[str]] = {}
    for name in sorted(os.listdir(day_dir)):
        match = CAM_RE.match(name)
        if match and os.path.isdir(os.path.join(day_dir, name)):
            cams[int(match.group(1))] = sorted(
                IMG_RE.match(fn).group(1)
                for fn in os.listdir(os.path.join(day_dir, name))
                if IMG_RE.match(fn)
            )
    if not cams:
        raise ValueError(f"no cam_* directories with HHMMSS_NNN.png images: {day_dir}")
    cam_ids = sorted(cams)
    ref = cams[cam_ids[0]]
    for cam_id in cam_ids[1:]:
        if cams[cam_id] != ref:
            raise ValueError(f"cam_{cam_id} image names differ from cam_{cam_ids[0]}: {day_dir}")
    meta_dir = os.path.join(day_dir, "meta")
    metas: dict[str, dict] = {}
    if os.path.isdir(meta_dir):
        for fn in sorted(os.listdir(meta_dir)):
            if fn.endswith(".json"):
                stem = fn[:-5]
                with open(os.path.join(meta_dir, fn), "r", encoding="utf-8") as f:
                    metas[stem] = json.load(f)
    missing_meta = [stem for stem in ref if stem not in metas]
    extra_meta = [stem for stem in metas if stem not in ref]
    if missing_meta or extra_meta:
        raise ValueError(f"image/meta mismatch in {day_dir}: missing_meta={missing_meta[:5]} extra_meta={extra_meta[:5]}")
    dims: set[tuple[int, int]] = set()
    for meta in metas.values():
        cam0 = (meta.get("cameras") or [{}])[0]
        dims.add((int(cam0.get("width") or 0), int(cam0.get("height") or 0)))
    if len(dims) != 1:
        raise ValueError(f"inconsistent image dimensions in metas: {sorted(dims)}")
    return {"cams": cams, "cam_ids": cam_ids, "stems": ref, "metas": metas, "dims": dims.pop()}


def _build_object_json(frame_index: int, meta: dict, stem: str, cam_ids: list[int], label_index: int, label_name: str | None) -> dict:
    detections_by_cam = meta.get("detections") or {}
    groups = detections_by_cam.get("cameras") or []
    objects_2d = []
    total = 0
    detected_cams = 0
    for cam_id in cam_ids:
        raw_list = groups[cam_id] if cam_id < len(groups) else []
        converted = []
        for det in raw_list:
            if not isinstance(det, dict):
                continue
            entry = dict(det)
            entry["label"] = label_index
            if label_name:
                entry["label_name"] = label_name
            converted.append(entry)
        total += len(converted)
        detected_cams += 1 if converted else 0
        objects_2d.append({"cam_id": cam_id, "detections": converted})
    return {
        "camera_count": len(cam_ids),
        "detected_camera_count": detected_cams,
        "detected_object_count": total,
        "frame_id": frame_index,
        "object_status": "detected" if total else "no_object",
        "objects_2d": objects_2d,
        "objects_3d": [],
        "recorder": RECORDER_TAG,
        "source_name": stem,
        "timestamp": meta.get("timestamp"),
        "trigger": meta.get("trigger"),
        "roi": meta.get("roi"),
        "pose_persons": meta.get("pose_persons"),
        "lantern_boxes_raw": meta.get("lantern_boxes_raw"),
        "lantern_boxes_in_roi": meta.get("lantern_boxes_in_roi"),
    }


def _place_image(src: str, dst: str, mode: str) -> None:
    if os.path.exists(dst):
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if mode == "link":
        try:
            os.link(src, dst)
            return
        except OSError:
            mode = "copy"
    if mode == "copy":
        shutil.copy2(src, dst)
        return
    try:
        os.replace(src, dst)
    except OSError:
        shutil.move(src, dst)


def convert_day(day_dir: str, out_root: str, mode: str, label_index: int, label_name: str | None, dry_run: bool) -> dict:
    day = os.path.basename(day_dir.rstrip("\\/"))
    if not DAY_RE.match(day):
        raise ValueError(f"day directory name must be YYYYMMDD: {day_dir}")
    plan = _load_day(day_dir)
    width, height = plan["dims"]
    stems = plan["stems"]
    session_dir = os.path.join(out_root, f"SNAP_{day}")
    manifest_path = os.path.join(session_dir, "_manifest.json")

    if dry_run:
        detections = sum(
            sum(len(g) for g in (plan["metas"][stem].get("detections") or {}).get("cameras") or [])
            for stem in stems
        )
        print(f"[dry-run] {day}: frames={len(stems)} cams={plan['cam_ids']} "
              f"detections={detections} image={width}x{height} out={session_dir}")
        return {"day": day, "frames": len(stems), "dry_run": True}

    os.makedirs(session_dir, exist_ok=True)
    manifest: dict = {}
    if os.path.isfile(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    else:
        existing = [fn for fn in os.listdir(session_dir) if fn.startswith("cam_")]
        if existing:
            raise ValueError(f"{session_dir} already has cam_* content but no _manifest.json; refusing to overwrite")
        entries = {}
        for cam_id in plan["cam_ids"]:
            for stem in stems:
                src = os.path.join(day_dir, f"cam_{cam_id}", f"{stem}.png")
                w, h = _png_ihdr(src)
                if (w, h) != (width, height):
                    raise ValueError(f"image size {w}x{h} != meta {width}x{height}: {src}")
                entries[f"{cam_id}/{stem}"] = {"src": src, "sha256": _sha256(src)}
        # frame index follows chronological (filename) order
        for idx, stem in enumerate(stems):
            for cam_id in plan["cam_ids"]:
                entries[f"{cam_id}/{stem}"]["dst"] = os.path.join(session_dir, f"cam_{cam_id}", f"{idx:06d}.png")
        manifest = {"day": day, "source_root": day_dir, "mode": mode, "frames": len(stems),
                    "image": [width, height], "entries": entries}
        tmp = manifest_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False)
        os.replace(tmp, manifest_path)

    verified = 0
    mismatches: list[str] = []
    for key, entry in manifest["entries"].items():
        src, dst = entry["src"], entry["dst"]
        if not os.path.exists(dst):
            if not os.path.exists(src) and mode != "copy":
                raise ValueError(f"source image missing and target absent: {src}")
            _place_image(src, dst, mode)
        if _sha256(dst) != entry["sha256"]:
            mismatches.append(key)
        else:
            verified += 1
    if mismatches:
        raise ValueError(f"sha256 mismatch after placing images: {mismatches[:5]}")

    os.makedirs(os.path.join(session_dir, "object"), exist_ok=True)
    for idx, stem in enumerate(stems):
        obj = _build_object_json(idx, plan["metas"][stem], stem, plan["cam_ids"], label_index, label_name)
        path = os.path.join(session_dir, "object", f"frame_{idx:06d}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)

    first_ts = plan["metas"][stems[0]].get("timestamp") or f"{day[:4]}-{day[4:6]}-{day[6:]}"
    meta_out = {
        "camera_count": len(plan["cam_ids"]),
        "image_channels": 1,
        "image_format": "png",
        "image_height": height,
        "image_width": width,
        "record_images": True,
        "record_object": True,
        "record_skeleton": False,
        "recording_date": first_ts,
        "software_version": RECORDER_TAG,
        "total_frames": len(stems),
        "source": {
            "kind": "snapshots",
            "root": os.path.abspath(day_dir),
            "date": day,
            "image_mode": mode,
            "frame_names": stems,
            "converted_at": datetime.now().isoformat(timespec="seconds"),
        },
    }
    with open(os.path.join(session_dir, "recording_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta_out, f, ensure_ascii=False, indent=2)

    config_src = os.path.join(day_dir, "config")
    config_copied = []
    if os.path.isdir(config_src):
        for fn in sorted(os.listdir(config_src)):
            dst = os.path.join(session_dir, fn)
            if not os.path.exists(dst):
                shutil.copy2(os.path.join(config_src, fn), dst)
            config_copied.append(fn)

    detections = sum(
        sum(len(g) for g in (plan["metas"][stem].get("detections") or {}).get("cameras") or [])
        for stem in stems
    )
    report = {
        "day": day,
        "source_root": os.path.abspath(day_dir),
        "session_dir": session_dir,
        "mode": mode,
        "frames": len(stems),
        "cameras": plan["cam_ids"],
        "image": [width, height],
        "images_placed_and_verified": verified,
        "image_mismatches": mismatches,
        "detections": detections,
        "label_index": label_index,
        "label_name": label_name,
        "config_copied": config_copied,
        "converted_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(os.path.join(session_dir, "_conversion_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[done] {day}: frames={len(stems)} cams={len(plan['cam_ids'])} "
          f"images_verified={verified} detections={detections} -> {session_dir}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("snapshots_root", help="directory containing YYYYMMDD snapshot days")
    parser.add_argument("--dates", required=True, help="comma separated YYYYMMDD day directories")
    parser.add_argument("--out-root", default=r"D:\data\snapshots_mcrec", help="where SNAP_<date> sessions are written")
    parser.add_argument("--mode", choices=("move", "copy", "link"), default="move")
    parser.add_argument("--label-name", default="lantern", help="label_name written into converted object detections")
    parser.add_argument("--class-index", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    for day in [d.strip() for d in args.dates.split(",") if d.strip()]:
        day_dir = os.path.join(args.snapshots_root, day)
        if not os.path.isdir(day_dir):
            print(f"[skip] not a directory: {day_dir}", file=sys.stderr)
            return 2
        convert_day(day_dir, args.out_root, args.mode, args.class_index, args.label_name or None, args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
