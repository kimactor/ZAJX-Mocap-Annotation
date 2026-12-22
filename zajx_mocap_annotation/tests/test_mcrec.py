# -*- coding: utf-8 -*-
"""Tests for the MCRec session reader, skeleton schemas and overlay project."""
from __future__ import annotations

import copy
import json
import os
import struct
import sys
import tempfile
import time
import unittest
import zlib

import numpy as np

from zajx_mocap_annotation.mcrec.project import (
    KIND_OBJECT,
    KIND_SKELETON,
    STATUS_CONFIRMED,
    STATUS_PENDING,
    STATUS_REJECTED,
    OverlayProject,
    ProjectFormatError,
    frame_status_counts,
    items_for_camera,
    pad_keypoints,
)
from zajx_mocap_annotation.mcrec.dtw import DtwClassifier, dtw_distance, prepare_sequence
from zajx_mocap_annotation.mcrec.dtw_dataset import build_dtw_bundle, extract_clip_sequence, save_dtw_bundle
from zajx_mocap_annotation.mcrec.export_yolo import ExportError, export_yolo_dataset
from zajx_mocap_annotation.mcrec.sequence_export import export_skeleton_sequences
from zajx_mocap_annotation.mcrec.prelabel import (
    apply_locateanything_result,
    apply_sapiens2_result,
    apply_yolo_detect_result,
    apply_yolo_pose_result,
    categories_from_text,
    default_batch_frame_range,
    prepare_sapiens2_request,
)
from zajx_mocap_annotation.mcrec.providers.locate_parsing import normalize_categories, parse_answer
from zajx_mocap_annotation.mcrec.providers.model_config import (
    ModelSettings,
    load_model_settings,
    save_model_settings,
)
from zajx_mocap_annotation.mcrec.session import MCRecFormatError, MCRecSession, default_project_path
from zajx_mocap_annotation.mcrec.skeletons import load_schemas, parse_schema

def _dump(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _write_blank_png(path: str, width: int = 64, height: int = 48) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + bytes([51, 65, 85]) * width for _ in range(height))
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    with open(path, "wb") as f:
        f.write(png)


def _coco_keypoints(count: int = 17, confidence: float = 0.8) -> list[dict]:
    return [{"x": 15.0 + i, "y": 12.0 + i * 0.5, "c": confidence} for i in range(count)]


def _pose_entry(cam_id: int, detections: list[dict]) -> dict:
    return {"cam_id": cam_id, "detections": detections}


def _object_detection(track_id: int = 3, label: int = 0, confidence: float = 0.88) -> dict:
    return {
        "aabb": [6.0, 8.0, 22.0, 26.0],
        "angle_rad": 0.0,
        "confidence": confidence,
        "corners": [[6.0, 8.0], [22.0, 8.0], [22.0, 26.0], [6.0, 26.0]],
        "height": 18.0,
        "label": label,
        "track_id": track_id,
        "width": 16.0,
    }


def make_recording(root: str, write_images: bool = False, custom_kpt_count: int | None = None) -> str:
    session_dir = os.path.join(root, "MCRec_test")
    meta = {
        "camera_count": 2,
        "camera_serials": ["A", "B"],
        "image_channels": 1,
        "image_format": "png",
        "image_height": 48,
        "image_width": 64,
        "record_images": True,
        "record_object": True,
        "record_skeleton": True,
        "recording_date": "2026-12-16T12:00:00",
        "software_version": "MCIS@ZAJX test",
        "topology": 22,
        "total_frames": 3,
    }
    _dump(os.path.join(session_dir, "recording_meta.json"), meta)
    for cam in (0, 1):
        os.makedirs(os.path.join(session_dir, f"cam_{cam}"), exist_ok=True)
        if write_images:
            for frame in range(3):
                _write_blank_png(os.path.join(session_dir, f"cam_{cam}", f"{frame:06d}.png"))

    # frame 0: one skeleton detection in cam 0, one object detection in cam 0.
    sk0 = {
        "camera_count": 2,
        "detected_camera_count": 1,
        "detected_person_count": 1,
        "frame_id": 0,
        "has_frame_batch": True,
        "minimum_camera_count": 3,
        "poses_2d": [
            _pose_entry(0, [{"person_id": 7, "bbox": [10.0, 8.0, 40.0, 40.0], "keypoints": _coco_keypoints(17, 0.8)}]),
            _pose_entry(1, []),
        ],
        "reconstruction_status": "insufficient_views",
        "skeletons_3d": [],
        "source_frames": [{"cam_id": 0, "frame_id": 100, "timestamp": 1000}, {"cam_id": 1, "frame_id": 100, "timestamp": 1001}],
        "topology": 22,
    }
    _dump(os.path.join(session_dir, "skeleton", "frame_000000.json"), sk0)

    obj0 = {
        "camera_count": 2,
        "detected_camera_count": 1,
        "detected_object_count": 1,
        "frame_id": 0,
        "object_status": "detected",
        "objects_2d": [
            {"cam_id": 0, "detections": [_object_detection()]},
            {"cam_id": 1, "detections": []},
        ],
        "objects_3d": [{"track_id": 2, "center": [1.0, 2.0, 3.0], "valid": True}],
        "recorder": "obj3d-v2",
    }
    _dump(os.path.join(session_dir, "object", "frame_000000.json"), obj0)

    # frame 1: skeleton with optional custom keypoint count, no object file at all.
    kpt_count = custom_kpt_count or 17
    sk1 = {
        "camera_count": 2,
        "detected_camera_count": 2,
        "detected_person_count": 2,
        "frame_id": 1,
        "poses_2d": [
            _pose_entry(0, [{"person_id": 15, "bbox": [12.0, 6.0, 44.0, 42.0], "keypoints": _coco_keypoints(kpt_count, 0.5)}]),
            _pose_entry(1, [{"person_id": 3, "bbox": [8.0, 5.0, 30.0, 36.0], "keypoints": _coco_keypoints(kpt_count, 0.6)}]),
        ],
        "reconstruction_status": "reconstructed",
        "skeletons_3d": [
            {"person_id": 17, "camera_links": [15, 3], "joints": [{"x": 0.0, "y": 1.0, "z": 2.0}] * 22}
        ],
        "topology": 22,
    }
    _dump(os.path.join(session_dir, "skeleton", "frame_000001.json"), sk1)

    # frame 2: empty detections with an object file present.
    sk2 = {
        "camera_count": 2,
        "frame_id": 2,
        "poses_2d": [_pose_entry(0, []), _pose_entry(1, [])],
        "reconstruction_status": "no_2d_person",
        "skeletons_3d": [],
        "topology": 22,
    }
    _dump(os.path.join(session_dir, "skeleton", "frame_000002.json"), sk2)
    obj2 = {
        "camera_count": 2,
        "detected_object_count": 0,
        "frame_id": 2,
        "object_status": "no_object",
        "objects_2d": [{"cam_id": 0, "detections": []}, {"cam_id": 1, "detections": []}],
        "objects_3d": [],
    }
    _dump(os.path.join(session_dir, "object", "frame_000002.json"), obj2)
    return session_dir


class SessionTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name

    def tearDown(self):
        self._tmp.cleanup()

    def test_reads_meta_cameras_and_frames(self):
        session_dir = make_recording(self.root)
        session = MCRecSession(session_dir)
        self.assertEqual(session.cameras, [0, 1])
        self.assertEqual(session.total_frames, 3)
        self.assertEqual(session.topology, 22)
        self.assertEqual((session.image_width, session.image_height), (64, 48))
        self.assertEqual(session.name, "MCRec_test")

    def test_invalid_directory_raises(self):
        with self.assertRaises(MCRecFormatError):
            MCRecSession(self.root)

    def test_parses_skeleton_and_object_results(self):
        session = MCRecSession(make_recording(self.root))
        frame = session.load_frame(0)
        self.assertTrue(frame.has_skeleton_file)
        self.assertTrue(frame.has_object_file)
        poses = frame.poses_by_cam[0]
        self.assertEqual(len(poses), 1)
        self.assertEqual(poses[0].person_id, 7)
        self.assertEqual(poses[0].bbox, [10.0, 8.0, 40.0, 40.0])
        self.assertEqual(len(poses[0].keypoints), 17)
        self.assertEqual(poses[0].keypoints[0], [15.0, 12.0, 0.8])
        self.assertEqual(frame.poses_by_cam[1], [])
        self.assertEqual(frame.source_frames[1].frame_id, 100)
        self.assertEqual(frame.source_frames[1].timestamp, 1001)

        objects = frame.objects_by_cam[0]
        self.assertEqual(len(objects), 1)
        det = objects[0]
        self.assertEqual(det.track_id, 3)
        self.assertEqual(det.label, 0)
        self.assertAlmostEqual(det.confidence, 0.88)
        self.assertEqual(det.aabb, [6.0, 8.0, 22.0, 26.0])
        self.assertEqual(len(det.corners), 4)
        self.assertEqual(len(frame.objects_3d), 1)
        self.assertEqual(frame.objects_3d[0].track_id, 2)

    def test_missing_object_file_is_tolerated(self):
        session = MCRecSession(make_recording(self.root))
        frame = session.load_frame(1)
        self.assertTrue(frame.has_skeleton_file)
        self.assertFalse(frame.has_object_file)
        self.assertEqual(frame.objects_by_cam[0], [])
        self.assertEqual(frame.reconstruction_status, "reconstructed")
        self.assertEqual(frame.skeletons_3d[0].person_id, 17)
        self.assertEqual(len(frame.skeletons_3d[0].joints), 22)
        self.assertEqual(frame.skeletons_3d[0].camera_links, [15, 3])

    def test_custom_keypoint_count_is_preserved(self):
        session = MCRecSession(make_recording(self.root, custom_kpt_count=21))
        frame = session.load_frame(1)
        self.assertEqual(len(frame.poses_by_cam[0][0].keypoints), 21)
        self.assertEqual(len(frame.poses_by_cam[1][0].keypoints), 21)

    def test_empty_objects_and_no_detections(self):
        session = MCRecSession(make_recording(self.root))
        frame = session.load_frame(2)
        self.assertTrue(frame.has_object_file)
        self.assertEqual(frame.object_status, "no_object")
        self.assertEqual(frame.objects_by_cam[0], [])
        self.assertEqual(frame.poses_by_cam[0], [])

    def test_out_of_range_frame(self):
        session = MCRecSession(make_recording(self.root))
        with self.assertRaises(IndexError):
            session.load_frame(3)

    def test_default_project_path_is_outside_session(self):
        session_dir = make_recording(self.root)
        path = default_project_path(session_dir)
        self.assertTrue(path.endswith(".zajx_mocap_annotation.json"))
        self.assertIn("mcrec_projects", os.path.normpath(path).split(os.sep))
        self.assertTrue(os.path.basename(path).startswith("MCRec_test_"))


class SkeletonSchemaTests(unittest.TestCase):
    def test_builtin_coco17(self):
        schemas = load_schemas(user_dir="")
        self.assertIn("coco17", schemas)
        schema = schemas["coco17"]
        self.assertEqual(schema.kpt_count, 17)
        self.assertEqual(schema.keypoints[0].name, "nose")
        self.assertEqual(schema.keypoints[5].name, "left_shoulder")
        self.assertEqual(schema.keypoints[16].name, "right_ankle")
        for a, b in schema.edges:
            self.assertTrue(0 <= a < 17 and 0 <= b < 17)

    def test_user_schema_overrides_and_supports_extra_joints(self):
        with tempfile.TemporaryDirectory() as tmp:
            schema = {
                "schema_version": 1,
                "id": "coco17_plus",
                "name": "COCO-17 + hands",
                "keypoints": [{"name": f"j{i}"} for i in range(21)],
                "edges": [[0, 1], [19, 20], [0, 999]],
            }
            _dump(os.path.join(tmp, "custom.json"), schema)
            schemas = load_schemas(user_dir=tmp)
            self.assertIn("coco17_plus", schemas)
            custom = schemas["coco17_plus"]
            self.assertEqual(custom.kpt_count, 21)
            self.assertEqual(custom.edges, [(0, 1), (19, 20)])
            self.assertNotEqual(custom.keypoint_color(20), "")

    def test_invalid_schema_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            _dump(os.path.join(tmp, "bad.json"), {"id": "bad", "keypoints": []})
            schemas = load_schemas(user_dir=tmp)
            self.assertNotIn("bad", schemas)
            self.assertIn("coco17", schemas)


class OverlayProjectTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self.session_dir = make_recording(self.root)
        self.session = MCRecSession(self.session_dir)
        self.frame0 = self.session.load_frame(0)
        self.project_path = os.path.join(self.root, "project.zajx_mocap_annotation.json")

    def tearDown(self):
        self._tmp.cleanup()

    def test_observation_ids_and_missing_entries(self):
        project = OverlayProject(self.project_path)
        items = items_for_camera(self.frame0, 0, project)
        self.assertEqual([it.id for it in items], ["sk:0:0:7:0", "obj:0:0:3:0"])
        self.assertEqual([it.kind for it in items], [KIND_SKELETON, KIND_OBJECT])
        self.assertTrue(all(it.status == STATUS_PENDING for it in items))
        self.assertFalse(any(it.edited for it in items))
        self.assertEqual(items[0].raw_label, None)
        self.assertEqual(items[1].raw_label, 0)

    def test_status_lifecycle_and_pruning(self):
        project = OverlayProject(self.project_path)
        obs_id = "sk:0:0:7:0"
        project.apply_status(obs_id, STATUS_CONFIRMED)
        self.assertEqual(project.get_status(obs_id), STATUS_CONFIRMED)
        self.assertIn(obs_id, project.items)
        project.apply_status(obs_id, STATUS_REJECTED)
        self.assertEqual(project.get_status(obs_id), STATUS_REJECTED)
        project.apply_status(obs_id, STATUS_PENDING)
        self.assertNotIn(obs_id, project.items)

    def test_geometry_override_only_when_changed(self):
        project = OverlayProject(self.project_path)
        obs_id = "sk:0:0:7:0"
        raw_bbox = [10.0, 8.0, 40.0, 40.0]
        raw_kps = [[15.0 + i, 12.0 + i * 0.5, 0.8] for i in range(17)]

        project.apply_geometry(obs_id, raw_bbox, raw_kps, list(raw_bbox), [list(p) for p in raw_kps])
        self.assertNotIn(obs_id, project.items)

        edited_kps = [list(p) for p in raw_kps]
        edited_kps[2] = [30.0, 20.0, 0.8]
        project.apply_geometry(obs_id, raw_bbox, raw_kps, raw_bbox, edited_kps)
        entry = project.get_entry(obs_id)
        self.assertIsNone(entry.get("bbox"))
        self.assertEqual(entry["keypoints"][2], [30.0, 20.0, 0.8])
        self.assertTrue(entry["edited"])
        self.assertEqual(entry["status"], STATUS_PENDING)

        items = items_for_camera(self.frame0, 0, project)
        self.assertEqual(items[0].keypoints[2], [30.0, 20.0, 0.8])
        self.assertEqual(items[0].bbox, raw_bbox)
        self.assertEqual(items[0].status, STATUS_PENDING)
        self.assertTrue(items[0].edited)

        # Confirming preserves the geometry override.
        project.apply_status(obs_id, STATUS_CONFIRMED)
        self.assertEqual(project.get_status(obs_id), STATUS_CONFIRMED)
        self.assertEqual(project.get_entry(obs_id)["keypoints"][2], [30.0, 20.0, 0.8])

        # Reverting geometry back to raw removes the override but keeps status.
        project.apply_geometry(obs_id, raw_bbox, raw_kps, raw_bbox, raw_kps)
        self.assertEqual(project.get_status(obs_id), STATUS_CONFIRMED)
        self.assertNotIn("keypoints", project.get_entry(obs_id))
        self.assertFalse(project.get_entry(obs_id)["edited"])

    def test_padded_keypoints_and_custom_extra_joint(self):
        project = OverlayProject(self.project_path)
        obs_id = "sk:0:0:7:0"
        raw_bbox = [10.0, 8.0, 40.0, 40.0]
        raw_kps = [[15.0 + i, 12.0 + i * 0.5, 0.8] for i in range(17)]
        raw_padded = pad_keypoints(raw_kps, 19)
        edited = pad_keypoints(raw_kps, 19)
        edited[17] = [25.0, 30.0, 1.0]
        project.apply_geometry(obs_id, raw_bbox, raw_padded, raw_bbox, edited)
        entry = project.get_entry(obs_id)
        self.assertEqual(len(entry["keypoints"]), 19)
        self.assertEqual(entry["keypoints"][17], [25.0, 30.0, 1.0])
        self.assertIsNone(entry["keypoints"][18])

    def test_object_geometry_override(self):
        project = OverlayProject(self.project_path)
        obs_id = "obj:0:0:3:0"
        project.apply_geometry(obs_id, [6.0, 8.0, 22.0, 26.0], None, [7.0, 9.0, 24.0, 28.0], None, raw_has_keypoints=False)
        items = items_for_camera(self.frame0, 0, project)
        obj = next(it for it in items if it.kind == KIND_OBJECT)
        self.assertEqual(obj.bbox, [7.0, 9.0, 24.0, 28.0])
        self.assertTrue(obj.bbox_overridden)
        self.assertIsNone(obj.keypoints)
        self.assertEqual(obj.status, STATUS_PENDING)
        # A pending geometry-only entry survives pruning.
        self.assertIn(obs_id, project.items)

    def test_save_reload_roundtrip(self):
        project = OverlayProject(self.project_path, session_info={"name": "MCRec_test"})
        project.apply_status("sk:0:0:7:0", STATUS_CONFIRMED)
        project.apply_status("obj:0:0:3:0", STATUS_REJECTED)
        project.set_ui_state(frame_index=1, cam_id=1, schema_id="coco17")
        project.save()
        self.assertTrue(os.path.isfile(self.project_path))
        self.assertFalse(os.path.exists(self.project_path + ".tmp"))

        reloaded = OverlayProject(self.project_path)
        self.assertEqual(reloaded.get_status("sk:0:0:7:0"), STATUS_CONFIRMED)
        self.assertEqual(reloaded.get_status("obj:0:0:3:0"), STATUS_REJECTED)
        self.assertEqual(reloaded.ui_state["frame_index"], 1)
        self.assertEqual(reloaded.data["session"]["name"], "MCRec_test")

    def test_corrupt_project_raises(self):
        with open(self.project_path, "w", encoding="utf-8") as f:
            f.write("{not json")
        with self.assertRaises(ProjectFormatError):
            OverlayProject(self.project_path)

    def test_frame_status_counts(self):
        project = OverlayProject(self.project_path)
        project.apply_status("sk:0:0:7:0", STATUS_CONFIRMED)
        items = items_for_camera(self.frame0, 0, project)
        self.assertEqual(frame_status_counts(items), {STATUS_PENDING: 1, STATUS_CONFIRMED: 1, STATUS_REJECTED: 0})


class SkeletonSequenceAndDtwTests(unittest.TestCase):
    def test_export_confirmed_tracks_as_sequences(self):
        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            # Put the same raw person (cam 0, person 7) into frames 1 and 2.
            for frame_index in (1, 2):
                sk_path = os.path.join(session_dir, "skeleton", f"frame_{frame_index:06d}.json")
                with open(sk_path, encoding="utf-8") as f:
                    data = json.load(f)
                cam0 = next(g for g in data["poses_2d"] if g["cam_id"] == 0)
                if frame_index == 1:
                    cam0["detections"].append({"person_id": 7, "bbox": [10.0, 8.0, 40.0, 40.0], "keypoints": _coco_keypoints(17, 0.7)})
                else:
                    cam0["detections"] = [{"person_id": 7, "bbox": [10.0, 8.0, 40.0, 40.0], "keypoints": _coco_keypoints(17, 0.6)}]
                _dump(sk_path, data)
            session = MCRecSession(session_dir)
            project = OverlayProject(os.path.join(tmp, "overlay.zajx_mocap_annotation.json"))
            # Frame 1 already had person 15 at index 0, so appended person 7 has raw index 1.
            for obs_id in ("sk:0:0:7:0", "sk:1:0:7:1", "sk:2:0:7:0", "sk:1:0:15:0"):
                project.apply_status(obs_id, STATUS_CONFIRMED)

            out_path = os.path.join(tmp, "sequences.json")
            payload = export_skeleton_sequences(session, project, out_path=out_path, start_frame=0, end_frame=2, cameras=[0], kpt_count=17)
            self.assertEqual(payload["kpt_count"], 17)
            self.assertEqual(len(payload["sequences"]), 1)  # person 15 has only one confirmed frame
            sequence = payload["sequences"][0]
            self.assertEqual((sequence["camera_id"], sequence["person_id"]), (0, 7))
            self.assertEqual(sequence["frames"], [0, 1, 2])
            self.assertEqual(sequence["length"], 3)
            self.assertEqual(len(sequence["keypoints"]), 3)
            self.assertEqual(sequence["keypoints"][2][0], [15.0, 12.0, 0.6])
            self.assertTrue(os.path.isfile(out_path))
            with open(out_path, encoding="utf-8") as f:
                saved = json.load(f)
            self.assertEqual(saved["sequences"][0]["frames"], [0, 1, 2])

            partial = export_skeleton_sequences(session, project, start_frame=0, end_frame=1, cameras=[0], kpt_count=17)
            self.assertEqual(partial["sequences"][0]["frames"], [0, 1])
            with self.assertRaises(ValueError):
                export_skeleton_sequences(session, project, start_frame=2, end_frame=0, cameras=[0])
            with self.assertRaises(ValueError):
                export_skeleton_sequences(session, project, cameras=[9])

    def test_action_clips_build_dtw_bundle_and_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            for frame_index in (1, 2):
                sk_path = os.path.join(session_dir, "skeleton", f"frame_{frame_index:06d}.json")
                with open(sk_path, encoding="utf-8") as f:
                    data = json.load(f)
                cam0 = next(g for g in data["poses_2d"] if g["cam_id"] == 0)
                det = {"person_id": 7, "bbox": [10.0, 8.0, 40.0, 40.0], "keypoints": _coco_keypoints(17, 0.7)}
                if frame_index == 1:
                    cam0["detections"].append(det)
                else:
                    cam0["detections"] = [det]
                _dump(sk_path, data)
            session = MCRecSession(session_dir)
            project = OverlayProject(os.path.join(tmp, "overlay.zajx_mocap_annotation.json"))
            for obs_id in ("sk:0:0:7:0", "sk:1:0:7:1", "sk:2:0:7:0"):
                project.apply_status(obs_id, STATUS_CONFIRMED)

            with self.assertRaises(ValueError):
                project.add_action("", 0, 7, 0, 2)
            with self.assertRaises(ValueError):
                project.add_action("wave", 0, 7, 2, 1)
            clip = project.add_action("wave", 0, 7, 0, 2)
            short_clip = project.add_action("wave", 0, 7, 0, 0)
            self.assertEqual(len(project.actions), 2)
            self.assertEqual(project.actions[0]["class_name"], "wave")
            frames, kps, kpt_count = extract_clip_sequence(session, project, clip, 17)
            self.assertEqual(frames, [0, 1, 2])
            self.assertEqual(len(kps), 3)
            self.assertEqual(kpt_count, 17)
            self.assertEqual(kps[0][0], [15.0, 12.0, 0.8])

            bundle = build_dtw_bundle(session, project, project.actions, kpt_count=17, band_ratio=0.2)
            self.assertEqual(len(bundle["used"]), 1)
            self.assertEqual(len(bundle["skipped"]), 1)
            self.assertIn(short_clip["id"], bundle["skipped"][0]["clip_id"])
            self.assertIsNone(bundle["loo"])  # only one usable clip
            self.assertEqual(bundle["classifier"].classes, ["wave"])
            prediction = bundle["classifier"].predict(kps)
            self.assertEqual(prediction["label"], "wave")

            bundle_path = os.path.join(tmp, "bundle", "wave.dtwpack.json")
            save_dtw_bundle(bundle_path, bundle, meta={"session": session.name, "schema_id": "coco17"})
            with open(bundle_path, encoding="utf-8") as f:
                raw = json.load(f)
            self.assertEqual(raw["meta"]["kind"], "mcrec_dtw_bundle")
            self.assertEqual(raw["meta"]["schema_id"], "coco17")
            loaded = DtwClassifier.load(bundle_path)
            self.assertEqual(loaded.predict(kps)["label"], "wave")

            project.remove_action(short_clip["id"])
            self.assertEqual([a["id"] for a in project.actions], [clip["id"]])
            project.save()
            reloaded = OverlayProject(project.path)
            self.assertEqual(reloaded.actions[0]["class_name"], "wave")
            self.assertTrue(reloaded.remove_action(clip["id"]))
            self.assertEqual(reloaded.actions, [])

    def test_dtw_dialog_add_train_and_delete_clips(self):
        try:
            from PySide6.QtWidgets import QApplication
        except ImportError:
            self.skipTest("PySide6 not installed")
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        from zajx_mocap_annotation.mcrec.dtw_dialog import DtwDialog

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            for frame_index in (1, 2):
                sk_path = os.path.join(session_dir, "skeleton", f"frame_{frame_index:06d}.json")
                with open(sk_path, encoding="utf-8") as f:
                    data = json.load(f)
                cam0 = next(g for g in data["poses_2d"] if g["cam_id"] == 0)
                det = {"person_id": 7, "bbox": [10.0, 8.0, 40.0, 40.0], "keypoints": _coco_keypoints(17, 0.7)}
                if frame_index == 1:
                    cam0["detections"].append(det)
                else:
                    cam0["detections"] = [det]
                _dump(sk_path, data)
            session = MCRecSession(session_dir)
            project = OverlayProject(os.path.join(tmp, "overlay.zajx_mocap_annotation.json"))
            for obs_id in ("sk:0:0:7:0", "sk:1:0:7:1", "sk:2:0:7:0"):
                project.apply_status(obs_id, STATUS_CONFIRMED)
            schemas = load_schemas()
            selected = next(it for it in items_for_camera(session.load_frame(0), 0, project) if it.kind == KIND_SKELETON)
            dialog = DtwDialog(session, project, schemas["coco17"], current_frame=0, selected_item=selected)
            try:
                self.assertEqual(dialog.edit_action_person.text(), "7")
                self.assertEqual(dialog.combo_action_cam.currentData(), 0)
                dialog.edit_action_class.setText("wave")
                dialog.spin_action_start.setValue(0)
                dialog.spin_action_end.setValue(2)
                self.assertTrue(dialog._add_clip_from_fields())
                self.assertEqual(len(project.actions), 1)
                self.assertEqual(dialog.list_clips.count(), 1)
                bundle = dialog._train_and_evaluate()
                self.assertIsNotNone(bundle)
                self.assertTrue(dialog.btn_save_bundle.isEnabled())
                self.assertIn("使用片段: 1", dialog.txt_report.toPlainText())
                self.assertIn("wave", dialog.txt_report.toPlainText())
                bundle_file = os.path.join(tmp, "wave.dtwpack.json")
                save_dtw_bundle(bundle_file, bundle, meta={"session": session.name})
                prediction = dialog._predict_clip_with_bundle(bundle_file)
                self.assertIsNotNone(prediction)
                self.assertEqual(prediction["label"], "wave")
                self.assertEqual(prediction["best_class"], "wave")
                self.assertIn("模型包测试", dialog.txt_report.toPlainText())
                dialog.list_clips.setCurrentRow(0)
                dialog._delete_selected_clip()
                self.assertEqual(project.actions, [])
                self.assertEqual(dialog.list_clips.count(), 0)
            finally:
                dialog.deleteLater()
                app.processEvents()

    @staticmethod
    def _synthetic_sequence(kind: str, frames: int, phase: float = 0.0) -> list:
        sequence = []
        for index in range(frames):
            t = index / max(1, frames - 1) * 2.0 * np.pi + phase
            if kind == "wave":
                points = [
                    [np.cos(t), np.sin(t), 0.9],
                    [-np.cos(t), -np.sin(t), 0.9],
                    [0.5 * np.cos(t + 1.0), 0.5 * np.sin(t + 1.0), 0.9],
                    [-0.5 * np.cos(t + 1.0), -0.5 * np.sin(t + 1.0), 0.9],
                ]
            else:
                lift = 0.5 + 0.4 * np.sin(t)
                points = [
                    [-1.0, 0.0, 0.9],
                    [1.0, 0.0, 0.9],
                    [0.0, lift, 0.9],
                    [0.0, -lift, 0.9],
                ]
            sequence.append(points)
        return sequence

    def test_dtw_classification_missing_points_rejection_and_bundle(self):
        rng = np.random.default_rng(7)
        train_sequences, train_labels = [], []
        for frames, phase in ((18, 0.0), (22, 0.15), (26, -0.1)):
            train_sequences.append(self._synthetic_sequence("wave", frames, phase))
            train_labels.append("wave")
            train_sequences.append(self._synthetic_sequence("press", frames, phase))
            train_labels.append("press")

        # Missing points stay masked; distance remains finite.
        with_missing = copy.deepcopy(train_sequences[0])
        for frame_index in range(0, len(with_missing), 3):
            with_missing[frame_index][1] = None
            with_missing[frame_index][2][2] = 0.0
        prepared_missing = prepare_sequence(with_missing)
        self.assertFalse(prepared_missing.mask[0, 1])
        self.assertFalse(prepared_missing.mask[0, 2])
        distance_missing = dtw_distance(prepared_missing, prepare_sequence(train_sequences[0]))
        self.assertTrue(np.isfinite(distance_missing))

        classifier = DtwClassifier(band_ratio=0.25)
        classifier.fit(train_sequences, train_labels)
        self.assertEqual(classifier.classes, ["press", "wave"])

        test_sequences, test_labels = [], []
        for frames, phase in ((20, 0.05), (24, 0.1), (17, -0.05)):
            for kind in ("wave", "press"):
                seq = self._synthetic_sequence(kind, frames, phase)
                noisy = []
                for frame in seq:
                    noisy.append([[p[0] + float(rng.normal(0, 0.01)), p[1] + float(rng.normal(0, 0.01)), p[2]] for p in frame])
                test_sequences.append(noisy)
                test_labels.append(kind)
        evaluation = classifier.evaluate(test_sequences, test_labels)
        self.assertEqual(evaluation["accuracy"], 1.0)
        self.assertEqual(evaluation["correct"], 6)
        self.assertEqual(evaluation["rejected"], 0)
        self.assertIn("wave", evaluation["confusion"])

        threshold = classifier.calibrate_threshold()
        self.assertTrue(np.isfinite(threshold) and threshold > 0)
        self.assertFalse(classifier.predict(test_sequences[0])["rejected"])
        # A tiny threshold forces rejection and returns the unknown label.
        rejected = classifier.predict(test_sequences[0], reject_threshold=1e-9)
        self.assertTrue(rejected["rejected"])
        self.assertEqual(rejected["label"], "unknown")
        self.assertEqual(rejected["best_class"], "wave")
        self.assertEqual(len(rejected["top"]), 2)

        bundle_path = os.path.join(tempfile.mkdtemp(prefix="dtw_test_"), "action.dtwpack.json")
        classifier.save(bundle_path)
        reloaded = DtwClassifier.load(bundle_path)
        self.assertEqual(reloaded.classes, classifier.classes)
        original = classifier.predict(test_sequences[1], reject_threshold=threshold)
        restored = reloaded.predict(test_sequences[1], reject_threshold=threshold)
        self.assertEqual(original["label"], restored["label"])
        self.assertAlmostEqual(original["best_distance"], restored["best_distance"], places=5)
        with self.assertRaises(ValueError):
            DtwClassifier.from_dict({"version": 1})
        with self.assertRaises(ValueError):
            prepare_sequence([])


class RuntimeManagerTests(unittest.TestCase):
    def _start_server(self, root: str):
        import http.server
        import threading

        root_abs = os.path.abspath(root)

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                rel = self.path.split("?", 1)[0].lstrip("/")
                target = os.path.abspath(os.path.join(root_abs, rel.replace("/", os.sep)))
                if not target.startswith(root_abs + os.sep) or not os.path.isfile(target):
                    self.send_response(404)
                    self.end_headers()
                    return
                with open(target, "rb") as handle:
                    data = handle.read()
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    start = int(rng[6:].split("-", 1)[0])
                    part = data[start:]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
                    self.send_header("Content-Length", str(len(part)))
                    self.end_headers()
                    self.wfile.write(part)
                else:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        return server, server.server_address[1]

    def _build_fixture(self, root: str) -> tuple[str, dict]:
        import hashlib
        import zipfile

        # Base runtime archive (small fake python.exe + marker).
        rt_dir = os.path.join(root, "build_rt")
        os.makedirs(rt_dir, exist_ok=True)
        fake = "fake-python-exe"
        with open(os.path.join(rt_dir, "python.exe"), "w", encoding="utf-8") as f:
            f.write(fake)
        rt_zip = os.path.join(root, "serve", "Maxjin", "zajx_mocap_annotation-runtime-base", "master", "rt.zip")
        os.makedirs(os.path.dirname(rt_zip), exist_ok=True)
        with zipfile.ZipFile(rt_zip, "w") as zf:
            zf.write(os.path.join(rt_dir, "python.exe"), "python.exe")
            zf.writestr("marker.txt", "ok")
        with open(rt_zip, "rb") as handle:
            rt_bytes = handle.read()
        rt_sha = hashlib.sha256(rt_bytes).hexdigest()
        runtime_manifest = {
            "schema": 1,
            "runtime_id": "py312-torch271-cu128",
            "archive": "rt.zip",
            "archive_size": len(rt_bytes),
            "archive_sha256": rt_sha,
        }
        self._dump_text(
            os.path.join(root, "serve", "Maxjin", "zajx_mocap_annotation-runtime-base", "master", "runtime_manifest.json"),
            json.dumps(runtime_manifest),
        )
        # Bundle payload files on official-like repos.
        def put_file(repo: str, rev: str, remote: str, local: str, content: bytes) -> dict:
            exp = os.path.join(root, "serve", repo, rev, remote)
            os.makedirs(os.path.dirname(exp), exist_ok=True)
            with open(exp, "wb") as f:
                f.write(content)
            return {"remote": remote, "local": local, "size": len(content), "sha256": hashlib.sha256(content).hexdigest()}

        sap_file = put_file("facebook/sapiens2-pose-1b", "sapRev", "r/w.safetensors", "weights/sapiens2_1b_pose.safetensors", b"sapiens-weights")
        loc_files = [
            put_file("nv-community/LocateAnything-3B", "locRev", "r/config.json", "model/config.json", b"{}"),
            put_file("nv-community/LocateAnything-3B", "locRev", "r/weights.bin", "model/weights.bin", b"locate-weights-data"),
        ]
        yolo_det_file = put_file("Ultralytics/YOLO11", "yoloRev", "r/yolo11s.pt", "weights/yolo11s.pt", b"yolo-detect-weights")
        yolo_pose_file = put_file("Ultralytics/YOLO11", "yoloRev", "r/yolo11s-pose.pt", "weights/yolo11s-pose.pt", b"yolo-pose-weights")
        bundles_manifest = {
            "schema": 1,
            "bundles": {
                "sapiens2-pose-1b": {
                    "id": "sapiens2-pose-1b",
                    "provider": "sapiens2",
                    "title": "Sapiens2 Pose 1B",
                    "repo_id": "facebook/sapiens2-pose-1b",
                    "revision": "sapRev",
                    "license": "test-license",
                    "files": [sap_file],
                },
                "locateanything3b": {
                    "id": "locateanything3b",
                    "provider": "locateanything",
                    "title": "LocateAnything3B",
                    "repo_id": "nv-community/LocateAnything-3B",
                    "revision": "locRev",
                    "license": "test-license-locate",
                    "files": loc_files,
                },
                "yolo11s-detect": {
                    "id": "yolo11s-detect",
                    "provider": "yolo_detect",
                    "title": "YOLO11s 检测",
                    "repo_id": "Ultralytics/YOLO11",
                    "revision": "yoloRev",
                    "license": "test-license-yolo",
                    "files": [yolo_det_file],
                    "settings_mapping": {"yolo_detect_weights": "weights/yolo11s.pt", "yolo_python": "<venv>/Scripts/python.exe"},
                },
                "yolo11s-pose": {
                    "id": "yolo11s-pose",
                    "provider": "yolo_pose",
                    "title": "YOLO11s 姿态",
                    "repo_id": "Ultralytics/YOLO11",
                    "revision": "yoloRev",
                    "license": "test-license-yolo",
                    "files": [yolo_pose_file],
                    "settings_mapping": {"yolo_pose_weights": "weights/yolo11s-pose.pt", "yolo_python": "<venv>/Scripts/python.exe"},
                },
            },
        }
        self._dump_text(
            os.path.join(root, "serve", "Maxjin", "zajx_mocap_annotation-runtime-base", "master", "bundles_manifest.json"),
            json.dumps(bundles_manifest),
        )
        return os.path.join(root, "serve"), bundles_manifest

    @staticmethod
    def _dump_text(path: str, text: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)

    def test_runtime_install_bundles_rollback_and_clean_uninstall(self):
        from zajx_mocap_annotation.mcrec.providers.model_config import ModelSettings
        from zajx_mocap_annotation.mcrec.runtime_manager import RuntimeManager, RuntimeManagerError

        with tempfile.TemporaryDirectory() as tmp:
            serve_root, _ = self._build_fixture(tmp)
            server, port = self._start_server(serve_root)
            data_dir = os.path.join(tmp, "data")
            events = []
            fail_bundle = {"id": None}

            def venv_factory(base_python, bundle_root, bundle_id):
                assert os.path.isfile(base_python)
                vp = os.path.join(bundle_root, "venv", "Scripts", "python.exe")
                os.makedirs(os.path.dirname(vp), exist_ok=True)
                with open(vp, "w", encoding="utf-8") as f:
                    f.write("fake-venv-python")
                return vp

            def selftest(bundle_id, bundle_root, venv_python):
                events.append(("selftest", bundle_id))
                if fail_bundle["id"] == bundle_id:
                    raise RuntimeManagerError("simulated self-test failure")
                assert os.path.isfile(venv_python)

            manager = RuntimeManager(
                data_dir=data_dir,
                repo_id="Maxjin/zajx_mocap_annotation-runtime-base",
                revision="master",
                url_template=f"http://127.0.0.1:{port}/{{repo_id}}/{{revision}}/{{path}}",
                venv_factory=venv_factory,
                selftest_runner=selftest,
            )
            try:
                progress = []
                python_exe = manager.ensure_base_runtime(lambda d, t, m: progress.append((d, t, m)))
                self.assertTrue(manager.base_installed())
                self.assertTrue(os.path.isfile(python_exe))
                self.assertFalse(os.path.exists(os.path.join(data_dir, "cache", "downloads", "rt.zip")))
                self.assertTrue(progress)
                self.assertEqual(manager.ensure_base_runtime(), python_exe)  # idempotent

                info = manager.install_bundle("sapiens2-pose-1b", lambda d, t, m: None)
                self.assertTrue(manager.bundle_installed("sapiens2-pose-1b"))
                self.assertEqual(info["title"], "Sapiens2 Pose 1B")
                self.assertTrue(os.path.isfile(manager.bundle_file("sapiens2-pose-1b", "weights/sapiens2_1b_pose.safetensors")))
                self.assertIn(("selftest", "sapiens2-pose-1b"), events)

                settings = ModelSettings()
                self.assertTrue(manager.apply_installed_to_settings(settings))
                self.assertEqual(settings.sapiens2_checkpoint, manager.bundle_file("sapiens2-pose-1b", "weights/sapiens2_1b_pose.safetensors"))
                self.assertEqual(settings.sapiens2_python, manager.bundle_python("sapiens2-pose-1b"))
                self.assertEqual(settings.yolo_python, manager.base_python)

                # Failing install leaves no staging/bundle residue and does not affect sapiens.
                fail_bundle["id"] = "locateanything3b"
                with self.assertRaises(RuntimeManagerError):
                    manager.install_bundle("locateanything3b")
                self.assertFalse(manager.bundle_installed("locateanything3b"))
                self.assertFalse(os.path.isdir(manager.bundle_dir("locateanything3b")))
                self.assertTrue(manager.bundle_installed("sapiens2-pose-1b"))
                self.assertTrue(manager.base_installed())
                self.assertEqual([n for n in os.listdir(manager.bundles_root) if n.startswith(".staging-")], [])

                fail_bundle["id"] = None
                manager.install_bundle("locateanything3b")
                self.assertTrue(manager.bundle_installed("locateanything3b"))
                self.assertTrue(os.path.isfile(manager.bundle_file("locateanything3b", "model/config.json")))
                settings = ModelSettings()
                manager.apply_installed_to_settings(settings)
                self.assertEqual(settings.locateanything_model_dir, manager.bundle_file("locateanything3b", "model"))
                self.assertEqual(settings.locateanything_python, manager.bundle_python("locateanything3b"))

                # Uninstall one bundle clears only its setting paths and leaves the other bundle/base.
                self.assertTrue(manager.uninstall_bundle("sapiens2-pose-1b"))
                self.assertFalse(manager.uninstall_bundle("sapiens2-pose-1b"))
                self.assertTrue(manager.bundle_installed("locateanything3b"))
                self.assertTrue(manager.base_installed())
                self.assertTrue(manager.apply_installed_to_settings(settings))
                self.assertEqual(settings.sapiens2_checkpoint, "")
                self.assertEqual(settings.sapiens2_python, "")
                self.assertEqual(settings.locateanything_model_dir, manager.bundle_file("locateanything3b", "model"))

                with self.assertRaises(RuntimeManagerError):
                    manager.uninstall_base_runtime()
                manager.uninstall_bundle("locateanything3b")
                manager.uninstall_base_runtime()
                self.assertFalse(manager.base_installed())
                self.assertFalse(os.path.exists(manager.bundle_dir("locateanything3b")))
                manager.apply_installed_to_settings(settings)
                self.assertEqual(settings.locateanything_model_dir, "")
                self.assertEqual(settings.yolo_python, "")
                for root in (manager.runtime_root, manager.bundle_dir("locateanything3b")):
                    self.assertFalse(os.path.exists(root))
            finally:
                server.shutdown()
                server.server_close()

    def test_bundle_checksum_mismatch_rolls_back(self):
        from zajx_mocap_annotation.mcrec.runtime_manager import RuntimeManager, RuntimeManagerError

        with tempfile.TemporaryDirectory() as tmp:
            serve_root, manifest = self._build_fixture(tmp)
            bad_path = os.path.join(serve_root, "Maxjin", "zajx_mocap_annotation-runtime-base", "master", "bundles_manifest.json")
            manifest["bundles"]["sapiens2-pose-1b"]["files"][0]["sha256"] = "0" * 64
            self._dump_text(bad_path, json.dumps(manifest))
            server, port = self._start_server(serve_root)
            try:
                manager = RuntimeManager(
                    data_dir=os.path.join(tmp, "data"),
                    repo_id="Maxjin/zajx_mocap_annotation-runtime-base",
                    revision="master",
                    url_template=f"http://127.0.0.1:{port}/{{repo_id}}/{{revision}}/{{path}}",
                    venv_factory=lambda b, r, i: os.path.join(r, "venv", "Scripts", "python.exe"),
                    selftest_runner=lambda *a: None,
                )
                manager.ensure_base_runtime()
                with self.assertRaises(RuntimeManagerError):
                    manager.install_bundle("sapiens2-pose-1b")
                self.assertFalse(manager.bundle_installed("sapiens2-pose-1b"))
                self.assertEqual([n for n in os.listdir(manager.bundles_root) if n.startswith(".")], [])
                self.assertFalse(os.path.exists(os.path.join(manager.bundle_dir("sapiens2-pose-1b"), "weights", "sapiens2_1b_pose.safetensors")))
                self.assertTrue(manager.base_installed())
            finally:
                server.shutdown()
                server.server_close()


    def test_yolo_bundles_install_settings_and_uninstall_isolation(self):
        from zajx_mocap_annotation.mcrec.providers.model_config import ModelSettings
        from zajx_mocap_annotation.mcrec.runtime_manager import RuntimeManager

        with tempfile.TemporaryDirectory() as tmp:
            serve_root, _ = self._build_fixture(tmp)
            server, port = self._start_server(serve_root)
            events = []

            def venv_factory(base_python, bundle_root, bundle_id):
                vp = os.path.join(bundle_root, "venv", "Scripts", "python.exe")
                os.makedirs(os.path.dirname(vp), exist_ok=True)
                with open(vp, "w", encoding="utf-8") as f:
                    f.write("fake")
                return vp

            try:
                manager = RuntimeManager(
                    data_dir=os.path.join(tmp, "data"),
                    repo_id="Maxjin/zajx_mocap_annotation-runtime-base",
                    revision="master",
                    url_template=f"http://127.0.0.1:{port}/{{repo_id}}/{{revision}}/{{path}}",
                    venv_factory=venv_factory,
                    selftest_runner=lambda bid, root, py: events.append(bid),
                )
                manager.ensure_base_runtime()
                manager.install_bundle("yolo11s-detect")
                manager.install_bundle("yolo11s-pose")
                self.assertEqual(events, ["yolo11s-detect", "yolo11s-pose"])
                settings = ModelSettings()
                manager.apply_installed_to_settings(settings)
                self.assertEqual(settings.yolo_detect_weights, manager.bundle_file("yolo11s-detect", "weights/yolo11s.pt"))
                self.assertEqual(settings.yolo_pose_weights, manager.bundle_file("yolo11s-pose", "weights/yolo11s-pose.pt"))
                self.assertIn(settings.yolo_python, (manager.bundle_python("yolo11s-detect"), manager.bundle_python("yolo11s-pose")))
                self.assertTrue(manager.uninstall_bundle("yolo11s-pose"))
                manager.apply_installed_to_settings(settings)
                self.assertEqual(settings.yolo_pose_weights, "")
                self.assertEqual(settings.yolo_detect_weights, manager.bundle_file("yolo11s-detect", "weights/yolo11s.pt"))
                self.assertEqual(settings.yolo_python, manager.bundle_python("yolo11s-detect"))
                manager.uninstall_bundle("yolo11s-detect")
                manager.apply_installed_to_settings(settings)
                self.assertEqual(settings.yolo_detect_weights, "")
                self.assertEqual(settings.yolo_python, manager.base_python)
                manager.uninstall_base_runtime()
                self.assertFalse(manager.base_installed())
            finally:
                server.shutdown()
                server.server_close()

    def test_custom_local_weights_survive_bundle_install_and_uninstall(self):
        from zajx_mocap_annotation.mcrec.providers.model_config import ModelSettings
        from zajx_mocap_annotation.mcrec.runtime_manager import RuntimeManager

        with tempfile.TemporaryDirectory() as tmp:
            serve_root, _ = self._build_fixture(tmp)
            server, port = self._start_server(serve_root)

            def venv_factory(base_python, bundle_root, bundle_id):
                vp = os.path.join(bundle_root, "venv", "Scripts", "python.exe")
                os.makedirs(os.path.dirname(vp), exist_ok=True)
                with open(vp, "w", encoding="utf-8") as f:
                    f.write("fake")
                return vp

            try:
                manager = RuntimeManager(
                    data_dir=os.path.join(tmp, "data"),
                    repo_id="Maxjin/zajx_mocap_annotation-runtime-base",
                    revision="master",
                    url_template=f"http://127.0.0.1:{port}/{{repo_id}}/{{revision}}/{{path}}",
                    venv_factory=venv_factory,
                    selftest_runner=lambda bid, root, py: None,
                )
                local_sap = os.path.join(tmp, "local_sapiens.safetensors")
                local_det = os.path.join(tmp, "local_detect.pt")
                local_pose = os.path.join(tmp, "local_pose.pt")
                for path in (local_sap, local_det, local_pose):
                    with open(path, "wb") as f:
                        f.write(b"local-weights")
                local_loc = os.path.join(tmp, "local_locate")
                os.makedirs(local_loc, exist_ok=True)

                manager.ensure_base_runtime()
                settings = ModelSettings(
                    sapiens2_checkpoint=local_sap,
                    locateanything_model_dir=local_loc,
                    yolo_detect_weights=local_det,
                    yolo_pose_weights=local_pose,
                )
                manager.apply_installed_to_settings(settings)
                self.assertEqual(settings.sapiens2_checkpoint, local_sap)
                self.assertEqual(settings.locateanything_model_dir, local_loc)
                self.assertEqual(settings.yolo_detect_weights, local_det)
                self.assertEqual(settings.yolo_pose_weights, local_pose)
                self.assertEqual(settings.sapiens2_python, manager.base_python)
                self.assertEqual(settings.locateanything_python, manager.base_python)
                self.assertEqual(settings.yolo_python, manager.base_python)

                manager.install_bundle("sapiens2-pose-1b")
                manager.install_bundle("yolo11s-detect")
                manager.apply_installed_to_settings(settings)
                self.assertEqual(settings.sapiens2_checkpoint, local_sap)
                self.assertEqual(settings.sapiens2_python, manager.bundle_python("sapiens2-pose-1b"))
                self.assertEqual(settings.yolo_detect_weights, local_det)
                self.assertEqual(settings.yolo_pose_weights, local_pose)
                self.assertEqual(settings.yolo_python, manager.bundle_python("yolo11s-detect"))
                self.assertEqual(manager.custom_weight("sapiens2-pose-1b", settings), local_sap)
                self.assertEqual(manager.custom_weight("yolo11s-detect", settings), local_det)

                manager.uninstall_bundle("sapiens2-pose-1b")
                manager.uninstall_bundle("yolo11s-detect")
                manager.apply_installed_to_settings(settings)
                self.assertEqual(settings.sapiens2_checkpoint, local_sap)
                self.assertEqual(settings.locateanything_model_dir, local_loc)
                self.assertEqual(settings.yolo_detect_weights, local_det)
                self.assertEqual(settings.yolo_pose_weights, local_pose)
                self.assertEqual(settings.sapiens2_python, manager.base_python)
                self.assertEqual(settings.locateanything_python, manager.base_python)
                self.assertEqual(settings.yolo_python, manager.base_python)
                self.assertEqual(manager.custom_weight("sapiens2-pose-1b", settings), local_sap)
            finally:
                server.shutdown()
                server.server_close()


    def test_rtm_bundle_addon_archive_and_family_replace(self):
        import hashlib
        import zipfile

        from zajx_mocap_annotation.mcrec.providers.model_config import ModelSettings
        from zajx_mocap_annotation.mcrec.runtime_manager import RuntimeManager

        with tempfile.TemporaryDirectory() as tmp:
            serve_root, _ = self._build_fixture(tmp)
            server, port = self._start_server(serve_root)
            try:
                vendor_dir = os.path.join(tmp, "vendor")
                os.makedirs(vendor_dir, exist_ok=True)
                addon_zip = os.path.join(vendor_dir, "fake-rtm.zip")
                with zipfile.ZipFile(addon_zip, "w") as zf:
                    zf.writestr("Lib/site-packages/fakertm.py", "VALUE = 1\n")
                addon_bytes = open(addon_zip, "rb").read()
                addon_sha = hashlib.sha256(addon_bytes).hexdigest()
                addon_catalog = {
                    "rtm": {
                        "title": "fake rtm addon",
                        "archive": "fake-rtm.zip",
                        "size": len(addon_bytes),
                        "sha256": addon_sha,
                        "verify_imports": ["fakertm"],
                    }
                }
                manifest_path = os.path.join(serve_root, "Maxjin", "zajx_mocap_annotation-runtime-base", "master", "bundles_manifest.json")
                manifest = json.load(open(manifest_path, encoding="utf-8"))
                payload_hashes = {}
                for bundle_id in ("rtmo-s", "rtmo-m"):
                    zip_rel = f"openmmlab/rtmo/test/{bundle_id}.zip"
                    zip_path = os.path.join(serve_root, zip_rel.replace("/", os.sep))
                    os.makedirs(os.path.dirname(zip_path), exist_ok=True)
                    with zipfile.ZipFile(zip_path, "w") as zf:
                        zf.writestr("pkg/end2end.onnx", f"{bundle_id}-onnx".encode())
                    zip_bytes = open(zip_path, "rb").read()
                    payload_hashes[bundle_id] = hashlib.sha256(zip_bytes).hexdigest()
                    manifest["bundles"][bundle_id] = {
                        "id": bundle_id,
                        "provider": "rtmo",
                        "title": f"RTMO {bundle_id}",
                        "repo_id": "openmmlab/rtmo",
                        "revision": "test",
                        "license": "test-rtm",
                        "requires_addon": "rtm",
                        "files": [
                            {
                                "remote": f"{bundle_id}.zip",
                                "local": f"model/{bundle_id}.onnx",
                                "size": len(zip_bytes),
                                "sha256": payload_hashes[bundle_id],
                                "archive": True,
                            }
                        ],
                        "settings_mapping": {
                            "rtmo_model_path": f"model/{bundle_id}.onnx",
                            "rtm_python": "<venv>/Scripts/python.exe",
                        },
                    }
                self._dump_text(manifest_path, json.dumps(manifest))
                events = []

                def venv_factory(base_python, bundle_root, bundle_id):
                    vp = os.path.join(bundle_root, "venv", "Scripts", "python.exe")
                    os.makedirs(os.path.dirname(vp), exist_ok=True)
                    with open(vp, "w", encoding="utf-8") as f:
                        f.write("fake-venv-python")
                    return vp

                manager = RuntimeManager(
                    data_dir=os.path.join(tmp, "data"),
                    repo_id="Maxjin/zajx_mocap_annotation-runtime-base",
                    revision="master",
                    url_template=f"http://127.0.0.1:{port}/{{repo_id}}/{{revision}}/{{path}}",
                    venv_factory=venv_factory,
                    selftest_runner=lambda bid, root, py: events.append(bid),
                    addon_probe=lambda staging: os.path.isfile(os.path.join(staging, "Lib", "site-packages", "fakertm.py")),
                    bundled_addon_dir=vendor_dir,
                    addon_catalog=addon_catalog,
                )
                manager.ensure_base_runtime()
                manager.install_bundle("rtmo-s")
                self.assertEqual(events, ["rtmo-s"])
                self.assertTrue(manager.addon_installed("rtm"))
                self.assertTrue(os.path.isfile(os.path.join(manager.runtime_root, "Lib", "site-packages", "fakertm.py")))
                onnx_s = manager.bundle_file("rtmo-s", "model/rtmo-s.onnx")
                self.assertEqual(open(onnx_s, "rb").read(), b"rtmo-s-onnx")

                settings = ModelSettings()
                manager.apply_installed_to_settings(settings)
                self.assertEqual(settings.rtmo_model_path, onnx_s)
                self.assertEqual(settings.rtm_python, manager.bundle_python("rtmo-s"))
                self.assertEqual(manager.custom_weight("rtmo-s", settings), "")

                # Installing another variant replaces the family's active bundle.
                manager.install_bundle("rtmo-m")
                self.assertFalse(manager.bundle_installed("rtmo-s"))
                self.assertTrue(manager.bundle_installed("rtmo-m"))
                manager.apply_installed_to_settings(settings)
                self.assertEqual(settings.rtmo_model_path, manager.bundle_file("rtmo-m", "model/rtmo-m.onnx"))
                self.assertEqual(settings.rtm_python, manager.bundle_python("rtmo-m"))

                # Local RTM override survives bundle uninstall; rtm_python falls back to base.
                local_onnx = os.path.join(tmp, "local_rtmo.onnx")
                with open(local_onnx, "wb") as f:
                    f.write(b"local-onnx")
                settings.rtmo_model_path = local_onnx
                manager.apply_installed_to_settings(settings)
                self.assertEqual(settings.rtmo_model_path, local_onnx)
                manager.uninstall_bundle("rtmo-m")
                manager.apply_installed_to_settings(settings)
                self.assertEqual(settings.rtmo_model_path, local_onnx)
                self.assertEqual(settings.rtm_python, manager.base_python)
                settings.rtmo_model_path = ""
                manager.apply_installed_to_settings(settings)
                self.assertEqual(settings.rtmo_model_path, "")
                self.assertEqual(settings.rtm_python, manager.base_python)
            finally:
                server.shutdown()
                server.server_close()


class DataNavigationTests(unittest.TestCase):
    def _make_empty_prefix_fixture(self, tmp: str) -> str:
        session_dir = make_recording(tmp, write_images=True)
        # Frame 0 has no detections.
        for folder, key, group_key in (("skeleton", "poses_2d", "poses_2d"), ("object", "objects_2d", "objects_2d")):
            path = os.path.join(session_dir, folder, "frame_000000.json")
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            for group in data[group_key]:
                group["detections"] = []
            _dump(path, data)
        # Frame 1 keeps data only in cam 1.
        sk_path = os.path.join(session_dir, "skeleton", "frame_000001.json")
        with open(sk_path, encoding="utf-8") as f:
            sk = json.load(f)
        for group in sk["poses_2d"]:
            if group["cam_id"] == 0:
                group["detections"] = []
        _dump(sk_path, sk)
        return session_dir

    def test_first_next_prev_data_frame_any_camera(self):
        from zajx_mocap_annotation.mcrec.navigation import (
            camera_has_data,
            find_first_data_frame,
            find_next_data_frame,
            find_prev_data_frame,
            first_camera_with_data,
            frame_has_data,
        )

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = self._make_empty_prefix_fixture(tmp)
            session = MCRecSession(session_dir)
            project = OverlayProject(os.path.join(tmp, "overlay.zajx_mocap_annotation.json"))
            self.assertFalse(frame_has_data(session, project, 0))
            self.assertTrue(frame_has_data(session, project, 1))
            self.assertEqual(find_first_data_frame(session, project), 1)
            self.assertEqual(first_camera_with_data(session, project, 1), 1)
            self.assertFalse(camera_has_data(session, project, 1, 0))
            self.assertTrue(camera_has_data(session, project, 1, 1))
            self.assertEqual(find_next_data_frame(session, project, 0), 1)
            self.assertEqual(find_prev_data_frame(session, project, 1), None)
            self.assertEqual(find_next_data_frame(session, project, 1), None)

            # Non-rejected extras make a frame "has data"; rejected ones do not.
            extra_id = project.add_extra(KIND_OBJECT, 2, 0, [5.0, 5.0, 20.0, 20.0], label=0, label_name="box", source="manual")
            self.assertTrue(frame_has_data(session, project, 2))
            self.assertEqual(find_next_data_frame(session, project, 1), 2)
            self.assertEqual(find_prev_data_frame(session, project, 2), 1)
            self.assertEqual(first_camera_with_data(session, project, 2), 0)
            project.apply_status(extra_id, STATUS_REJECTED)
            self.assertFalse(frame_has_data(session, project, 2))
            self.assertIsNone(find_next_data_frame(session, project, 1))

    def test_window_auto_jumps_to_first_data_and_next_data(self):
        try:
            from PySide6.QtWidgets import QApplication
        except ImportError:
            self.skipTest("PySide6 not installed")
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        from zajx_mocap_annotation.mcrec.window import McrecReviewWindow

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = self._make_empty_prefix_fixture(tmp)
            project_path = os.path.join(tmp, "overlay.zajx_mocap_annotation.json")
            window = McrecReviewWindow(session_dir=session_dir, project_path=project_path)
            window.show()
            app.processEvents()
            try:
                # New project auto-jumps to frame 1 and switches to cam 1 (only camera with data there).
                self.assertEqual(window.frame_index, 1)
                self.assertEqual(window.cam_id, 1)
                self.assertIn("有数据", window.lblDataState.text())
                self.assertTrue(window.btnFirstData.isEnabled())
                self.assertTrue(window.btnNextData.isEnabled())
                self.assertTrue(window.btnModelConfig.isEnabled())
                self.assertFalse(hasattr(window, "btnRuntime"))
                self.assertFalse(hasattr(window, "btnModelSettings"))
                self.assertEqual(window.btnModelConfig.text(), "模型配置")

                window.project.add_extra(KIND_OBJECT, 2, 0, [5.0, 5.0, 20.0, 20.0], label=0, label_name="box", source="manual")
                window._goto_next_data()
                self.assertEqual(window.frame_index, 2)
                self.assertEqual(window.cam_id, 0)  # auto-switch to the camera that has data on frame 2
                self.assertTrue(window.btnPrevData.isEnabled())
                window._goto_prev_data()
                self.assertEqual((window.frame_index, window.cam_id), (1, 1))
                window._goto_frame(0)
                self.assertIn("无预标注数据", window.lblDataState.text())
                window._goto_first_data()
                self.assertEqual((window.frame_index, window.cam_id), (1, 1))
                window._goto_next_data()
                self.assertEqual(window.frame_index, 2)

                # Source visibility menu + scheme swatches + auto-release controls.
                from zajx_mocap_annotation.mcrec.sources import SOURCE_ORDER

                self.assertEqual(set(window._source_checks), set(SOURCE_ORDER))
                self.assertFalse(window.btnSapiens.icon().isNull())
                self.assertFalse(window.btnLocate.icon().isNull())
                self.assertFalse(window.btnYoloPose.icon().isNull())
                self.assertFalse(window.btnYoloDetect.icon().isNull())
                self.assertFalse(window.actRtmo.icon().isNull())
                self.assertTrue(window.btnRtmPose.isEnabled())
                self.assertTrue(window.chkRawGhost.isChecked())
                self.assertEqual(window._source_checks["mcrec"].isChecked(), True)
                window._goto_first_data()
                app.processEvents()
                self.assertEqual((window.frame_index, window.cam_id), (1, 1))
                item = next(it for it in window.items if it.source == "mcrec")
                self.assertTrue(window._visible_in_ui(item))
                self.assertTrue(window.canvas._is_visible(item))
                self.assertTrue(window.canvas._show_raw_ghost)
                window._source_checks["mcrec"].setChecked(False)
                self.assertFalse(window._visible_in_ui(item))
                self.assertFalse(window.canvas._is_visible(item))
                self.assertFalse(window.canvas._show_raw_ghost)
                window._source_checks["mcrec"].setChecked(True)
                self.assertTrue(window._visible_in_ui(item))
                self.assertTrue(window.canvas._show_raw_ghost)
                # After a relabel, both original MCIS (blue ghost) and new scheme are auto-enabled.
                window._source_checks["sapiens2"].setChecked(False)
                window._source_checks["mcrec"].setChecked(False)
                window.chkRawGhost.setChecked(False)
                window._ensure_relabel_display_sources("sapiens2")
                self.assertTrue(window._source_checks["sapiens2"].isChecked())
                self.assertTrue(window._source_checks["mcrec"].isChecked())
                self.assertTrue(window.chkRawGhost.isChecked())
                self.assertTrue(window.canvas._show_raw_ghost)
            finally:
                window.close()
                window.deleteLater()
                app.processEvents()


class ContinuousReviewTests(unittest.TestCase):
    def _make_fixture(self, tmp: str) -> str:
        session_dir = make_recording(tmp, write_images=True)
        obj_path = os.path.join(session_dir, "object", "frame_000002.json")
        with open(obj_path, encoding="utf-8") as f:
            obj = json.load(f)
        for group in obj["objects_2d"]:
            if group["cam_id"] == 1:
                group["detections"].append(_object_detection(track_id=9, label=0, confidence=0.7))
        _dump(obj_path, obj)
        return session_dir

    def test_pending_view_scan_is_camera_major_with_wrap(self):
        from zajx_mocap_annotation.mcrec.navigation import (
            find_first_pending_view,
            find_next_pending_view,
        )

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = self._make_fixture(tmp)
            session = MCRecSession(session_dir)
            project = OverlayProject(os.path.join(tmp, "overlay.zajx_mocap_annotation.json"))
            objects_only = lambda item: item.kind == KIND_OBJECT
            # Camera-major order: finish cam0 frames before moving to cam1.
            self.assertEqual(find_first_pending_view(session, project, objects_only), ((0, 0), 0, 0, 0))
            self.assertEqual(find_next_pending_view(session, project, 0, 0, objects_only), ((1, 2), 0, 0, 0))
            project.apply_status("obj:0:0:3:0", STATUS_CONFIRMED)
            self.assertEqual(find_first_pending_view(session, project, objects_only), ((1, 2), 0, 0, 0))

            # Last object view: wrap finds nothing; totals cover confirmed/rejected + hidden pending skeletons.
            view, confirmed, rejected, hidden = find_next_pending_view(session, project, 1, 2, objects_only)
            self.assertIsNone(view)
            self.assertEqual((confirmed, rejected, hidden), (1, 0, 3))

            # A pending extra on cam0 frame1 is the next view after wrapping; rejecting removes it again.
            extra_id = project.add_extra(KIND_OBJECT, 1, 0, [5.0, 5.0, 20.0, 20.0], label=0, label_name="lantern", source="manual")
            self.assertEqual(find_next_pending_view(session, project, 1, 2, objects_only), ((0, 1), 0, 0, 0))
            project.apply_status(extra_id, STATUS_REJECTED)
            project.apply_status("obj:2:1:9:0", STATUS_CONFIRMED)
            view, confirmed, rejected, hidden = find_first_pending_view(session, project, objects_only)
            self.assertIsNone(view)
            self.assertEqual((confirmed, rejected, hidden), (2, 1, 3))

    def test_window_continuous_review_advances_camera_major(self):
        try:
            from PySide6.QtWidgets import QApplication
        except ImportError:
            self.skipTest("PySide6 not installed")
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        from PySide6.QtCore import QSettings
        from zajx_mocap_annotation.mcrec.window import McrecReviewWindow

        settings = QSettings("ZAJX", "MocapAnnotation")
        had_setting = settings.contains("mcrec/continuous_review")
        original_setting = settings.value("mcrec/continuous_review", "true")
        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            project_path = os.path.join(tmp, "overlay.zajx_mocap_annotation.json")
            window = McrecReviewWindow(session_dir=session_dir, project_path=project_path)
            window.show()
            app.processEvents()
            try:
                window.chkContinuous.setChecked(True)
                # Opening a session with continuous review selects the first pending item automatically.
                self.assertEqual((window.frame_index, window.cam_id), (0, 0))
                self.assertEqual(window.selected_id, "sk:0:0:7:0")

                window._set_selected_status(STATUS_CONFIRMED)
                self.assertEqual(window.selected_id, "obj:0:0:3:0")
                window._set_selected_status(STATUS_REJECTED)
                # cam0 frame0 done -> same camera next frame (cam0 frame1), not another camera.
                self.assertEqual((window.frame_index, window.cam_id), (1, 0))
                self.assertEqual(window.selected_id, "sk:1:0:15:0")
                window._set_selected_status(STATUS_CONFIRMED)
                # cam0 exhausted (frame2 empty) -> next camera with pending items (cam1 frame1).
                self.assertEqual((window.frame_index, window.cam_id), (1, 1))
                self.assertEqual(window.selected_id, "sk:1:1:3:0")
                window._set_selected_status(STATUS_CONFIRMED)
                # Everything reviewed: stay on the view and report completion with totals.
                self.assertEqual((window.frame_index, window.cam_id), (1, 1))
                self.assertIn("全部处理完成", window.lblStatus.text())
                self.assertIn("已确认 3", window.lblStatus.text())
                self.assertIn("已弃用 1", window.lblStatus.text())

                # Manual view changes auto-select pending items only.
                window._set_camera(0)
                window._goto_frame(0)
                self.assertIsNone(window.selected_id)
                extra_id = window.project.add_extra(KIND_OBJECT, 2, 0, [5.0, 5.0, 20.0, 20.0], label=0, label_name="lantern", source="manual")
                window._goto_frame(2)
                self.assertEqual((window.frame_index, window.cam_id), (2, 0))
                self.assertEqual(window.selected_id, extra_id)

                # Turning continuous review off restores the old stop-at-view-end behavior.
                window.chkContinuous.setChecked(False)
                window._set_selected_status(STATUS_CONFIRMED)
                self.assertEqual((window.frame_index, window.cam_id), (2, 0))
                self.assertIn("本相机当前帧已无待确认项", window.lblStatus.text())
            finally:
                window.close()
                window.deleteLater()
                app.processEvents()
        if had_setting:
            settings.setValue("mcrec/continuous_review", original_setting)
        else:
            settings.remove("mcrec/continuous_review")


class StatusColorTests(unittest.TestCase):
    def test_confirmed_rejected_and_pending_have_distinct_colors(self):
        try:
            from PySide6.QtWidgets import QApplication
        except ImportError:
            self.skipTest("PySide6 not installed")
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        from zajx_mocap_annotation.mcrec.sources import CONFIRMED_COLOR, REJECTED_COLOR
        from zajx_mocap_annotation.mcrec.window import McrecReviewWindow

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            project_path = os.path.join(tmp, "overlay.zajx_mocap_annotation.json")
            window = McrecReviewWindow(session_dir=session_dir, project_path=project_path)
            window.show()
            app.processEvents()
            try:
                obj_id = "obj:0:0:3:0"
                window._select_item(obj_id)
                pending = window._item_by_id(obj_id)
                self.assertEqual(pending.status, STATUS_PENDING)
                # Pending keeps the source color (amber for raw MCIS objects).
                self.assertEqual(window._list_color(pending).name(), "#f59e0b")
                self.assertEqual(window.canvas._status_color(pending).name(), "#f59e0b")
                window._set_selected_status(STATUS_CONFIRMED, advance=False)
                confirmed = window._item_by_id(obj_id)
                self.assertEqual(confirmed.status, STATUS_CONFIRMED)
                self.assertEqual(window._list_color(confirmed).name(), CONFIRMED_COLOR)
                self.assertEqual(window.canvas._status_color(confirmed).name(), CONFIRMED_COLOR)
                window._set_selected_status(STATUS_REJECTED, advance=False)
                rejected = window._item_by_id(obj_id)
                self.assertEqual(rejected.status, STATUS_REJECTED)
                self.assertEqual(window._list_color(rejected).name(), REJECTED_COLOR)
                self.assertEqual(window.canvas._status_color(rejected).name(), REJECTED_COLOR)
            finally:
                window.close()
                window.deleteLater()
                app.processEvents()


class ModelSettingsAndParsingTests(unittest.TestCase):
    def test_model_settings_roundtrip_and_partial_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "models.json")
            defaults = load_model_settings(path)
            self.assertEqual(defaults.config_path, path)
            self.assertTrue(defaults.sapiens2_checkpoint)
            self.assertTrue(defaults.locateanything_model_dir)
            self.assertEqual(defaults.device, "cuda:0")
            _dump(path, {"sapiens2_checkpoint": "X:/custom/sapiens.safetensors", "device": "cpu", "yolo_conf": 0.4})
            merged = load_model_settings(path)
            self.assertEqual(merged.sapiens2_checkpoint, "X:/custom/sapiens.safetensors")
            self.assertEqual(merged.device, "cpu")
            self.assertAlmostEqual(merged.yolo_conf, 0.4)
            self.assertEqual(merged.locateanything_model_dir, defaults.locateanything_model_dir)
            merged.sapiens2_python = "X:/envs/sapiens2/python.exe"
            saved_path = save_model_settings(merged)
            self.assertEqual(saved_path, path)
            with open(path, encoding="utf-8") as f:
                saved = json.load(f)
            self.assertNotIn("config_path", saved)
            self.assertEqual(saved["sapiens2_python"], "X:/envs/sapiens2/python.exe")
            reloaded = load_model_settings(path)
            self.assertEqual(reloaded.sapiens2_python, "X:/envs/sapiens2/python.exe")
            self.assertEqual(reloaded.device, "cpu")

    def test_vlm_settings_roundtrip_and_encrypted_api_key(self):
        if os.name != "nt":
            self.skipTest("Windows DPAPI required")
        from zajx_mocap_annotation.mcrec.providers.model_config import protect_secret, unprotect_secret

        secret = "sk-vlm-test-0123456789"
        token = protect_secret(secret)
        self.assertTrue(token.startswith("dpapi:"))
        self.assertNotIn(secret, token)
        self.assertEqual(unprotect_secret(token), secret)
        self.assertEqual(unprotect_secret("dpapi:AAAA"), "")
        self.assertEqual(unprotect_secret("plain-text"), "")
        self.assertEqual(protect_secret(""), "")

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "models.json")
            settings = load_model_settings(path)
            settings.vlm_base_url = "http://192.168.1.50:8000/v1"
            settings.vlm_model = "qwen4-vl"
            settings.vlm_api_key = secret
            settings.vlm_concurrency = 6
            settings.vlm_timeout = 90.0
            save_model_settings(settings, path)
            with open(path, encoding="utf-8") as f:
                raw = f.read()
            self.assertNotIn(secret, raw)
            data = json.loads(raw)
            self.assertNotIn("vlm_api_key", data)
            self.assertTrue(data["vlm_api_key_enc"].startswith("dpapi:"))
            reloaded = load_model_settings(path)
            self.assertEqual(reloaded.vlm_base_url, "http://192.168.1.50:8000/v1")
            self.assertEqual(reloaded.vlm_model, "qwen4-vl")
            self.assertEqual(reloaded.vlm_api_key, secret)
            self.assertEqual(reloaded.vlm_concurrency, 6)
            self.assertEqual(reloaded.vlm_timeout, 90.0)

            # A corrupt/foreign token yields an empty key without breaking other fields.
            data["vlm_api_key_enc"] = "dpapi:AAAA"
            _dump(path, data)
            broken = load_model_settings(path)
            self.assertEqual(broken.vlm_api_key, "")
            self.assertEqual(broken.vlm_model, "qwen4-vl")

    def test_locateanything_parse_answer(self):
        raw = (
            "<ref>person</ref><box><762><306><999><798></box>"
            "<ref>box</ref><box>None</box>"
            "<ref>bag</ref><box><100><100><200><200></box>"
            "<ref>zero</ref><box><100><100><100><200></box>"
            "<ref>short</ref><box><1><2></box><|im_end|>"
        )
        boxes = parse_answer(raw, 640, 512)
        self.assertEqual(len(boxes), 2)
        self.assertEqual(boxes[0]["label"], "person")
        self.assertEqual(boxes[0]["bbox"], [487.68, 156.67, 639.36, 408.58])
        self.assertEqual(boxes[1], {"label": "bag", "bbox": [64.0, 51.2, 128.0, 102.4]})
        self.assertEqual(parse_answer("", 640, 512), [])
        self.assertEqual(parse_answer("<ref>x</ref><box>None</box>", 640, 512), [])
        self.assertEqual(normalize_categories("person</c> box,bag、cup"), ["person", "box", "bag", "cup"])
        self.assertEqual(normalize_categories(["a", " b ", ""]), ["a", "b"])
        self.assertEqual(normalize_categories(""), [])


class PrelabelHelperTests(unittest.TestCase):
    def test_default_batch_frame_range(self):
        self.assertEqual(default_batch_frame_range(10, 100), (10, 39))
        self.assertEqual(default_batch_frame_range(95, 100), (95, 99))
        self.assertEqual(default_batch_frame_range(200, 100), (99, 99))
        self.assertEqual(default_batch_frame_range(0, 0), (0, 0))
        self.assertEqual(categories_from_text("person</c> box，bag、cup"), ["person", "box", "bag", "cup"])

    def test_apply_sapiens2_only_to_pending(self):
        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            session = MCRecSession(session_dir)
            frame = session.load_frame(0)
            project = OverlayProject(os.path.join(tmp, "overlay.zajx_mocap_annotation.json"))
            sk_id = "sk:0:0:7:0"
            items = items_for_camera(frame, 0, project)
            instances, snapshot = prepare_sapiens2_request(items)
            self.assertEqual(len(instances), 1)
            points = [[20.0 + i, 10.0 + i * 0.5, 0.9] for i in range(17)]
            result = {"instances": [{"id": sk_id, "keypoints": points}]}
            applied, skipped = apply_sapiens2_result(project, snapshot, result)
            self.assertEqual((applied, skipped), (1, 0))
            entry = project.get_entry(sk_id)
            self.assertEqual(entry["source"], "sapiens2")
            self.assertEqual(entry["status"], STATUS_PENDING)
            self.assertEqual(entry["keypoints"][0], [20.0, 10.0, 0.9])

            # Confirmed and rejected targets are never overwritten.
            for status in (STATUS_CONFIRMED, STATUS_REJECTED):
                project.apply_status(sk_id, status)
                before = copy.deepcopy(project.get_entry(sk_id).get("keypoints"))
                applied, skipped = apply_sapiens2_result(project, snapshot, result)
                self.assertEqual((applied, skipped), (0, 1))
                self.assertEqual(project.get_entry(sk_id).get("keypoints"), before)
                self.assertEqual(project.get_status(sk_id), status)

            with self.assertRaises(ValueError):
                apply_sapiens2_result(project, snapshot, "not-a-dict")

    def test_sapiens2_stale_snapshot_and_deleted_extra_are_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            session = MCRecSession(session_dir)
            frame = session.load_frame(0)
            project = OverlayProject(os.path.join(tmp, "overlay.zajx_mocap_annotation.json"))
            sk_id = "sk:0:0:7:0"
            raw_bbox = [10.0, 8.0, 40.0, 40.0]
            raw_kps = [[15.0 + i, 12.0 + i * 0.5, 0.8] for i in range(17)]
            items = items_for_camera(frame, 0, project)
            instances, snapshot = prepare_sapiens2_request(items, project)
            self.assertEqual(snapshot[sk_id]["rev"], 0)
            # Human moves the item while the model request is loading.
            edited = [list(p) for p in raw_kps]
            edited[0] = [18.0, 14.0, 0.8]
            project.apply_geometry(sk_id, raw_bbox, raw_kps, raw_bbox, edited)
            rev_after_edit = project.item_revision(sk_id)
            self.assertGreater(rev_after_edit, 0)
            points = [[20.0 + i, 10.0 + i * 0.5, 0.9] for i in range(17)]
            applied, skipped = apply_sapiens2_result(project, snapshot, {"instances": [{"id": sk_id, "keypoints": points}]})
            self.assertEqual((applied, skipped), (0, 1))
            self.assertEqual(project.get_entry(sk_id)["keypoints"][0], [18.0, 14.0, 0.8])
            self.assertEqual(project.item_revision(sk_id), rev_after_edit)

            # A fresh snapshot/same revision can be applied normally.
            items = items_for_camera(frame, 0, project)
            instances, snapshot = prepare_sapiens2_request(items, project)
            applied, skipped = apply_sapiens2_result(project, snapshot, {"instances": [{"id": sk_id, "keypoints": points}]})
            self.assertEqual((applied, skipped), (1, 0))
            self.assertEqual(project.get_entry(sk_id)["keypoints"][0], [20.0, 10.0, 0.9])

            # Deleting a pending extra while the request is in flight must skip it.
            extra_id = project.add_extra(KIND_SKELETON, 0, 0, [10.0, 8.0, 40.0, 40.0], keypoints=raw_kps, label=0, label_name="person", source="yolo_pose")
            items = items_for_camera(frame, 0, project)
            instances, snapshot = prepare_sapiens2_request(items, project)
            self.assertIn(extra_id, snapshot)
            project.remove_extra(extra_id)
            applied, skipped = apply_sapiens2_result(project, snapshot, {"instances": [{"id": extra_id, "keypoints": points}]})
            self.assertEqual((applied, skipped), (0, 1))
            self.assertNotIn(extra_id, project.extras)
            self.assertNotIn(extra_id, project.items)

    def test_apply_rtmo_matches_pending_and_adds_new_skeleton_extras(self):
        from zajx_mocap_annotation.mcrec.prelabel import apply_rtmo_result, prepare_rtmo_snapshot

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            session = MCRecSession(session_dir)
            frame = session.load_frame(0)
            project = OverlayProject(os.path.join(tmp, "overlay.zajx_mocap_annotation.json"))
            raw_id = items_for_camera(frame, 0, project)[0].id
            points = [[20.0 + i, 10.0 + i * 0.5, 0.9] for i in range(17)]
            items = items_for_camera(frame, 0, project)
            snapshot = prepare_rtmo_snapshot(items, project)
            result = {
                "detections": [
                    {"bbox": [1, 1, 30, 30], "keypoints": points, "score": 0.88},
                    {"bbox": [200, 200, 260, 320], "keypoints": points, "score": 0.77},
                ]
            }
            updated, added, removed, skipped = apply_rtmo_result(project, snapshot, result, 0, 0)
            self.assertEqual((updated, added, removed, skipped), (1, 1, 0, 0))
            self.assertEqual(project.get_entry(raw_id)["source"], "rtmo")
            self.assertEqual(project.get_entry(raw_id)["keypoints"][0], [20.0, 10.0, 0.9])
            refreshed = items_for_camera(frame, 0, project)
            rtmo_extras = [it for it in refreshed if it.is_extra and it.source == "rtmo"]
            self.assertEqual(len(rtmo_extras), 1)
            self.assertEqual(rtmo_extras[0].status, STATUS_PENDING)
            self.assertEqual(rtmo_extras[0].kind, KIND_SKELETON)
            self.assertEqual(len(rtmo_extras[0].keypoints), 17)

            # Rerun replaces the old pending RTMO extra; confirmed targets are not overwritten.
            project.apply_status(raw_id, STATUS_CONFIRMED)
            items = items_for_camera(frame, 0, project)
            snapshot2 = prepare_rtmo_snapshot(items, project)
            updated, added, removed, skipped = apply_rtmo_result(project, snapshot2, result, 0, 0)
            self.assertEqual(updated, 0)
            self.assertEqual(added, 2)  # confirmed raw skeleton not matched; both detections become extras
            self.assertEqual(removed, 1)
            self.assertEqual(project.get_status(raw_id), STATUS_CONFIRMED)
            self.assertEqual(project.get_entry(raw_id)["source"], "rtmo")
            self.assertEqual(project.get_entry(raw_id)["keypoints"][0], [20.0, 10.0, 0.9])

    def test_apply_locateanything_replaces_pending_keeps_confirmed(self):
        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            session = MCRecSession(session_dir)
            frame = session.load_frame(0)
            project = OverlayProject(os.path.join(tmp, "overlay.zajx_mocap_annotation.json"))
            first = {"boxes": [{"label": "Person", "bbox": [5, 5, 20, 20]}, {"label": "bag", "bbox": [30, 30, 44, 44]}]}
            added, removed = apply_locateanything_result(project, first, 0, 0, ["person", "box"])
            self.assertEqual((added, removed), (2, 0))
            extras = [it for it in items_for_camera(frame, 0, project) if it.is_extra]
            self.assertEqual({it.class_name for it in extras}, {"person", "bag"})  # canonical query names
            box_extra = next(it for it in extras if it.class_name == "person")
            other = next(it for it in extras if it.id != box_extra.id)

            project.apply_status(box_extra.id, STATUS_CONFIRMED)
            project.apply_geometry(box_extra.id, box_extra.raw_bbox, None, [6.0, 6.0, 21.0, 21.0], None, raw_has_keypoints=False)
            second = {"boxes": [{"label": "box", "bbox": [40, 40, 50, 50]}]}
            added, removed = apply_locateanything_result(project, second, 0, 0, ["person", "box"])
            self.assertEqual((added, removed), (1, 1))
            self.assertNotIn(other.id, project.extras)
            self.assertIn(box_extra.id, project.extras)
            self.assertEqual(project.get_status(box_extra.id), STATUS_CONFIRMED)
            self.assertEqual(project.extras[box_extra.id]["bbox"], [6.0, 6.0, 21.0, 21.0])
            new_extra = [it for it in items_for_camera(frame, 0, project) if it.is_extra and it.id != box_extra.id][0]
            self.assertEqual(new_extra.class_name, "box")
            self.assertEqual(new_extra.raw_label, 1)
            with self.assertRaises(ValueError):
                apply_locateanything_result(project, None, 0, 0, ["box"])

    def test_apply_yolo_detect_and_pose_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            session = MCRecSession(session_dir)
            frame = session.load_frame(0)
            project = OverlayProject(os.path.join(tmp, "overlay.zajx_mocap_annotation.json"))

            detect_result = {
                "task": "detect",
                "boxes": [
                    {"label": "bag", "class_id": 2, "confidence": 0.82, "bbox": [5, 6, 25, 30]},
                    {"label": "capsule", "class_id": 0, "confidence": 0.4, "bbox": [30, 20, 40, 44]},
                ],
            }
            added, removed = apply_yolo_detect_result(project, detect_result, 0, 0)
            self.assertEqual((added, removed), (2, 0))
            extras = [it for it in items_for_camera(frame, 0, project) if it.is_extra]
            self.assertEqual({it.class_name for it in extras}, {"bag", "capsule"})
            self.assertTrue(all(it.source == "yolo_detect" and it.status == STATUS_PENDING for it in extras))
            bag = next(it for it in extras if it.class_name == "bag")
            self.assertAlmostEqual(bag.score, 0.82)
            self.assertEqual(bag.raw_label, 2)

            project.apply_status(bag.id, STATUS_CONFIRMED)
            added, removed = apply_yolo_detect_result(project, {"boxes": [{"label": "bag", "class_id": 2, "confidence": 0.9, "bbox": [6, 6, 26, 30]}]}, 0, 0)
            self.assertEqual((added, removed), (1, 1))
            self.assertEqual(project.get_status(bag.id), STATUS_CONFIRMED)

            keypoints = [[20.0 + i, 12.0 + i * 0.5, 0.9] for i in range(17)]
            pose_result = {
                "task": "pose",
                "detections": [
                    {"label": "person", "class_id": 0, "confidence": 0.77, "bbox": [10, 8, 44, 42], "keypoints": keypoints},
                    {"label": "person", "class_id": 0, "confidence": 0.1, "bbox": [1, 1, 5, 5], "keypoints": [[0, 0, 0]] * 17},
                ],
            }
            added, removed, skipped = apply_yolo_pose_result(project, pose_result, 0, 0)
            self.assertEqual((added, removed, skipped), (1, 0, 1))
            items = items_for_camera(frame, 0, project)
            skeleton_extras = [it for it in items if it.is_extra and it.kind == KIND_SKELETON]
            self.assertEqual(len(skeleton_extras), 1)
            skeleton_extra = skeleton_extras[0]
            self.assertEqual(skeleton_extra.source, "yolo_pose")
            self.assertEqual(len(skeleton_extra.keypoints), 17)
            self.assertEqual(skeleton_extra.keypoints[0], [20.0, 12.0, 0.9])
            self.assertAlmostEqual(skeleton_extra.score, 0.77)
            self.assertEqual(skeleton_extra.status, STATUS_PENDING)

            # Rerunning YOLO pose replaces the pending skeleton extra.
            added, removed, skipped = apply_yolo_pose_result(project, pose_result, 0, 0)
            self.assertEqual((added, removed, skipped), (1, 1, 1))
            self.assertNotIn(skeleton_extra.id, project.extras)
            items = items_for_camera(frame, 0, project)
            skeleton_extra = next(it for it in items if it.is_extra and it.kind == KIND_SKELETON)

            # Pending YOLO pose suggestions can be re-labeled by Sapiens2 like raw skeletons.
            instances, snapshot = prepare_sapiens2_request(items)
            ids = {inst["id"] for inst in instances}
            self.assertIn(skeleton_extra.id, ids)
            new_points = [[30.0 + i, 20.0 + i * 0.5, 0.8] for i in range(17)]
            applied, skipped_sk = apply_sapiens2_result(
                project, snapshot, {"instances": [{"id": skeleton_extra.id, "keypoints": new_points}]}
            )
            self.assertEqual((applied, skipped_sk), (1, 0))
            refreshed = next(it for it in items_for_camera(frame, 0, project) if it.id == skeleton_extra.id)
            self.assertEqual(refreshed.source, "sapiens2")
            self.assertEqual(refreshed.keypoints[0], [30.0, 20.0, 0.8])
            self.assertEqual(refreshed.status, STATUS_PENDING)

            with self.assertRaises(ValueError):
                apply_yolo_detect_result(project, None, 0, 0)
            with self.assertRaises(ValueError):
                apply_yolo_pose_result(project, None, 0, 0)


class ExtraItemsTests(unittest.TestCase):
    def test_extra_object_lifecycle_and_removal(self):
        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            session = MCRecSession(session_dir)
            frame = session.load_frame(0)
            path = os.path.join(tmp, "overlay.zajx_mocap_annotation.json")
            project = OverlayProject(path)
            extra_id = project.add_extra(
                KIND_OBJECT, 0, 0, [5.0, 6.0, 20.0, 24.0],
                label=2, label_name="bag", score=None, source="locateanything",
            )
            self.assertTrue(project.is_extra(extra_id))
            items = items_for_camera(frame, 0, project)
            extra = next(it for it in items if it.id == extra_id)
            self.assertEqual(extra.title, "object bag #1")
            self.assertEqual(extra.class_name, "bag")
            self.assertIsNone(extra.score)
            self.assertEqual(extra.source, "locateanything")
            self.assertTrue(extra.is_extra)
            self.assertEqual(extra.bbox, [5.0, 6.0, 20.0, 24.0])

            project.apply_status(extra_id, STATUS_CONFIRMED)
            self.assertEqual(project.get_status(extra_id), STATUS_CONFIRMED)
            project.apply_status(extra_id, STATUS_PENDING)
            self.assertIn(extra_id, project.extras)  # extras survive reset via prune
            project.apply_geometry(extra_id, extra.raw_bbox, None, [7.0, 8.0, 22.0, 26.0], None, raw_has_keypoints=False)
            self.assertTrue(project.extras[extra_id]["edited"])
            items = items_for_camera(frame, 0, project)
            self.assertEqual(next(it for it in items if it.id == extra_id).bbox, [7.0, 8.0, 22.0, 26.0])

            project.apply_status(extra_id, STATUS_CONFIRMED)
            other_extra = project.add_extra(KIND_OBJECT, 0, 0, [30.0, 30.0, 40.0, 40.0], label=0, source="locateanything")
            removed = project.remove_extras(0, 0, source="locateanything")
            self.assertEqual(removed, 1)
            self.assertIn(extra_id, project.extras)
            self.assertNotIn(other_extra, project.extras)
            project.save()

            reloaded = OverlayProject(path)
            self.assertIn(extra_id, reloaded.extras)
            self.assertEqual(reloaded.get_status(extra_id), STATUS_CONFIRMED)
            items = items_for_camera(frame, 0, reloaded)
            self.assertTrue(any(it.id == extra_id and it.status == STATUS_CONFIRMED for it in items))

    def test_class_name_override_and_global_person_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            session = MCRecSession(session_dir)
            frame0 = session.load_frame(0)
            frame1 = session.load_frame(1)
            path = os.path.join(tmp, "overlay.zajx_mocap_annotation.json")
            project = OverlayProject(path)
            raw_obj_id = "obj:0:0:3:0"

            project.apply_class_name(raw_obj_id, "box")
            self.assertEqual(project.get_status(raw_obj_id), STATUS_PENDING)
            raw_obj = next(it for it in items_for_camera(frame0, 0, project) if it.id == raw_obj_id)
            self.assertEqual(raw_obj.class_name, "box")
            self.assertEqual(raw_obj.title, "object box #3")
            self.assertEqual(raw_obj.raw_label, 0)
            project.save()
            reloaded = OverlayProject(path)
            self.assertEqual(reloaded.get_entry(raw_obj_id)["label_name"], "box")
            reloaded.reset_item(raw_obj_id)
            self.assertNotIn(raw_obj_id, reloaded.items)
            raw_again = next(it for it in items_for_camera(frame0, 0, reloaded) if it.id == raw_obj_id)
            self.assertEqual(raw_again.title, "object 0 #3")

            extra_id = project.add_extra(KIND_OBJECT, 0, 0, [2.0, 2.0, 9.0, 9.0], label=0, label_name="cone", source="manual")
            project.apply_class_name(extra_id, "traffic cone")
            extra = next(it for it in items_for_camera(frame0, 0, project) if it.id == extra_id)
            self.assertEqual(extra.class_name, "traffic cone")
            self.assertEqual(extra.title, "object traffic cone #1")

            # MCIS 3D camera_links maps both cameras' 2D person ids to global person 17.
            cam0_items = items_for_camera(frame1, 0, project)
            cam1_items = items_for_camera(frame1, 1, project)
            sk0 = next(it for it in cam0_items if it.kind == KIND_SKELETON)
            sk1 = next(it for it in cam1_items if it.kind == KIND_SKELETON)
            self.assertEqual(sk0.global_person_id, 17)
            self.assertEqual(sk1.global_person_id, 17)

    def test_source_object_raw_label_name_is_used_until_overridden(self):
        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            obj_path = os.path.join(session_dir, "object", "frame_000000.json")
            with open(obj_path, "r", encoding="utf-8") as f:
                obj = json.load(f)
            obj["objects_2d"][0]["detections"][0]["label_name"] = "lantern"
            with open(obj_path, "w", encoding="utf-8") as f:
                json.dump(obj, f)

            session = MCRecSession(session_dir)
            frame0 = session.load_frame(0)
            raw_id = "obj:0:0:3:0"
            bare = next(it for it in items_for_camera(frame0, 0, None) if it.id == raw_id)
            self.assertEqual(bare.class_name, "lantern")
            self.assertEqual(bare.title, "object lantern #3")

            project = OverlayProject(os.path.join(tmp, "overlay.zajx_mocap_annotation.json"))
            project.apply_class_name(raw_id, "box")
            overridden = next(it for it in items_for_camera(frame0, 0, project) if it.id == raw_id)
            self.assertEqual(overridden.class_name, "box")
            self.assertEqual(overridden.title, "object box #3")


class YoloExportTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self.session_dir = make_recording(self.root, write_images=True)
        self.session = MCRecSession(self.session_dir)
        self.project = OverlayProject(os.path.join(self.root, "overlay.zajx_mocap_annotation.json"))
        self.schemas = load_schemas(user_dir="")
        self.coco17 = self.schemas["coco17"]

    def tearDown(self):
        self._tmp.cleanup()

    def _out(self, name: str) -> str:
        return os.path.join(self.root, name)

    def test_detect_export_uses_confirmed_objects_and_edited_bbox(self):
        obs_id = "obj:0:0:3:0"
        self.project.apply_geometry(obs_id, [6.0, 8.0, 22.0, 26.0], None, [8.0, 10.0, 24.0, 28.0], None, raw_has_keypoints=False)
        self.project.apply_status(obs_id, STATUS_CONFIRMED)
        self.project.apply_status("sk:0:0:7:0", STATUS_REJECTED)

        out_dir = self._out("out_detect")
        result = export_yolo_dataset(self.session, self.project, out_dir, "detect", schema=self.coco17)

        self.assertEqual(result.task, "detect")
        self.assertEqual((result.train_images, result.val_images), (1, 0))
        self.assertEqual(result.instances, 1)
        self.assertEqual(result.class_names, ["class_0"])
        self.assertEqual(result.label_map, {"class_0": 0})
        self.assertIsNone(result.kpt_shape)
        self.assertEqual(result.yaml_path, os.path.join(out_dir, "data.yaml"))
        label_path = os.path.join(out_dir, "labels", "train", "frame_000000_cam0.txt")
        with open(label_path, encoding="utf-8") as f:
            self.assertEqual(f.read().strip(), "0 0.250000 0.395833 0.250000 0.375000")
        self.assertTrue(os.path.isfile(os.path.join(out_dir, "images", "train", "frame_000000_cam0.png")))
        with open(os.path.join(out_dir, "images", "train", "frame_000000_cam0.png"), "rb") as src, open(
            os.path.join(self.session_dir, "cam_0", "000000.png"), "rb"
        ) as orig:
            self.assertEqual(src.read(), orig.read())
        self.assertEqual(os.listdir(os.path.join(out_dir, "images", "val")), [])
        with open(result.yaml_path, encoding="utf-8") as f:
            yaml_text = f.read()
        self.assertIn("train:", yaml_text)
        self.assertIn("images/train", yaml_text)
        self.assertIn("nc: 1", yaml_text)
        self.assertIn("0: class_0", yaml_text)
        self.assertNotIn("kpt_shape", yaml_text)

    def test_pose_export_coco17_split_labels_and_visibility(self):
        # Raw low-confidence keypoint 0 (0.2) must export with visibility 1.
        sk_path = os.path.join(self.session_dir, "skeleton", "frame_000000.json")
        with open(sk_path, encoding="utf-8") as f:
            sk_data = json.load(f)
        sk_data["poses_2d"][0]["detections"][0]["keypoints"][0]["c"] = 0.2
        _dump(sk_path, sk_data)
        self.session = MCRecSession(self.session_dir)
        self.project.apply_status("sk:0:0:7:0", STATUS_CONFIRMED)
        self.project.apply_status("sk:1:0:15:0", STATUS_CONFIRMED)
        self.project.apply_status("sk:1:1:3:0", STATUS_CONFIRMED)
        self.project.apply_status("obj:0:0:3:0", STATUS_PENDING)

        out_dir = self._out("out_pose")
        result = export_yolo_dataset(self.session, self.project, out_dir, "pose", schema=self.coco17, val_ratio=0.2)

        self.assertEqual(result.task, "pose")
        self.assertEqual((result.train_images, result.val_images), (1, 2))
        self.assertEqual(result.instances, 3)
        self.assertEqual(result.kpt_shape, [17, 3])
        self.assertEqual(result.val_frames, 1)
        self.assertEqual(result.class_names, ["person"])
        # Frame 1 has two cameras and both stay in val; frame 0 is train.
        val_labels = sorted(os.listdir(os.path.join(out_dir, "labels", "val")))
        self.assertEqual(val_labels, ["frame_000001_cam0.txt", "frame_000001_cam1.txt"])
        self.assertEqual(os.listdir(os.path.join(out_dir, "labels", "train")), ["frame_000000_cam0.txt"])

        with open(os.path.join(out_dir, "labels", "train", "frame_000000_cam0.txt"), encoding="utf-8") as f:
            tokens = f.read().strip().split()
        self.assertEqual(len(tokens), 5 + 17 * 3)
        self.assertEqual(tokens[0], "0")
        self.assertEqual(tokens[1:5], ["0.390625", "0.500000", "0.468750", "0.666667"])
        self.assertEqual(tokens[5:8], ["0.234375", "0.250000", "1"])
        self.assertEqual(tokens[8:11], ["0.250000", "0.260417", "2"])
        with open(os.path.join(out_dir, "labels", "val", "frame_000001_cam1.txt"), encoding="utf-8") as f:
            self.assertEqual(len(f.read().strip().split()), 5 + 17 * 3)

        with open(result.yaml_path, encoding="utf-8") as f:
            yaml_text = f.read()
        self.assertTrue(result.yaml_path.endswith("data-pose.yaml"))
        self.assertIn("train:", yaml_text)
        self.assertIn("images/val", yaml_text)
        self.assertIn("nc: 1", yaml_text)
        self.assertIn("0: person", yaml_text)
        self.assertIn("kpt_shape: [17, 3]", yaml_text)
        self.assertIn("flip_idx:", yaml_text)

    def test_detection_class_mapping_is_sorted_and_contiguous(self):
        object_path = os.path.join(self.session_dir, "object", "frame_000000.json")
        with open(object_path, encoding="utf-8") as f:
            data = json.load(f)
        data["objects_2d"][0]["detections"].append(_object_detection(track_id=9, label=2, confidence=0.7))
        _dump(object_path, data)
        session = MCRecSession(self.session_dir)

        self.project.apply_status("obj:0:0:3:0", STATUS_CONFIRMED)  # raw label 0, first in file
        self.project.apply_status("obj:0:0:9:1", STATUS_CONFIRMED)  # raw label 2, second in file
        out_dir = self._out("out_classes")
        result = export_yolo_dataset(session, self.project, out_dir, "detect", schema=self.coco17, val_ratio=0.0)

        self.assertEqual(result.label_map, {"class_0": 0, "class_2": 1})
        self.assertEqual(result.class_names, ["class_0", "class_2"])
        with open(os.path.join(out_dir, "labels", "train", "frame_000000_cam0.txt"), encoding="utf-8") as f:
            lines = [line.split() for line in f.read().strip().splitlines()]
        self.assertEqual([line[0] for line in lines], ["0", "1"])
        with open(result.yaml_path, encoding="utf-8") as f:
            yaml_text = f.read()
        self.assertIn("nc: 2", yaml_text)
        self.assertIn("0: class_0", yaml_text)
        self.assertIn("1: class_2", yaml_text)

    def test_pose_export_custom_schema_and_extra_joint(self):
        custom = parse_schema(
            {
                "id": "coco17_plus2",
                "name": "COCO-17 + 2",
                "keypoints": [{"name": f"j{i}"} for i in range(19)],
                "edges": [[0, 1], [17, 18]],
            }
        )
        obs_id = "sk:0:0:7:0"
        raw_bbox = [10.0, 8.0, 40.0, 40.0]
        raw_kps = [[15.0 + i, 12.0 + i * 0.5, 0.8] for i in range(17)]
        edited = pad_keypoints(raw_kps, 19)
        edited[17] = [32.0, 24.0, 1.0]
        self.project.apply_geometry(obs_id, raw_bbox, pad_keypoints(raw_kps, 19), raw_bbox, edited)
        self.project.apply_status(obs_id, STATUS_CONFIRMED)

        out_dir = self._out("out_custom_pose")
        result = export_yolo_dataset(self.session, self.project, out_dir, "pose", schema=custom, val_ratio=0.0)
        self.assertEqual(result.kpt_shape, [19, 3])
        self.assertEqual((result.train_images, result.val_images), (1, 0))
        with open(os.path.join(out_dir, "labels", "train", "frame_000000_cam0.txt"), encoding="utf-8") as f:
            tokens = f.read().strip().split()
        self.assertEqual(len(tokens), 5 + 19 * 3)
        self.assertEqual(tokens[5 + 17 * 3: 5 + 18 * 3], ["0.500000", "0.500000", "2"])
        self.assertEqual(tokens[5 + 18 * 3: 5 + 19 * 3], ["0.000000", "0.000000", "0"])
        with open(result.yaml_path, encoding="utf-8") as f:
            yaml_text = f.read()
        self.assertIn("kpt_shape: [19, 3]", yaml_text)
        self.assertNotIn("flip_idx", yaml_text)

    def test_only_confirmed_targets_are_exported(self):
        # Nothing confirmed yet -> error and no output directory created.
        pending_out = self._out("out_pending")
        with self.assertRaises(ExportError):
            export_yolo_dataset(self.session, self.project, pending_out, "pose", schema=self.coco17)
        self.assertFalse(os.path.exists(pending_out))

        self.project.apply_status("obj:0:0:3:0", STATUS_REJECTED)
        self.project.apply_status("sk:0:0:7:0", STATUS_CONFIRMED)
        self.project.apply_status("sk:1:0:15:0", STATUS_REJECTED)
        out_dir = self._out("out_confirmed_only")
        result = export_yolo_dataset(self.session, self.project, out_dir, "pose", schema=self.coco17, val_ratio=0.2)
        self.assertEqual((result.train_images, result.val_images), (1, 0))
        self.assertEqual(result.instances, 1)
        # Detection export has no confirmed objects.
        with self.assertRaises(ExportError):
            export_yolo_dataset(self.session, self.project, self._out("out_no_objects"), "detect", schema=self.coco17)

    def test_overwrite_protection_and_known_file_cleanup(self):
        self.project.apply_status("obj:0:0:3:0", STATUS_CONFIRMED)
        out_dir = self._out("out_overwrite")
        export_yolo_dataset(self.session, self.project, out_dir, "detect", schema=self.coco17)

        with open(os.path.join(out_dir, "notes.txt"), "w", encoding="utf-8") as f:
            f.write("keep me")
        with self.assertRaises(ExportError):
            export_yolo_dataset(self.session, self.project, out_dir, "detect", schema=self.coco17, overwrite=True)
        self.assertTrue(os.path.isfile(os.path.join(out_dir, "notes.txt")))
        self.assertTrue(os.path.isfile(os.path.join(out_dir, "images", "train", "frame_000000_cam0.png")))
        with self.assertRaises(ExportError):
            export_yolo_dataset(self.session, self.project, out_dir, "detect", schema=self.coco17, overwrite=False)

        os.remove(os.path.join(out_dir, "notes.txt"))
        stale = os.path.join(out_dir, "images", "train", "stale.png")
        with open(stale, "wb") as f:
            f.write(b"stale")
        result = export_yolo_dataset(self.session, self.project, out_dir, "detect", schema=self.coco17, overwrite=True)
        self.assertEqual(result.train_images, 1)
        self.assertFalse(os.path.exists(stale))

    def test_detect_export_includes_confirmed_extras_with_class_names(self):
        self.project.apply_status("obj:0:0:3:0", STATUS_CONFIRMED)
        extra_id = self.project.add_extra(
            KIND_OBJECT, 0, 0, [10.0, 10.0, 30.0, 30.0],
            label=2, label_name="bag", score=None, source="locateanything",
        )
        self.project.apply_status(extra_id, STATUS_CONFIRMED)
        self.project.add_extra(
            KIND_OBJECT, 0, 0, [40.0, 40.0, 50.0, 48.0],
            label=1, label_name="box", score=None, source="locateanything",
        )
        out_dir = self._out("out_extra")
        result = export_yolo_dataset(self.session, self.project, out_dir, "detect", schema=self.coco17, val_ratio=0.0)
        self.assertEqual(result.label_map, {"bag": 0, "class_0": 1})
        self.assertEqual(result.class_names, ["bag", "class_0"])
        self.assertEqual(result.instances, 2)
        with open(os.path.join(out_dir, "labels", "train", "frame_000000_cam0.txt"), encoding="utf-8") as f:
            lines = [line.split() for line in f.read().strip().splitlines()]
        # Raw object comes first in items_for_camera (class_0 -> 1), then the bag extra (0).
        self.assertEqual([line[0] for line in lines], ["1", "0"])
        with open(result.yaml_path, encoding="utf-8") as f:
            yaml_text = f.read()
        self.assertIn("0: bag", yaml_text)
        self.assertIn("1: class_0", yaml_text)
        self.assertNotIn("box", yaml_text)

    def test_detection_export_merges_by_class_name_and_quotes_unsafe_names(self):
        raw_id = "obj:0:0:3:0"
        self.project.apply_class_name(raw_id, "box")
        self.project.apply_status(raw_id, STATUS_CONFIRMED)
        extra1 = self.project.add_extra(KIND_OBJECT, 0, 0, [10.0, 12.0, 24.0, 26.0], label=7, label_name="box", score=0.8, source="yolo_detect")
        extra2 = self.project.add_extra(KIND_OBJECT, 0, 0, [28.0, 30.0, 44.0, 46.0], label=0, label_name="red: box", score=None, source="manual")
        self.project.apply_status(extra1, STATUS_CONFIRMED)
        self.project.apply_status(extra2, STATUS_CONFIRMED)

        out_dir = self._out("out_merged_classes")
        result = export_yolo_dataset(self.session, self.project, out_dir, "detect", schema=self.coco17, val_ratio=0.0)
        self.assertEqual(result.class_names, ["box", "red: box"])
        self.assertEqual(result.label_map, {"box": 0, "red: box": 1})
        self.assertEqual(result.instances, 3)
        with open(os.path.join(out_dir, "labels", "train", "frame_000000_cam0.txt"), encoding="utf-8") as f:
            class_indices = [line.split()[0] for line in f.read().strip().splitlines()]
        self.assertEqual(class_indices, ["0", "0", "1"])
        with open(result.yaml_path, encoding="utf-8") as f:
            yaml_text = f.read()
        self.assertIn("0: box", yaml_text)
        self.assertIn('1: "red: box"', yaml_text)

    def test_export_registry_records_recent_datasets(self):
        from zajx_mocap_annotation.mcrec.export_registry import load_export_registry, recent_exports, record_export

        self.project.apply_status("obj:0:0:3:0", STATUS_CONFIRMED)
        out_dir = self._out("out_registry")
        result = export_yolo_dataset(self.session, self.project, out_dir, "detect", schema=self.coco17, val_ratio=0.0)
        register_path = os.path.join(self.root, "mcrec_exports.json")
        returned = record_export(result, "MCRec_test", "coco17", path=register_path)
        self.assertEqual(returned, register_path)
        loaded = load_export_registry(register_path)
        entry = loaded["exports"]["detect"]
        self.assertEqual(entry["dataset_dir"], out_dir)
        self.assertEqual(entry["yaml_path"], result.yaml_path)
        self.assertEqual(entry["class_names"], ["class_0"])
        self.assertEqual(entry["session"], "MCRec_test")
        self.assertEqual(entry["schema_id"], "coco17")
        recent = recent_exports(register_path)
        self.assertEqual(len(recent), 1)
        # Missing datasets are filtered out of recent exports.
        os.remove(result.yaml_path)
        self.assertEqual(recent_exports(register_path), [])

    def test_missing_image_is_counted(self):
        self.project.apply_status("sk:0:0:7:0", STATUS_CONFIRMED)
        self.project.apply_status("sk:1:0:15:0", STATUS_CONFIRMED)
        os.remove(os.path.join(self.session_dir, "cam_0", "000000.png"))
        session = MCRecSession(self.session_dir)
        result = export_yolo_dataset(session, self.project, self._out("out_missing_img"), "pose", schema=self.coco17, val_ratio=0.2)
        self.assertEqual(result.missing_images, 1)
        self.assertEqual(result.instances, 1)
        # Only frame 1 remains exportable, so it cannot form a temporal val split.
        self.assertEqual((result.train_images, result.val_images), (1, 0))


def _qt_available() -> bool:
    try:
        import PySide6  # noqa: F401
        return True
    except Exception:
        return False


@unittest.skipUnless(_qt_available(), "PySide6 not installed in this interpreter")
class ReviewWindowSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_unified_model_config_dialog_local_weights_and_hidden_env(self):
        from zajx_mocap_annotation.mcrec.providers.model_config import ModelSettings
        from zajx_mocap_annotation.mcrec.runtime_dialog import ModelConfigDialog
        from zajx_mocap_annotation.mcrec.runtime_manager import RuntimeManager

        with tempfile.TemporaryDirectory() as tmp:
            local_sapiens = os.path.join(tmp, "local_sapiens.safetensors")
            local_detect = os.path.join(tmp, "detect_best.pt")
            local_pose = os.path.join(tmp, "pose_best.pt")
            local_locate_dir = os.path.join(tmp, "LocateLocal")
            for path in (local_sapiens, local_detect, local_pose):
                with open(path, "wb") as f:
                    f.write(b"weights")
            os.makedirs(local_locate_dir, exist_ok=True)
            manager = RuntimeManager(data_dir=os.path.join(tmp, "data"), revision="master")
            settings = ModelSettings(
                sapiens2_checkpoint="",
                sapiens2_python="",
                locateanything_model_dir="",
                locateanything_python="",
                yolo_python="",
                yolo_detect_weights="",
                yolo_pose_weights="",
                yolo_conf=0.15,
                device="cuda:1",
                config_path=os.path.join(tmp, "mcrec_models.json"),
            )
            saved = []
            dialog = ModelConfigDialog(
                manager,
                settings,
                lambda s: saved.append((s.sapiens2_checkpoint, s.locateanything_model_dir, s.yolo_detect_weights, s.yolo_pose_weights)),
            )
            try:
                # Environment fields are gone; no Python path controls are exposed.
                self.assertEqual(dialog.windowTitle(), "模型配置")
                self.assertFalse(hasattr(dialog, "edit_sapiens_python"))
                self.assertFalse(hasattr(dialog, "edit_locate_python"))
                self.assertFalse(hasattr(dialog, "edit_yolo_python"))
                self.assertEqual(dialog.edit_device.text(), "cuda:1")
                self.assertAlmostEqual(dialog.edit_yolo_conf.value(), 0.15)
                self.assertEqual(set(dialog._bundle_widgets), {"sapiens2-pose-1b", "locateanything3b", "yolo11s-detect", "yolo11s-pose"})
                for widgets in dialog._bundle_widgets.values():
                    self.assertTrue(widgets["local_edit"].isReadOnly())
                    self.assertEqual(widgets["status"].text(), "状态：未安装")

                dialog._set_local_weight("sapiens2-pose-1b", local_sapiens)
                dialog._set_local_weight("locateanything3b", local_locate_dir)
                dialog._set_local_weight("yolo11s-detect", local_detect)
                dialog._set_local_weight("yolo11s-pose", local_pose)
                self.assertEqual(settings.sapiens2_checkpoint, local_sapiens)
                self.assertEqual(settings.locateanything_model_dir, local_locate_dir)
                self.assertEqual(settings.yolo_detect_weights, local_detect)
                self.assertEqual(settings.yolo_pose_weights, local_pose)
                self.assertTrue(saved)
                self.assertIn("本地权重", dialog._bundle_widgets["sapiens2-pose-1b"]["status"].text())
                self.assertEqual(dialog._bundle_widgets["yolo11s-pose"]["local_edit"].text(), local_pose)

                # Before the shared runtime is installed, local weights are saved but
                # Python stays unset (no environment UI needed).
                self.assertEqual(settings.sapiens2_python, "")
                self.assertEqual(settings.locateanything_python, "")
                self.assertEqual(settings.yolo_python, "")
                base_marker = os.path.join(manager.runtime_root, ".zajx_mocap_annotation_runtime.json")
                os.makedirs(manager.runtime_root, exist_ok=True)
                with open(manager.base_python, "w", encoding="utf-8") as f:
                    f.write("fake")
                with open(base_marker, "w", encoding="utf-8") as f:
                    f.write("{}")
                dialog.edit_device.setText("cpu")
                dialog.edit_yolo_conf.setValue(0.35)
                dialog._finalize_settings()
                self.assertEqual(settings.device, "cpu")
                self.assertAlmostEqual(settings.yolo_conf, 0.35)
                self.assertEqual(settings.sapiens2_python, manager.base_python)
                self.assertEqual(settings.locateanything_python, manager.base_python)
                self.assertEqual(settings.yolo_python, manager.base_python)

                # Clearing a local weight without an installed bundle removes it.
                dialog._clear_local_weight("sapiens2-pose-1b")
                self.assertEqual(settings.sapiens2_checkpoint, "")
                self.assertEqual(settings.sapiens2_python, "")
                self.assertEqual(dialog._bundle_widgets["sapiens2-pose-1b"]["local_edit"].text(), "")
                self.assertEqual(settings.locateanything_model_dir, local_locate_dir)
            finally:
                dialog.deleteLater()

    def test_model_config_dialog_vlm_settings_and_encrypted_key(self):
        if os.name != "nt":
            self.skipTest("Windows DPAPI required")
        from zajx_mocap_annotation.mcrec.providers.model_config import (
            ModelSettings,
            load_model_settings,
            save_model_settings,
        )
        from zajx_mocap_annotation.mcrec.runtime_dialog import ModelConfigDialog
        from zajx_mocap_annotation.mcrec.runtime_manager import RuntimeManager

        with tempfile.TemporaryDirectory() as tmp:
            config_path = os.path.join(tmp, "mcrec_models.json")
            manager = RuntimeManager(data_dir=os.path.join(tmp, "data"), revision="master")
            settings = ModelSettings(
                sapiens2_checkpoint="",
                locateanything_model_dir="",
                config_path=config_path,
            )
            dialog = ModelConfigDialog(manager, settings, lambda s: save_model_settings(s))
            try:
                self.assertEqual(dialog.lbl_vlm_key_state.text(), "未设置")
                self.assertFalse(dialog.btn_vlm_key_clear.isEnabled())
                from PySide6.QtWidgets import QLineEdit

                self.assertEqual(dialog.edit_vlm_api_key.echoMode(), QLineEdit.EchoMode.Password)
                dialog.edit_vlm_base_url.setText("http://192.168.1.50:8000/v1")
                dialog.edit_vlm_model.setText("qwen4-vl")
                dialog.edit_vlm_api_key.setText("sk-vlm-dialog-secret")
                dialog.spin_vlm_concurrency.setValue(6)
                dialog.spin_vlm_timeout.setValue(90)
                dialog._finalize_settings()
                self.assertEqual(settings.vlm_base_url, "http://192.168.1.50:8000/v1")
                self.assertEqual(settings.vlm_model, "qwen4-vl")
                self.assertEqual(settings.vlm_concurrency, 6)
                self.assertEqual(settings.vlm_timeout, 90.0)
                self.assertEqual(settings.vlm_api_key, "sk-vlm-dialog-secret")
                self.assertEqual(dialog.edit_vlm_api_key.text(), "")
                self.assertEqual(dialog.lbl_vlm_key_state.text(), "已保存（加密）")
                self.assertTrue(dialog.btn_vlm_key_clear.isEnabled())
                with open(config_path, encoding="utf-8") as f:
                    raw = f.read()
                self.assertNotIn("sk-vlm-dialog-secret", raw)
                self.assertTrue(json.loads(raw)["vlm_api_key_enc"].startswith("dpapi:"))
                self.assertEqual(load_model_settings(config_path).vlm_api_key, "sk-vlm-dialog-secret")

                dialog._clear_vlm_api_key()
                self.assertEqual(settings.vlm_api_key, "")
                self.assertEqual(dialog.lbl_vlm_key_state.text(), "未设置")
                self.assertEqual(load_model_settings(config_path).vlm_api_key, "")
                self.assertEqual(load_model_settings(config_path).vlm_model, "qwen4-vl")
            finally:
                dialog.deleteLater()

    def test_branding_assets_available(self):
        from zajx_mocap_annotation.mcrec.branding import app_icon, logo_pixmap, logo_path

        self.assertTrue(os.path.isfile(logo_path(compact=True)))
        self.assertFalse(app_icon().isNull())
        pixmap = logo_pixmap(24)
        self.assertFalse(pixmap.isNull())
        self.assertLessEqual(max(pixmap.width(), pixmap.height()), 24)

    def test_model_config_rtm_cards_local_weights_and_hidden_env(self):
        from zajx_mocap_annotation.mcrec.providers.model_config import ModelSettings
        from zajx_mocap_annotation.mcrec.runtime_dialog import ModelConfigDialog
        from zajx_mocap_annotation.mcrec.runtime_manager import RuntimeManager

        with tempfile.TemporaryDirectory() as tmp:
            manager = RuntimeManager(data_dir=os.path.join(tmp, "data"), revision="master")
            settings = ModelSettings(sapiens2_checkpoint="", locateanything_model_dir="")
            dialog = ModelConfigDialog(manager, settings)
            try:
                self.assertEqual(set(dialog._rtm_widgets), {"rtmo", "rtmpose", "rtmw"})
                self.assertEqual(dialog._rtm_widgets["rtmo"]["combo"].count(), 3)
                self.assertEqual(dialog._rtm_widgets["rtmpose"]["combo"].count(), 6)
                self.assertEqual(dialog._rtm_widgets["rtmw"]["combo"].count(), 4)
                combo = dialog._rtm_widgets["rtmpose"]["combo"]
                combo.setCurrentIndex(combo.findData("rtmpose-m"))
                self.assertEqual(dialog._selected_rtm_bundle("rtmpose"), "rtmpose-m")
                local_onnx = os.path.join(tmp, "local_rtmo.onnx")
                with open(local_onnx, "wb") as f:
                    f.write(b"onnx")
                dialog._set_local_weight("rtmo-s", local_onnx)
                self.assertEqual(settings.rtmo_model_path, local_onnx)
                self.assertEqual(dialog._rtm_widgets["rtmo"]["local_edit"].text(), local_onnx)
                self.assertTrue(dialog.btn_close.isEnabled())
                dialog._clear_local_weight("rtmo-s")
                self.assertEqual(settings.rtmo_model_path, "")
                self.assertEqual(dialog._rtm_widgets["rtmo"]["local_edit"].text(), "")
            finally:
                dialog.deleteLater()

    def test_model_config_dialog_closes_while_background_install_continues(self):
        from zajx_mocap_annotation.mcrec.providers.model_config import ModelSettings
        from zajx_mocap_annotation.mcrec.runtime_dialog import ModelConfigDialog
        from zajx_mocap_annotation.mcrec.runtime_manager import RuntimeCancelled
        from zajx_mocap_annotation.mcrec.runtime_tasks import RuntimeTaskController

        class SlowManager:
            def __init__(self):
                self.base = False

            def status(self):
                return {
                    "base": {"installed": self.base, "dir": "", "python": "", "runtime_id": "fake"},
                    "bundles": {},
                }

            def custom_weight(self, bundle_id, settings):
                return ""

            def addon_installed(self, addon_id="rtm"):
                return True

            def base_installed(self):
                return self.base

            def bundle_installed(self, bundle_id):
                return False

            def installed_info(self, bundle_id):
                return None

            def apply_installed_to_settings(self, settings):
                if self.base and settings.yolo_python != "fake-base-python":
                    settings.yolo_python = "fake-base-python"
                    return True
                return False

            def ensure_base_runtime(self, progress_cb=None, cancel_check=None):
                for index in range(1, 6):
                    if cancel_check and cancel_check():
                        raise RuntimeCancelled("已取消")
                    time.sleep(0.03)
                    if progress_cb:
                        progress_cb(index, 5, f"下载 fake {index}/5")
                self.base = True
                return "fake-base-python"

        manager = SlowManager()
        settings = ModelSettings(sapiens2_checkpoint="", locateanything_model_dir="", yolo_python="")
        saved = []
        controller = RuntimeTaskController(manager, lambda: settings, lambda s: saved.append(s.yolo_python))
        dialog = ModelConfigDialog(manager, settings, lambda s: saved.append(s.yolo_python), controller=controller)
        try:
            dialog._start_task("install_base", title="共享运行环境")
            self.assertTrue(controller.is_busy())
            self.assertTrue(dialog.btn_close.isEnabled())  # closing must be allowed during background task
            self.assertTrue(dialog.btn_cancel_task.isEnabled())
            dialog.reject()  # closes immediately; download keeps running in controller
            self.assertTrue(controller.is_busy())
            deadline = time.time() + 5.0
            while controller.is_busy() and time.time() < deadline:
                self.app.processEvents()
                time.sleep(0.01)
            for _ in range(20):
                self.app.processEvents()
                if not controller.is_busy():
                    break
                time.sleep(0.01)
            self.assertFalse(controller.is_busy())
            self.assertTrue(manager.base)
            self.assertEqual(settings.yolo_python, "fake-base-python")
            self.assertTrue(saved)
            reopened = ModelConfigDialog(manager, settings, None, controller=controller)
            try:
                self.assertIn("已安装", reopened.lbl_base_status.text())
                self.assertFalse(reopened.btn_cancel_task.isEnabled())
                self.assertTrue(reopened.btn_close.isEnabled())
            finally:
                reopened.deleteLater()
        finally:
            controller.wait_for_stop(2000)
            dialog.deleteLater()

    def test_source_colors_swatches_visibility_and_gpu_helpers(self):
        from unittest import mock

        from zajx_mocap_annotation.mcrec.gpu import check_vram_before_load
        from zajx_mocap_annotation.mcrec.providers.model_config import ModelSettings
        from zajx_mocap_annotation.mcrec.providers.process_client import ModelService
        from zajx_mocap_annotation.mcrec.sources import SOURCE_META, SOURCE_ORDER, source_color_hex, source_label

        colors = {source_color_hex(key, "skeleton") for key in SOURCE_ORDER}
        self.assertGreaterEqual(len(colors), 7)
        self.assertNotEqual(source_color_hex("mcrec"), source_color_hex("sapiens2"))
        self.assertNotEqual(source_color_hex("mcrec", "object"), source_color_hex("locateanything", "object"))
        self.assertEqual(source_label("sapiens2"), "Sapiens2")
        self.assertIn("rtmo", SOURCE_META)

        with mock.patch("zajx_mocap_annotation.mcrec.gpu.query_free_vram_mb", return_value=1024):
            warning = check_vram_before_load("cuda:0", "sapiens2")
            self.assertIn("显存", warning)
            self.assertIn("RTM", warning)
        with mock.patch("zajx_mocap_annotation.mcrec.gpu.query_free_vram_mb", return_value=12288):
            self.assertEqual(check_vram_before_load("cuda:0", "sapiens2"), "")
        with mock.patch("zajx_mocap_annotation.mcrec.gpu.query_free_vram_mb", return_value=100):
            self.assertEqual(check_vram_before_load("cpu", "sapiens2"), "")
            self.assertIn("RTMO", check_vram_before_load("cuda:0", "rtmo"))
            from zajx_mocap_annotation.mcrec.gpu import check_vram_for_providers

            self.assertIn("RTMO", check_vram_for_providers("cuda:0", ["rtmo", "rtmpose"]))
        with mock.patch("zajx_mocap_annotation.mcrec.gpu.query_free_vram_mb", return_value=8192):
            from zajx_mocap_annotation.mcrec.gpu import check_vram_for_providers

            self.assertEqual(check_vram_for_providers("cuda:0", ["rtmo", "rtmpose", "rtmw"]), "")

        with tempfile.TemporaryDirectory() as tmp:
            fake_python = os.path.join(tmp, "python.exe")
            fake_model = os.path.join(tmp, "rtmo-s.onnx")
            for path in (fake_python, fake_model):
                with open(path, "wb") as f:
                    f.write(b"x")
            settings = ModelSettings(
                rtm_python=fake_python,
                rtmo_model_path=fake_model,
                rtmpose_model_path=fake_model,
                device="cuda:0",
            )
            service = ModelService(lambda: settings)
            program, args, _env = service._default_launch("rtmo")
            self.assertEqual(program, fake_python)
            self.assertIn("--provider", args)
            self.assertIn("rtmo", args)
            self.assertIn("--device", args)
            self.assertIn("cuda:0", args)
            self.assertIn(fake_model, args)
            settings.device = "cpu"
            _p, args_cpu, _e = service._default_launch("rtmpose")
            self.assertIn("cpu", args_cpu)
            self.assertEqual(service._provider_label("rtmpose"), "RTMPose")

    def test_locate_query_dialog_suggestions_and_sync(self):
        from zajx_mocap_annotation.mcrec.locate_dialog import LocateAnythingDialog, parse_query_categories

        self.assertEqual(parse_query_categories("person</c>box, bag\nperson; cup"), ["person", "box", "bag", "cup"])
        dialog = LocateAnythingDialog("person</c>box")
        try:
            checks = dialog._suggestion_checks
            self.assertTrue(checks["person"].isChecked())
            self.assertTrue(checks["box"].isChecked())
            self.assertFalse(checks["bottle"].isChecked())
            checks["bottle"].setChecked(True)
            self.assertIn("bottle", dialog.categories())
            checks["person"].setChecked(False)
            self.assertNotIn("person", dialog.categories())
            dialog.editQuery.setText("person; cone, bag")
            self.assertTrue(checks["person"].isChecked())
            self.assertFalse(checks["bottle"].isChecked())
            self.assertEqual(dialog.categories(), ["person", "cone", "bag"])
            dialog.set_categories(["chair", "person"])
            self.assertEqual(dialog.query_text(), "chair</c>person")
            self.assertTrue(checks["chair"].isChecked())
            self.assertFalse(checks["box"].isChecked())
        finally:
            dialog.deleteLater()

    def test_window_locate_dialog_integration_and_ai_groups(self):
        from unittest import mock as umock

        from PySide6.QtWidgets import QDialog, QFrame

        from zajx_mocap_annotation.mcrec.window import McrecReviewWindow

        class FakeDialog:
            instances = []

            def __init__(self, current_query="", parent=None):
                self.current_query = current_query
                FakeDialog.instances.append(self)

            def exec(self):
                return QDialog.Accepted

            def categories(self):
                return ["person", "box"]

            def deleteLater(self):
                pass

        class FakeLocateService:
            def __init__(self):
                self.calls = []
                self.stops = 0

            def request(self, provider, payload, on_ok, on_err):
                self.calls.append((provider, payload))
                on_ok({"boxes": [{"label": "person", "bbox": [5.0, 5.0, 30.0, 40.0]}]})

            def stop(self, silent=False):
                self.stops += 1

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            project_path = os.path.join(tmp, "overlay.zajx_mocap_annotation.json")
            window = McrecReviewWindow(session_dir=session_dir, project_path=project_path)
            window.show()
            self.app.processEvents()
            try:
                groups = window.findChildren(QFrame, "mcrecAiGroup")
                self.assertEqual(len(groups), 2)
                self.assertIn("姿态重标", [lbl.text() for lbl in window.findChildren(type(window.lblStatus)) if lbl.objectName() == "mcrecPoseGroupLabel"])
                self.assertIn("物体粗标", [lbl.text() for lbl in window.findChildren(type(window.lblStatus)) if lbl.objectName() == "mcrecObjectGroupLabel"])
                window.model_service.stop(silent=True)
                fake = FakeLocateService()
                window.model_service = fake
                window.chkAutoRelease.setChecked(True)
                window.editQuery.setText("person</c>box")
                FakeDialog.instances.clear()
                with umock.patch("zajx_mocap_annotation.mcrec.window.LocateAnythingDialog", FakeDialog):
                    window._open_locateanything_dialog()
                self.assertEqual(len(FakeDialog.instances), 1)
                self.assertEqual(FakeDialog.instances[0].current_query, "person</c>box")
                self.assertEqual(fake.calls[0][0], "locateanything")
                self.assertEqual(fake.calls[0][1]["categories"], ["person", "box"])
                self.assertTrue(any(entry.get("source") == "locateanything" for entry in window.project.extras.values()))
                self.assertGreaterEqual(fake.stops, 1)
            finally:
                window.close()
                window.deleteLater()
                self.app.processEvents()

    def test_model_service_echo_worker_and_provider_switch(self):
        from PySide6.QtCore import QProcessEnvironment

        from zajx_mocap_annotation.mcrec.providers.model_config import ModelSettings
        from zajx_mocap_annotation.mcrec.providers.process_client import ModelService

        def wait_until(predicate, timeout=12.0):
            deadline = time.time() + timeout
            while time.time() < deadline:
                self.app.processEvents()
                if predicate():
                    return True
                time.sleep(0.01)
            self.app.processEvents()
            return predicate()

        with tempfile.TemporaryDirectory() as tmp:
            fake_worker = os.path.join(tmp, "fake_worker.py")
            with open(fake_worker, "w", encoding="utf-8") as f:
                f.write(
                    "import json, sys\n"
                    "out = sys.stdout; sys.stdout = sys.stderr\n"
                    "def emit(obj):\n"
                    "    out.write(json.dumps(obj) + '\\n'); out.flush()\n"
                    "emit({'event': 'ready', 'info': {'load_seconds': 0.01}})\n"
                    "for line in sys.stdin:\n"
                    "    req = json.loads(line)\n"
                    "    if req.get('cmd') == 'shutdown': break\n"
                    "    emit({'id': req.get('id'), 'ok': True, 'result': {'echo': req.get('value'), 'provider': sys.argv[1]}})\n"
                )

            def launcher(provider):
                env = QProcessEnvironment.systemEnvironment()
                return sys.executable, ["-u", fake_worker, provider], env

            service = ModelService(lambda: ModelSettings(), launcher=launcher)
            results, errors = [], []
            try:
                service.request("sapiens2", {"value": 5}, lambda r: results.append(r), errors.append)
                self.assertTrue(wait_until(lambda: len(results) + len(errors) >= 1), f"errors={errors}")
                self.assertEqual(errors, [])
                self.assertEqual(results[0], {"echo": 5, "provider": "sapiens2"})

                # Switching providers must stop the old worker and still complete the new request.
                service.request("locateanything", {"value": 7}, lambda r: results.append(r), errors.append)
                self.assertTrue(wait_until(lambda: len(results) + len(errors) >= 2), f"errors={errors}")
                self.assertEqual(errors, [])
                self.assertEqual(results[1], {"echo": 7, "provider": "locateanything"})
                self.assertEqual(service.active_provider(), "locateanything")
            finally:
                service.stop(silent=True)
            self.assertIsNone(service.active_provider())

    def test_ai_prelabel_flows_with_fake_service(self):
        from zajx_mocap_annotation.mcrec.window import McrecReviewWindow

        class FakeService:
            def __init__(self):
                self.calls = []
                self.sapiens_points = None
                self.locate_boxes = []
                self.stopped = False

            def request(self, provider, payload, on_ok, on_err):
                self.calls.append((provider, payload))
                if provider == "sapiens2":
                    points = self.sapiens_points or [[20.0 + i, 10.0 + i * 0.5, 0.9] for i in range(17)]
                    on_ok(
                        {
                            "instances": [
                                {"id": inst["id"], "bbox": inst["bbox"], "keypoints": points}
                                for inst in payload["instances"]
                            ]
                        }
                    )
                else:
                    on_ok({"boxes": self.locate_boxes, "raw_response": ""})

            def stop(self, silent=False):
                self.stopped = True

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            project_path = os.path.join(tmp, "overlay.zajx_mocap_annotation.json")
            window = McrecReviewWindow(session_dir=session_dir, project_path=project_path)
            window.show()
            self.app.processEvents()
            try:
                window.model_service.stop(silent=True)
                fake = FakeService()
                window.model_service = fake
                sk_id = "sk:0:0:7:0"

                # Sapiens2 flow: pending skeleton receives source keypoints.
                window._run_sapiens2_current()
                self.assertEqual(fake.calls[-1][0], "sapiens2")
                self.assertEqual(len(fake.calls[-1][1]["instances"]), 1)
                entry = window.project.get_entry(sk_id)
                self.assertEqual(entry["status"], STATUS_PENDING)
                self.assertEqual(entry["source"], "sapiens2")
                self.assertEqual(entry["keypoints"][0], [20.0, 10.0, 0.9])
                item = window._item_by_id(sk_id)
                self.assertEqual(item.source, "sapiens2")
                self.assertEqual(item.keypoints[0], [20.0, 10.0, 0.9])
                self.assertAlmostEqual(item.score, 0.9, places=3)
                self.assertFalse(window._ai_busy)
                window.chkRawGhost.setChecked(True)
                self.assertTrue(window.canvas._show_raw_ghost)
                window.chkRawGhost.setChecked(False)
                self.assertFalse(window.canvas._show_raw_ghost)

                # Confirmed skeleton must not be overwritten by a late Sapiens2 result.
                window._select_item(sk_id)
                window._set_selected_status(STATUS_CONFIRMED, advance=False)
                before = copy.deepcopy(window.project.get_entry(sk_id)["keypoints"])
                raw_bbox = [10.0, 8.0, 40.0, 40.0]
                raw_kps = [[15.0 + i, 12.0 + i * 0.5, 0.8] for i in range(17)]
                snapshot = {sk_id: {"bbox": raw_bbox, "raw_bbox": raw_bbox, "raw_keypoints": raw_kps, "is_extra": False}}
                window._apply_sapiens2_result(
                    snapshot,
                    {"instances": [{"id": sk_id, "keypoints": [[30.0 + i, 20.0 + i, 0.9] for i in range(17)]}]},
                    0,
                    0,
                )
                self.assertEqual(window.project.get_entry(sk_id)["keypoints"], before)
                self.assertFalse(window._ai_busy)

                # Revert to the raw MCIS prelabel clears Sapiens2 geometry and status.
                window._select_item(sk_id)
                window._revert_selected()
                self.assertIsNone(window.project.get_entry(sk_id))
                reverted = window._item_by_id(sk_id)
                self.assertEqual(reverted.status, STATUS_PENDING)
                self.assertEqual(reverted.source, "mcrec")
                self.assertEqual(reverted.keypoints[0], [15.0, 12.0, 0.8])

                # LocateAnything flow: adds extra objects with class names, no confidence.
                window.editQuery.setText("person</c>box")
                fake.locate_boxes = [
                    {"label": "box", "bbox": [5.0, 5.0, 22.0, 24.0]},
                    {"label": "unknown", "bbox": [30.0, 30.0, 44.0, 44.0]},
                ]
                window._run_locateanything_current()
                self.assertEqual(fake.calls[-1][0], "locateanything")
                self.assertEqual(fake.calls[-1][1]["categories"], ["person", "box"])
                extras = [it for it in window.items if it.is_extra]
                self.assertEqual(len(extras), 2)
                self.assertEqual({it.title for it in extras}, {"object box #1", "object unknown #2"})
                self.assertTrue(all(it.source == "locateanything" and it.score is None and it.status == STATUS_PENDING for it in extras))
                self.assertEqual({it.class_name: it.raw_label for it in extras}, {"box": 1, "unknown": 2})

                # Confirm one extra, rerun with a new box: confirmed kept, old pending replaced.
                box_extra = next(it for it in extras if it.class_name == "box")
                window._select_item(box_extra.id)
                window._set_selected_status(STATUS_CONFIRMED, advance=False)
                fake.locate_boxes = [{"label": "box", "bbox": [6.0, 6.0, 24.0, 26.0]}]
                window._run_locateanything_current()
                extras = [it for it in window.items if it.is_extra]
                self.assertEqual(len(extras), 2)
                confirmed = [it for it in extras if it.status == STATUS_CONFIRMED]
                pending = [it for it in extras if it.status == STATUS_PENDING]
                self.assertEqual(len(confirmed), 1)
                self.assertEqual(confirmed[0].id, box_extra.id)
                self.assertEqual(len(pending), 1)
                self.assertEqual(pending[0].title, "object box #3")
                self.assertEqual(pending[0].bbox, [6.0, 6.0, 24.0, 26.0])
                self.assertFalse(window._ai_busy)

                # Deleting a pending suggestion removes it from the overlay.
                window._select_item(pending[0].id)
                window._revert_selected()
                remaining = [it for it in window.items if it.is_extra]
                self.assertEqual([it.id for it in remaining], [box_extra.id])
            finally:
                window.close()
                window.deleteLater()
                self.app.processEvents()
            saved = OverlayProject(project_path)
            self.assertEqual(len(saved.extras), 1)

    def test_batch_dialog_and_window_batch_flow(self):
        from unittest import mock as umock

        from PySide6.QtWidgets import QDialog, QMessageBox

        from zajx_mocap_annotation.mcrec.batch_dialog import BatchPrelabelDialog
        from zajx_mocap_annotation.mcrec.window import McrecReviewWindow

        dialog = BatchPrelabelDialog(5, 2, [0, 1], default_query="person</c>box")
        try:
            self.assertEqual((dialog.spin_start.value(), dialog.spin_end.value()), (2, 4))
            opts = dialog.options()
            self.assertEqual(opts["cameras"], [0, 1])
            self.assertEqual(opts["frame_step"], 1)
            self.assertTrue(opts["resume"])
            self.assertFalse(opts["run_yolo_detect"] or opts["run_yolo_pose"])
            self.assertTrue(opts["run_sapiens2"] and opts["run_locate"])
            self.assertEqual(opts["categories"], ["person", "box"])

            dialog.chk_locate.setChecked(False)
            self.assertFalse(dialog.edit_query.isEnabled())
            self.assertFalse(dialog.options()["run_locate"])
            dialog.chk_locate.setChecked(True)
            self.assertTrue(dialog.edit_query.isEnabled())
            dialog.spin_end.setValue(3)
            dialog.spin_step.setValue(2)
            dialog.cam_checks[1].setChecked(False)
            dialog.edit_query.setText("box，bag")
            self.assertEqual(dialog.options()["cameras"], [0])
            self.assertEqual(dialog.options()["frame_step"], 2)
            self.assertEqual(dialog.options()["categories"], ["box", "bag"])
            dialog._on_accept()
            self.assertEqual(dialog.result(), QDialog.Accepted)
            self.assertEqual((dialog.options()["start_frame"], dialog.options()["end_frame"]), (2, 3))
        finally:
            dialog.deleteLater()

        class SyncService:
            def __init__(self):
                self.calls = []

            def request(self, provider, payload, on_ok, on_err):
                self.calls.append((provider, payload))
                if provider == "sapiens2":
                    points = [[21.0 + i, 11.0 + i * 0.5, 0.9] for i in range(17)]
                    on_ok(
                        {
                            "instances": [
                                {"id": inst["id"], "bbox": inst["bbox"], "keypoints": points}
                                for inst in payload["instances"]
                            ]
                        }
                    )
                else:
                    on_ok({"boxes": [{"label": "box", "bbox": [4.0, 4.0, 18.0, 18.0]}], "raw_response": ""})

            def stop(self, silent=False):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            project_path = os.path.join(tmp, "overlay.zajx_mocap_annotation.json")
            window = McrecReviewWindow(session_dir=session_dir, project_path=project_path)
            window.show()
            self.app.processEvents()
            try:
                window.model_service.stop(silent=True)
                fake = SyncService()
                window.model_service = fake
                options = {
                    "start_frame": 0,
                    "end_frame": 1,
                    "cameras": [0],
                    "run_sapiens2": True,
                    "run_locate": True,
                    "categories": ["person", "box"],
                }
                with umock.patch.object(QMessageBox, "information", return_value=QMessageBox.Ok) as info_mock:
                    self.assertTrue(window._start_batch(options))
                    self.assertEqual(info_mock.call_count, 1)
                    self.assertIn("批量预标注完成", info_mock.call_args[0][1])
                self.app.processEvents()
                self.assertIsNone(window._batch_job)
                self.assertFalse(window._ai_busy)
                # All Sapiens2 tasks are grouped before all LocateAnything tasks.
                self.assertEqual([call[0] for call in fake.calls], ["sapiens2", "sapiens2", "locateanything", "locateanything"])
                for obs_id in ("sk:0:0:7:0", "sk:1:0:15:0"):
                    entry = window.project.get_entry(obs_id)
                    self.assertEqual(entry["source"], "sapiens2")
                    self.assertEqual(entry["status"], STATUS_PENDING)
                    self.assertEqual(entry["keypoints"][0], [21.0, 11.0, 0.9])
                self.assertEqual(len(window.project.extras), 2)
                extras = [it for it in window.items if it.is_extra]
                self.assertEqual(len(extras), 1)
                self.assertEqual(extras[0].status, STATUS_PENDING)
                self.assertIn("批量预标注完成", window.lblStatus.text())
                self.assertTrue(window.btnExportDetect.isEnabled())
                self.assertTrue(window.btnBatchPrelabel.isEnabled())
            finally:
                window.close()
                window.deleteLater()
                self.app.processEvents()
            saved = OverlayProject(project_path)
            self.assertEqual(len(saved.extras), 2)
            self.assertEqual(saved.get_entry("sk:1:0:15:0")["source"], "sapiens2")

    def test_rtm_pose_single_and_batch_flow(self):
        from unittest import mock as umock

        from PySide6.QtWidgets import QMessageBox

        from zajx_mocap_annotation.mcrec.window import McrecReviewWindow

        class FakeRtmService:
            def __init__(self):
                self.calls = []
                self.stops = 0

            def request(self, provider, payload, on_ok, on_err):
                self.calls.append(provider)
                points = [[21.0 + i, 11.0 + i * 0.5, 0.9] for i in range(17)]
                if provider == "rtmo":
                    on_ok({"image_size": [64, 64], "detections": [{"bbox": [200, 200, 230, 230], "keypoints": points, "score": 0.8}]})
                else:
                    on_ok(
                        {
                            "image_size": [64, 64],
                            "instances": [
                                {"id": inst["id"], "bbox": inst["bbox"], "keypoints": points}
                                for inst in payload.get("instances", [])
                            ],
                        }
                    )

            def stop(self, silent=False):
                self.stops += 1

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            project_path = os.path.join(tmp, "overlay.zajx_mocap_annotation.json")
            window = McrecReviewWindow(session_dir=session_dir, project_path=project_path)
            window.show()
            self.app.processEvents()
            try:
                window.model_service.stop(silent=True)
                fake = FakeRtmService()
                window.model_service = fake
                window.chkAutoRelease.setChecked(True)
                window._run_rtm_pose_current("rtmo")
                self.assertEqual(fake.calls, ["rtmo"])
                self.assertTrue(any(entry.get("source") == "rtmo" for entry in window.project.extras.values()))
                self.assertGreaterEqual(fake.stops, 1)  # single-frame auto-release

                window._run_rtm_pose_current("rtmpose")
                self.assertEqual(fake.calls[-1], "rtmpose")
                self.assertTrue(any(entry.get("source") == "rtmpose" for entry in window.project.items.values()))

                window._run_rtm_pose_current("rtmw")
                self.assertTrue(any(entry.get("source") == "rtmw" for entry in window.project.items.values()))

                fake.calls.clear()
                options = {
                    "start_frame": 0,
                    "end_frame": 1,
                    "cameras": [0],
                    "run_rtmo": True,
                    "run_rtmpose": True,
                    "run_rtmw": True,
                    "resume": False,
                    "frame_step": 1,
                }
                with umock.patch.object(QMessageBox, "information", return_value=QMessageBox.Ok):
                    self.assertTrue(window._start_batch(options))
                self.app.processEvents()
                self.assertIsNone(window._batch_job)
                # Grouped by provider: all RTMO then RTMPose then RTMW; rtmpose/rtmw skip no-target tasks.
                self.assertEqual(fake.calls.count("rtmo"), 2)
                self.assertGreaterEqual(fake.calls.count("rtmpose"), 1)
                self.assertGreaterEqual(fake.calls.count("rtmw"), 1)
                first_rtmpose = fake.calls.index("rtmpose")
                first_rtmw = fake.calls.index("rtmw")
                self.assertLess(fake.calls.index("rtmo"), first_rtmpose)
                self.assertLess(first_rtmpose, first_rtmw)
                self.assertIn("RTMO", window.lblStatus.text() + "RTMO")
                self.assertTrue(window.btnRtmPose.isEnabled())
            finally:
                window.close()
                window.deleteLater()
                self.app.processEvents()

    def test_yolo_and_manual_edit_ui_flow(self):
        from unittest import mock as umock

        from PySide6.QtCore import QEvent, QPointF, Qt
        from PySide6.QtGui import QMouseEvent
        from PySide6.QtWidgets import QInputDialog

        from zajx_mocap_annotation.mcrec.window import McrecReviewWindow

        class FakeService:
            def __init__(self):
                self.calls = []

            def request(self, provider, payload, on_ok, on_err):
                self.calls.append((provider, payload))
                if provider == "yolo_detect":
                    on_ok(
                        {
                            "task": "detect",
                            "boxes": [
                                {"label": "bag", "class_id": 2, "confidence": 0.8, "bbox": [5.0, 5.0, 20.0, 20.0]}
                            ],
                        }
                    )
                elif provider == "yolo_pose":
                    points = [[20.0 + i, 12.0 + i * 0.5, 0.9] for i in range(17)]
                    on_ok(
                        {
                            "task": "pose",
                            "detections": [
                                {"label": "person", "class_id": 0, "confidence": 0.7, "bbox": [10.0, 8.0, 42.0, 42.0], "keypoints": points}
                            ],
                        }
                    )

            def stop(self, silent=False):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            project_path = os.path.join(tmp, "overlay.zajx_mocap_annotation.json")
            window = McrecReviewWindow(session_dir=session_dir, project_path=project_path)
            window.show()
            self.app.processEvents()
            try:
                window.model_service.stop(silent=True)
                fake = FakeService()
                window.model_service = fake

                window._run_yolo_current("detect")
                self.assertEqual(fake.calls[-1][0], "yolo_detect")
                extras = [it for it in window.items if it.is_extra]
                self.assertEqual(len(extras), 1)
                self.assertEqual((extras[0].source, extras[0].class_name), ("yolo_detect", "bag"))
                self.assertAlmostEqual(extras[0].score, 0.8)
                self.assertFalse(window._ai_busy)

                window._run_yolo_current("pose")
                self.assertEqual(fake.calls[-1][0], "yolo_pose")
                skeleton_extras = [it for it in window.items if it.is_extra and it.kind == KIND_SKELETON]
                self.assertEqual(len(skeleton_extras), 1)
                self.assertEqual(skeleton_extras[0].source, "yolo_pose")
                self.assertEqual(skeleton_extras[0].title, "person 2")
                self.assertEqual(len(skeleton_extras[0].keypoints), 17)
                self.assertEqual(skeleton_extras[0].keypoints[0], [20.0, 12.0, 0.9])
                self.assertEqual(len([it for it in window.items if it.is_extra]), 2)

                # Manual box drawing: drag inside the canvas triggers QInputDialog for the class name.
                self.assertTrue(window.btnAddBox.isEnabled())
                window._begin_add_box()
                self.assertTrue(window.canvas.is_drawing_box())
                start = window.canvas._to_view(30.0, 20.0)
                end = window.canvas._to_view(50.0, 40.0)
                press = QMouseEvent(QEvent.MouseButtonPress, start, window.canvas.mapToGlobal(start.toPoint()), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
                move = QMouseEvent(QEvent.MouseMove, end, window.canvas.mapToGlobal(end.toPoint()), Qt.NoButton, Qt.LeftButton, Qt.NoModifier)
                release = QMouseEvent(QEvent.MouseButtonRelease, end, window.canvas.mapToGlobal(end.toPoint()), Qt.LeftButton, Qt.NoButton, Qt.NoModifier)
                with umock.patch.object(QInputDialog, "getText", return_value=("cone", True)):
                    window.canvas.mousePressEvent(press)
                    window.canvas.mouseMoveEvent(move)
                    window.canvas.mouseReleaseEvent(release)
                    self.app.processEvents()
                manual = [it for it in window.items if it.is_extra and it.source == "manual"]
                self.assertEqual(len(manual), 1)
                manual_item = manual[0]
                self.assertEqual(manual_item.class_name, "cone")
                self.assertEqual(manual_item.title, "object cone #3")
                self.assertIsNone(manual_item.score)
                self.assertEqual(manual_item.status, STATUS_PENDING)
                self.assertAlmostEqual(manual_item.bbox[0], 30.0, places=1)
                self.assertAlmostEqual(manual_item.bbox[2], 50.0, places=1)
                self.assertEqual(window.selected_id, manual_item.id)
                self.assertTrue(window.btnEditClass.isEnabled())

                with umock.patch.object(QInputDialog, "getText", return_value=("traffic cone", True)):
                    window._edit_selected_class()
                edited = window._item_by_id(manual_item.id)
                self.assertEqual(edited.class_name, "traffic cone")
                self.assertEqual(edited.title, "object traffic cone #3")
                self.assertEqual(window.project.extras[manual_item.id]["label_name"], "traffic cone")

                # Edit raw object class name.
                raw_id = "obj:0:0:3:0"
                window._select_item(raw_id)
                self.assertTrue(window.btnEditClass.isEnabled())
                with umock.patch.object(QInputDialog, "getText", return_value=("box", True)):
                    window._edit_selected_class()
                raw_item = window._item_by_id(raw_id)
                self.assertEqual(raw_item.class_name, "box")
                self.assertEqual(raw_item.title, "object box #3")
                self.assertTrue(window.btnRevert.isEnabled())
                window._revert_selected()
                raw_again = window._item_by_id(raw_id)
                self.assertEqual(raw_again.class_name, None)
                self.assertEqual(raw_again.title, "object 0 #3")
            finally:
                window.close()
                window.deleteLater()
                self.app.processEvents()
            saved = OverlayProject(project_path)
            self.assertTrue(any(entry.get("source") == "manual" for entry in saved.extras.values()))

    def test_batch_job_groups_yolo_providers(self):
        from zajx_mocap_annotation.mcrec.batch_job import BatchPrelabelJob

        class FullSyncService:
            def __init__(self):
                self.providers = []

            def request(self, provider, payload, on_ok, on_err):
                self.providers.append(provider)
                points = [[22.0 + i, 12.0 + i * 0.5, 0.9] for i in range(17)]
                if provider == "sapiens2":
                    on_ok({"instances": [{"id": inst["id"], "keypoints": points} for inst in payload["instances"]]})
                elif provider == "yolo_pose":
                    on_ok({"detections": [{"label": "person", "class_id": 0, "confidence": 0.8, "bbox": [10, 8, 42, 42], "keypoints": points}]})
                elif provider == "yolo_detect":
                    on_ok({"boxes": [{"label": "bag", "class_id": 1, "confidence": 0.7, "bbox": [5, 6, 20, 24]}]})
                else:
                    on_ok({"boxes": [{"label": "box", "bbox": [30, 30, 44, 44]}]})

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            session = MCRecSession(session_dir)
            project = OverlayProject(os.path.join(tmp, "overlay.zajx_mocap_annotation.json"))
            service = FullSyncService()
            finished, failed = [], []
            job = BatchPrelabelJob(
                session, project, service,
                {
                    "start_frame": 0,
                    "end_frame": 0,
                    "frame_step": 1,
                    "cameras": [0],
                    "run_sapiens2": True,
                    "run_yolo_pose": True,
                    "run_yolo_detect": True,
                    "run_locate": True,
                    "categories": ["box"],
                },
            )
            job.finished.connect(finished.append)
            job.failed.connect(failed.append)
            job.start()
            self.assertEqual(failed, [])
            self.assertEqual(service.providers, ["sapiens2", "yolo_pose", "yolo_detect", "locateanything"])
            self.assertEqual(len(finished), 1)
            summary = finished[0]
            self.assertEqual(summary["total_tasks"], 4)
            self.assertEqual(summary["completed"], 4)
            self.assertEqual(summary["sapiens_applied"], 1)
            self.assertEqual(summary["yolo_pose_added"], 1)
            self.assertEqual(summary["yolo_detect_added"], 1)
            self.assertEqual(summary["locate_added"], 1)
            self.assertTrue(summary["run_yolo_detect"] and summary["run_yolo_pose"])
            self.assertEqual(project.get_entry("sk:0:0:7:0")["source"], "sapiens2")
            self.assertEqual(len(project.extras), 3)
            self.assertEqual({entry["source"] for entry in project.extras.values()}, {"yolo_pose", "yolo_detect", "locateanything"})

    def test_batch_resume_skips_completed_model_tasks(self):
        from zajx_mocap_annotation.mcrec.batch_job import BatchPrelabelJob

        class LocateSync:
            def __init__(self):
                self.images = []

            def request(self, provider, payload, on_ok, on_err):
                self.images.append(os.path.basename(payload["image_path"]))
                on_ok({"boxes": [{"label": "box", "bbox": [5.0, 5.0, 20.0, 20.0]}]})

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            session = MCRecSession(session_dir)
            project = OverlayProject(os.path.join(tmp, "overlay.zajx_mocap_annotation.json"))
            base_options = {
                "start_frame": 0,
                "end_frame": 1,
                "frame_step": 1,
                "cameras": [0],
                "run_sapiens2": False,
                "run_locate": True,
                "categories": ["box"],
            }
            first_service = LocateSync()
            finished = []
            job = BatchPrelabelJob(session, project, first_service, base_options)
            job.finished.connect(finished.append)
            job.start()
            self.assertEqual(len(finished), 1)
            self.assertEqual(first_service.images, ["000000.png", "000001.png"])
            self.assertEqual(project.batch_done_keys("locateanything"), {"0:0", "1:0"})
            self.assertEqual(len(project.extras), 2)

            # Same range with resume: everything already done -> zero requests.
            second_service = LocateSync()
            finished2 = []
            job2 = BatchPrelabelJob(session, project, second_service, dict(base_options, resume=True))
            job2.finished.connect(finished2.append)
            job2.start()
            self.assertEqual(second_service.images, [])
            self.assertEqual(len(finished2), 1)
            self.assertEqual(finished2[0]["resumed_skipped"], 2)
            self.assertEqual(finished2[0]["total_tasks"], 0)
            self.assertEqual(finished2[0]["completed"], 0)

            # Extended range: only the new frame 2 is sent to the model.
            third_service = LocateSync()
            finished3 = []
            job3 = BatchPrelabelJob(session, project, third_service, dict(base_options, end_frame=2, resume=True))
            job3.finished.connect(finished3.append)
            job3.start()
            self.assertEqual(third_service.images, ["000002.png"])
            self.assertEqual(finished3[0]["resumed_skipped"], 2)
            self.assertEqual(finished3[0]["total_tasks"], 1)
            self.assertEqual(finished3[0]["completed"], 1)
            self.assertEqual(len(project.extras), 3)
            project.save()
            reloaded = OverlayProject(project.path)
            self.assertEqual(reloaded.batch_done_keys("locateanything"), {"0:0", "1:0", "2:0"})

    def test_window_batch_cancel_keeps_window_usable(self):
        from zajx_mocap_annotation.mcrec.window import McrecReviewWindow

        class DeferredService:
            def __init__(self):
                self.pending = []
                self.stopped = False

            def request(self, provider, payload, on_ok, on_err):
                self.pending.append((provider, payload, on_ok, on_err))

            def stop(self, silent=False):
                self.stopped = True

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            project_path = os.path.join(tmp, "overlay.zajx_mocap_annotation.json")
            window = McrecReviewWindow(session_dir=session_dir, project_path=project_path)
            window.show()
            self.app.processEvents()
            try:
                window.model_service.stop(silent=True)
                fake = DeferredService()
                window.model_service = fake
                options = {
                    "start_frame": 0,
                    "end_frame": 1,
                    "cameras": [0],
                    "run_sapiens2": True,
                    "run_locate": False,
                    "categories": [],
                }
                self.assertTrue(window._start_batch(options))
                self.assertIsNotNone(window._batch_job)
                self.assertIsNotNone(window._batch_dialog)
                self.assertTrue(window._ai_busy)
                self.assertFalse(window.btnBatchPrelabel.isEnabled())
                self.assertEqual(len(fake.pending), 1)

                # First task completes while batch is still active -> live refresh of current view.
                provider, payload, on_ok, on_err = fake.pending[0]
                first_points = [[30.0 + i, 20.0 + i, 0.9] for i in range(17)]
                on_ok({"instances": [{"id": inst["id"], "keypoints": first_points} for inst in payload["instances"]]})
                self.app.processEvents()
                self.assertIsNotNone(window._batch_job)
                self.assertTrue(window._batch_job.is_active())
                self.assertEqual(len(fake.pending), 2)
                live_item = window._item_by_id("sk:0:0:7:0")
                self.assertEqual(live_item.source, "sapiens2")
                self.assertEqual(live_item.keypoints[0], [30.0, 20.0, 0.9])

                window._cancel_batch()
                self.assertIsNone(window._batch_job)
                self.assertIsNone(window._batch_dialog)
                self.assertFalse(window._ai_busy)
                self.assertTrue(fake.stopped)
                self.assertTrue(window.btnBatchPrelabel.isEnabled())
                self.assertIn("已取消", window.lblStatus.text())
                # Late response for the second task after cancel must be ignored.
                provider2, payload2, on_ok2, on_err2 = fake.pending[1]
                on_ok2({"instances": [{"id": inst["id"], "keypoints": [[40.0 + i, 25.0 + i, 0.9] for i in range(17)]} for inst in payload2["instances"]]})
                self.assertIsNone(window.project.get_entry("sk:1:0:15:0"))
                # Window can start another operation afterwards.
                self.assertTrue(window._start_batch(options))
                self.assertIsNotNone(window._batch_job)
                window._cancel_batch()
                self.assertIsNone(window._batch_job)
            finally:
                window.close()
                window.deleteLater()
                self.app.processEvents()

    def test_batch_job_missing_image_and_cancel(self):
        from zajx_mocap_annotation.mcrec.batch_job import BatchPrelabelJob

        class SyncService:
            def request(self, provider, payload, on_ok, on_err):
                points = [[22.0 + i, 12.0 + i * 0.5, 0.8] for i in range(17)]
                on_ok({"instances": [{"id": inst["id"], "keypoints": points} for inst in payload["instances"]]})

            def stop(self, silent=False):
                pass

        class DeferredService:
            def __init__(self):
                self.pending = []

            def request(self, provider, payload, on_ok, on_err):
                self.pending.append((provider, payload, on_ok, on_err))

            def stop(self, silent=False):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            os.remove(os.path.join(session_dir, "cam_1", "000001.png"))
            session = MCRecSession(session_dir)
            project = OverlayProject(os.path.join(tmp, "overlay.zajx_mocap_annotation.json"))

            finished, failed = [], []
            job = BatchPrelabelJob(
                session, project, SyncService(),
                {"start_frame": 1, "end_frame": 1, "cameras": [0, 1], "run_sapiens2": True, "run_locate": False},
            )
            job.finished.connect(finished.append)
            job.failed.connect(failed.append)
            job.start()
            self.assertEqual(failed, [])
            self.assertEqual(len(finished), 1)
            self.assertEqual(finished[0]["skipped_missing_image"], 1)
            self.assertEqual(finished[0]["sapiens_applied"], 1)
            self.assertEqual(finished[0]["completed"], 2)
            self.assertEqual(project.get_entry("sk:1:0:15:0")["source"], "sapiens2")
            self.assertIsNone(project.get_entry("sk:1:1:3:0"))

            deferred = DeferredService()
            project2 = OverlayProject(os.path.join(tmp, "overlay2.zajx_mocap_annotation.json"))
            finished2 = []
            job2 = BatchPrelabelJob(
                session, project2, deferred,
                {"start_frame": 0, "end_frame": 0, "cameras": [0], "run_sapiens2": True, "run_locate": False},
            )
            job2.finished.connect(finished2.append)
            job2.start()
            self.assertEqual(len(deferred.pending), 1)
            self.assertEqual(deferred.pending[0][0], "sapiens2")
            job2.cancel()
            provider, payload, on_ok, on_err = deferred.pending[0]
            on_ok({"instances": [{"id": inst["id"], "keypoints": [[30.0 + i, 20.0 + i, 0.9] for i in range(17)]} for inst in payload["instances"]]})
            self.assertEqual(finished2, [])
            self.assertIsNone(project2.get_entry("sk:0:0:7:0"))

            # Frame stride: frames 0 and 2 only.
            class LocateSync:
                def __init__(self):
                    self.images = []

                def request(self, provider, payload, on_ok, on_err):
                    self.images.append(os.path.basename(payload["image_path"]))
                    on_ok({"boxes": [{"label": "box", "bbox": [5.0, 5.0, 20.0, 20.0]}]})

            locate_service = LocateSync()
            project3 = OverlayProject(os.path.join(tmp, "overlay3.zajx_mocap_annotation.json"))
            finished3 = []
            job3 = BatchPrelabelJob(
                session, project3, locate_service,
                {
                    "start_frame": 0,
                    "end_frame": 2,
                    "frame_step": 2,
                    "cameras": [0],
                    "run_sapiens2": False,
                    "run_locate": True,
                    "categories": ["box"],
                },
            )
            job3.finished.connect(finished3.append)
            job3.start()
            self.assertEqual(len(finished3), 1)
            self.assertEqual(finished3[0]["frame_step"], 2)
            self.assertEqual(finished3[0]["total_tasks"], 2)
            self.assertEqual(finished3[0]["locate_added"], 2)
            self.assertEqual(locate_service.images, ["000000.png", "000002.png"])
            self.assertEqual(
                sorted((entry["frame_index"], entry["label_name"]) for entry in project3.extras.values()),
                [(0, "box"), (2, "box")],
            )

    def test_yolo_export_worker_thread(self):
        from zajx_mocap_annotation.mcrec.window import _YoloExportWorker

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            project_path = os.path.join(tmp, "overlay.zajx_mocap_annotation.json")
            project = OverlayProject(project_path)
            project.apply_status("obj:0:0:3:0", STATUS_CONFIRMED)
            project.save()
            out_dir = os.path.join(tmp, "export_detect")
            results, errors = [], []
            worker = _YoloExportWorker(session_dir, project_path, out_dir, "detect", None, overwrite=False)
            worker.succeeded.connect(results.append)
            worker.failed.connect(errors.append)
            worker.start()
            self.assertTrue(worker.wait(10000))
            self.app.processEvents()
            worker.deleteLater()
            self.assertEqual(errors, [])
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].task, "detect")
            self.assertEqual((results[0].train_images, results[0].val_images), (1, 0))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "data.yaml")))

    def test_canvas_wheel_zoom_pan_and_fit(self):
        from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
        from PySide6.QtGui import QMouseEvent, QWheelEvent

        from zajx_mocap_annotation.mcrec.window import McrecReviewWindow

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            project_path = os.path.join(tmp, "overlay.zajx_mocap_annotation.json")
            window = McrecReviewWindow(session_dir=session_dir, project_path=project_path)
            window.show()
            self.app.processEvents()
            canvas = window.canvas
            try:
                canvas._update_layout()
                self.assertEqual(canvas.zoom_percent(), 100)
                anchor = QPointF(canvas.width() * 0.6, canvas.height() * 0.4)
                image_before = canvas._to_image(anchor)
                wheel = QWheelEvent(
                    anchor,
                    QPointF(canvas.mapToGlobal(anchor.toPoint())),
                    QPoint(0, 0),
                    QPoint(0, 240),
                    Qt.NoButton,
                    Qt.NoModifier,
                    Qt.ScrollPhase.NoScrollPhase,
                    False,
                )
                canvas.wheelEvent(wheel)
                self.app.processEvents()
                self.assertGreater(canvas.zoom_percent(), 130)
                self.assertIn("%", window.lblZoom.text())
                image_after = canvas._to_image(anchor)
                # Zoom is anchored at the mouse position.
                self.assertAlmostEqual(image_after.x(), image_before.x(), places=2)
                self.assertAlmostEqual(image_after.y(), image_before.y(), places=2)

                # Middle-button drag pans the zoomed view.
                start = QPointF(canvas.width() * 0.5, canvas.height() * 0.5)
                end = start + QPointF(30.0, 20.0)
                press = QMouseEvent(QEvent.MouseButtonPress, start, canvas.mapToGlobal(start.toPoint()), Qt.MiddleButton, Qt.MiddleButton, Qt.NoModifier)
                move = QMouseEvent(QEvent.MouseMove, end, canvas.mapToGlobal(end.toPoint()), Qt.NoButton, Qt.MiddleButton, Qt.NoModifier)
                release = QMouseEvent(QEvent.MouseButtonRelease, end, canvas.mapToGlobal(end.toPoint()), Qt.MiddleButton, Qt.NoButton, Qt.NoModifier)
                pan_before = QPointF(canvas._pan)
                canvas.mousePressEvent(press)
                canvas.mouseMoveEvent(move)
                canvas.mouseReleaseEvent(release)
                self.assertAlmostEqual(canvas._pan.x() - pan_before.x(), 30.0, delta=1.0)
                self.assertAlmostEqual(canvas._pan.y() - pan_before.y(), 20.0, delta=1.0)

                # Dragging at non-100% zoom still maps to image pixels.
                canvas.reset_view()
                canvas.zoom_by(2.0, canvas._to_view(18.0, 20.0))
                self.app.processEvents()
                self.assertGreater(canvas.zoom_percent(), 150)
                obj_id = "obj:0:0:3:0"
                window._select_item(obj_id)  # auto-selection on open may pick the overlapping skeleton
                base_bbox = list(window._item_by_id(obj_id).bbox)
                start = canvas._to_view(14.0, 17.0)
                end = canvas._to_view(18.0, 20.0)
                press = QMouseEvent(QEvent.MouseButtonPress, start, canvas.mapToGlobal(start.toPoint()), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
                move = QMouseEvent(QEvent.MouseMove, end, canvas.mapToGlobal(end.toPoint()), Qt.NoButton, Qt.LeftButton, Qt.NoModifier)
                release = QMouseEvent(QEvent.MouseButtonRelease, end, canvas.mapToGlobal(end.toPoint()), Qt.LeftButton, Qt.NoButton, Qt.NoModifier)
                canvas.mousePressEvent(press)
                canvas.mouseMoveEvent(move)
                canvas.mouseReleaseEvent(release)
                self.app.processEvents()
                moved = window._item_by_id(obj_id).bbox
                self.assertAlmostEqual(moved[0], base_bbox[0] + 4.0, places=2)
                self.assertAlmostEqual(moved[1], base_bbox[1] + 3.0, places=2)
                self.assertTrue(window.btnUndo.isEnabled())
                window._undo()
                self.assertEqual(window._item_by_id(obj_id).bbox, base_bbox)

                # Ctrl+0 / fit resets zoom and pan.
                canvas.reset_view()
                self.app.processEvents()
                self.assertEqual(canvas.zoom_percent(), 100)
                self.assertEqual((canvas._pan.x(), canvas._pan.y()), (0.0, 0.0))
                self.assertEqual(window.lblZoom.text(), "缩放 100%")
            finally:
                self.close_after_test(window)

    def test_undo_redo_status_revert_and_manual_box(self):
        from unittest import mock as umock

        from PySide6.QtWidgets import QInputDialog

        from zajx_mocap_annotation.mcrec.window import McrecReviewWindow

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            project_path = os.path.join(tmp, "overlay.zajx_mocap_annotation.json")
            window = McrecReviewWindow(session_dir=session_dir, project_path=project_path)
            window.show()
            self.app.processEvents()
            try:
                sk_id = "sk:0:0:7:0"
                window._select_item(sk_id)
                item = window._item_by_id(sk_id)
                edited_kps = [list(p) if p is not None else None for p in item.keypoints]
                edited_kps[0] = [55.0, 44.0, 0.9]
                new_bbox = [12.0, 9.0, 42.0, 42.0]
                window._on_item_edited(sk_id, {"bbox": new_bbox, "keypoints": edited_kps})
                self.assertEqual(window._item_by_id(sk_id).bbox, new_bbox)

                # Confirm -> undo/redo status.
                window._set_selected_status(STATUS_CONFIRMED, advance=False)
                self.assertEqual(window._item_by_id(sk_id).status, STATUS_CONFIRMED)
                window._undo()
                self.assertEqual(window._item_by_id(sk_id).status, STATUS_PENDING)
                window._redo()
                self.assertEqual(window._item_by_id(sk_id).status, STATUS_CONFIRMED)

                # Revert original clears edits; undo restores them.
                window._select_item(sk_id)
                window._revert_selected()
                self.assertEqual(window._item_by_id(sk_id).bbox, [10.0, 8.0, 40.0, 40.0])
                window._undo()
                self.assertEqual(window._item_by_id(sk_id).bbox, new_bbox)
                self.assertEqual(window._item_by_id(sk_id).keypoints[0][0], 55.0)

                # Manual box add + class edit are undoable.
                with umock.patch.object(QInputDialog, "getText", return_value=("cone", True)):
                    window._on_box_drawn([5.0, 6.0, 25.0, 26.0])
                self.app.processEvents()
                boxes = [it for it in window.items if it.is_extra and it.shape == "box"]
                self.assertEqual(len(boxes), 1)
                window._select_item(boxes[0].id)
                with umock.patch.object(QInputDialog, "getText", return_value=("pillar", True)):
                    window._edit_selected_class()
                self.app.processEvents()
                self.assertEqual(window._item_by_id(boxes[0].id).class_name, "pillar")
                window._undo()
                self.assertEqual(window._item_by_id(boxes[0].id).class_name, "cone")
                window._undo()
                self.assertFalse(any(it.is_extra and it.shape == "box" for it in window.items))
                window._redo()
                self.assertTrue(any(it.is_extra and it.shape == "box" for it in window.items))
                self.assertIn("Ctrl+Z", window.btnUndo.text())
                self.assertIn("Ctrl+S", window.btnSave.text())
                self.assertIn("Ctrl+Y", window.btnRedo.text())
            finally:
                self.close_after_test(window)

    def test_manual_polygon_rotated_quad_tools_and_undo_redo(self):
        from unittest import mock as umock

        from PySide6.QtCore import QEvent, QPointF, Qt
        from PySide6.QtGui import QMouseEvent
        from PySide6.QtWidgets import QInputDialog

        from zajx_mocap_annotation.mcrec.window import McrecReviewWindow

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            project_path = os.path.join(tmp, "overlay.zajx_mocap_annotation.json")
            window = McrecReviewWindow(session_dir=session_dir, project_path=project_path)
            window.show()
            self.app.processEvents()
            canvas = window.canvas

            def click(x, y):
                pos = canvas._to_view(x, y)
                press = QMouseEvent(QEvent.MouseButtonPress, pos, canvas.mapToGlobal(pos.toPoint()), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
                release = QMouseEvent(QEvent.MouseButtonRelease, pos, canvas.mapToGlobal(pos.toPoint()), Qt.LeftButton, Qt.NoButton, Qt.NoModifier)
                canvas.mousePressEvent(press)
                canvas.mouseReleaseEvent(release)
                self.app.processEvents()

            def drag_inside(x1, y1, x2, y2):
                p1 = canvas._to_view(x1, y1)
                p2 = canvas._to_view(x2, y2)
                press = QMouseEvent(QEvent.MouseButtonPress, p1, canvas.mapToGlobal(p1.toPoint()), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
                move = QMouseEvent(QEvent.MouseMove, p2, canvas.mapToGlobal(p2.toPoint()), Qt.NoButton, Qt.LeftButton, Qt.NoModifier)
                release = QMouseEvent(QEvent.MouseButtonRelease, p2, canvas.mapToGlobal(p2.toPoint()), Qt.LeftButton, Qt.NoButton, Qt.NoModifier)
                canvas.mousePressEvent(press)
                canvas.mouseMoveEvent(move)
                canvas.mouseReleaseEvent(release)
                self.app.processEvents()

            try:
                self.assertIn("P", window.btnToolPolygon.text())
                self.assertIn("Ctrl+Z", window.btnUndo.text())
                self.assertIn("快捷键", window.btnToolPolygon.toolTip())
                self.assertIn("R", window.btnAddBox.toolTip())

                # Polygon: 3 clicks + finish.
                window._begin_tool("polygon")
                self.assertEqual(canvas.current_tool(), "polygon")
                click(10, 10)
                click(50, 12)
                click(30, 45)
                with umock.patch.object(QInputDialog, "getText", return_value=("poly", True)):
                    self.assertTrue(canvas.finish_current_shape())
                self.app.processEvents()
                poly_items = [it for it in window.items if it.is_extra and it.shape == "polygon"]
                self.assertEqual(len(poly_items), 1)
                poly = poly_items[0]
                self.assertEqual(len(poly.polygon), 3)
                self.assertEqual(window.project.extras[poly.id]["shape"], "polygon")
                self.assertEqual(len(window.project.extras[poly.id]["polygon"]), 3)
                self.assertTrue(window.btnUndo.isEnabled())

                # Move polygon, then verify undo/redo across move + add.
                base_bbox = list(poly.bbox)
                base_polygon = [list(p) for p in poly.polygon]
                window._select_item(poly.id)
                drag_inside(25, 20, 30, 25)
                moved = window._item_by_id(poly.id)
                self.assertAlmostEqual(moved.bbox[0], base_bbox[0] + 5.0, delta=1.0)
                self.assertAlmostEqual(moved.polygon[0][0], base_polygon[0][0] + 5.0, delta=1.0)
                window._undo()
                restored_pos = window._item_by_id(poly.id)
                self.assertAlmostEqual(restored_pos.polygon[0][0], base_polygon[0][0], delta=1.0)
                self.assertTrue(window.btnRedo.isEnabled())
                window._undo()
                self.assertFalse(any(it.is_extra and it.shape == "polygon" for it in window.items))
                window._redo()
                self.assertTrue(any(it.is_extra and it.shape == "polygon" for it in window.items))
                window._redo()
                moved_again = next(it for it in window.items if it.is_extra and it.shape == "polygon")
                self.assertAlmostEqual(moved_again.polygon[0][0], base_polygon[0][0] + 5.0, delta=1.0)

                # Rotated box: p1, p2, then width click.
                window._begin_tool("rotated_box")
                click(10, 10)
                click(40, 10)
                with umock.patch.object(QInputDialog, "getText", return_value=("rot", True)):
                    click(10, 30)
                self.app.processEvents()
                rot_items = [it for it in window.items if it.is_extra and it.shape == "rotated_box"]
                self.assertEqual(len(rot_items), 1)
                self.assertEqual(len(rot_items[0].polygon), 4)
                self.assertEqual(rot_items[0].status, STATUS_PENDING)

                # Quadrilateral: 4 clicks.
                window._begin_tool("quad")
                click(12, 12)
                click(30, 12)
                click(34, 34)
                with umock.patch.object(QInputDialog, "getText", return_value=("quad", True)):
                    click(10, 32)
                self.app.processEvents()
                quad_items = [it for it in window.items if it.is_extra and it.shape == "quad"]
                self.assertEqual(len(quad_items), 1)
                self.assertEqual(len(quad_items[0].polygon), 4)
                self.assertIn("四边形", window._list_text(quad_items[0]))

                # Delete selected extra and undo restore.
                window._select_item(quad_items[0].id)
                window.btnDelete.click()
                self.app.processEvents()
                self.assertFalse(any(it.is_extra and it.shape == "quad" for it in window.items))
                window._undo()
                self.assertTrue(any(it.is_extra and it.shape == "quad" for it in window.items))

                saved = OverlayProject(project_path)
                shapes = {entry.get("shape") for entry in saved.extras.values() if entry.get("source") == "manual"}
                self.assertTrue({"polygon", "rotated_box", "quad"}.issubset(shapes))
            finally:
                self.close_after_test(window)

    def close_after_test(self, window):
        window.close()
        window.deleteLater()
        self.app.processEvents()

    def test_canvas_drag_keypoint_bbox_and_move(self):
        from PySide6.QtCore import QEvent, QPointF, Qt
        from PySide6.QtGui import QMouseEvent

        from zajx_mocap_annotation.mcrec.window import McrecReviewWindow

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            project_path = os.path.join(tmp, "overlay.zajx_mocap_annotation.json")
            window = McrecReviewWindow(session_dir=session_dir, project_path=project_path)
            window.show()
            self.app.processEvents()
            canvas = window.canvas

            def drag(start_xy, end_xy):
                start = canvas._to_view(*start_xy)
                end = canvas._to_view(*end_xy)
                press = QMouseEvent(QEvent.MouseButtonPress, start, canvas.mapToGlobal(start.toPoint()), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier)
                move = QMouseEvent(QEvent.MouseMove, end, canvas.mapToGlobal(end.toPoint()), Qt.NoButton, Qt.LeftButton, Qt.NoModifier)
                release = QMouseEvent(QEvent.MouseButtonRelease, end, canvas.mapToGlobal(end.toPoint()), Qt.LeftButton, Qt.NoButton, Qt.NoModifier)
                canvas.mousePressEvent(press)
                canvas.mouseMoveEvent(move)
                canvas.mouseReleaseEvent(release)
                self.app.processEvents()

            try:
                sk_id = "sk:0:0:7:0"
                obj_id = "obj:0:0:3:0"
                window._select_item(sk_id)

                # Drag keypoint 0 from (15, 12) to (22, 18).
                drag((15.0, 12.0), (22.0, 18.0))
                item = window._item_by_id(sk_id)
                self.assertAlmostEqual(item.keypoints[0][0], 22.0, places=2)
                self.assertAlmostEqual(item.keypoints[0][1], 18.0, places=2)
                self.assertAlmostEqual(item.keypoints[0][2], 0.8, places=2)
                self.assertEqual(item.bbox, [10.0, 8.0, 40.0, 40.0])
                entry = window.project.get_entry(sk_id)
                self.assertEqual(entry["keypoints"][0], [22.0, 18.0, 0.8])

                # Drag bottom-right bbox corner from (40, 40) to (44, 42).
                drag((40.0, 40.0), (44.0, 42.0))
                item = window._item_by_id(sk_id)
                self.assertEqual(item.bbox, [10.0, 8.0, 44.0, 42.0])
                self.assertAlmostEqual(item.keypoints[0][0], 22.0, places=2)
                self.assertEqual(window.project.get_entry(sk_id)["bbox"], [10.0, 8.0, 44.0, 42.0])

                # Move the object by dragging inside its box: +4, +3.
                window._select_item(obj_id)
                drag((14.0, 17.0), (18.0, 20.0))
                obj = window._item_by_id(obj_id)
                self.assertEqual(obj.bbox, [10.0, 11.0, 26.0, 29.0])
                self.assertEqual(window.project.get_entry(obj_id)["bbox"], [10.0, 11.0, 26.0, 29.0])
            finally:
                window.close()
                window.deleteLater()
                self.app.processEvents()

    def test_open_confirm_edit_place_joint_and_persist(self):
        from PySide6.QtCore import QPointF

        from zajx_mocap_annotation.mcrec import skeletons as skeletons_module
        from zajx_mocap_annotation.mcrec import window as window_module
        from zajx_mocap_annotation.mcrec.window import McrecReviewWindow

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            project_path = os.path.join(tmp, "overlay.zajx_mocap_annotation.json")
            window = McrecReviewWindow(session_dir=session_dir, project_path=project_path)
            window.show()
            self.app.processEvents()
            try:
                self.assertEqual(window.session.name, "MCRec_test")
                self.assertIn("ZAJX Mocap Annotation", window.windowTitle())
                self.assertIn("动捕标注平台", window.windowTitle())
                self.assertEqual(window.cam_id, 0)
                self.assertEqual(window.frame_index, 0)
                self.assertEqual(len(window.items), 2)
                self.assertEqual(window.schema.id, "coco17")
                self.assertGreater(window.canvas._scale, 0)
                self.assertTrue(window.btnExportDetect.isEnabled())
                self.assertTrue(window.btnExportPose.isEnabled())

                sk_id = "sk:0:0:7:0"
                obj_id = "obj:0:0:3:0"
                window._select_item(sk_id)
                self.assertEqual(window.canvas.selected_id(), sk_id)
                window._set_selected_status(STATUS_CONFIRMED, advance=False)
                self.assertEqual(window.project.get_status(sk_id), STATUS_CONFIRMED)

                # Edit bbox and one keypoint through the same handler the canvas uses.
                item = window._item_by_id(sk_id)
                edited_kps = [list(p) if p is not None else None for p in item.keypoints]
                edited_kps[4] = [33.0, 15.0, 0.9]
                new_bbox = [11.0, 9.0, 41.0, 41.0]
                window._on_item_edited(sk_id, {"bbox": new_bbox, "keypoints": edited_kps})
                reloaded = window._item_by_id(sk_id)
                self.assertEqual(reloaded.bbox, new_bbox)
                self.assertEqual(reloaded.keypoints[4], [33.0, 15.0, 0.9])
                self.assertEqual(reloaded.status, STATUS_CONFIRMED)

                # Add a 19-point user schema and place an extra joint on the selected skeleton.
                user_dir = os.path.join(tmp, "user_skeletons")
                os.makedirs(user_dir, exist_ok=True)
                _dump(
                    os.path.join(user_dir, "coco17_plus2.json"),
                    {
                        "id": "coco17_plus2",
                        "name": "COCO-17 + 2",
                        "keypoints": [{"name": f"j{i}"} for i in range(19)],
                        "edges": [[0, 1], [17, 18]],
                    },
                )
                original_skeletons_dir = skeletons_module.default_user_skeleton_dir
                original_window_dir = window_module.default_user_skeleton_dir
                skeletons_module.default_user_skeleton_dir = lambda: user_dir
                window_module.default_user_skeleton_dir = lambda: user_dir
                try:
                    window.schemas = skeletons_module.load_schemas()
                    self.assertIn("coco17_plus2", window.schemas)
                    window._populate_schema_combo("coco17_plus2")
                    window._on_schema_changed(window.comboSchema.currentIndex())
                    self.assertEqual(window.schema.id, "coco17_plus2")
                    window._select_item(sk_id)
                    padded = window._item_by_id(sk_id)
                    self.assertEqual(len(padded.keypoints), 19)
                    self.assertIsNone(padded.keypoints[17])

                    combo_index = window.comboJoint.findData(17)
                    self.assertGreaterEqual(combo_index, 0)
                    window.comboJoint.setCurrentIndex(combo_index)
                    window._on_place_joint_clicked()
                    self.assertEqual(window.canvas.placing_joint(), (sk_id, 17))
                    window.canvas._place_joint(QPointF(25.0, 30.0))
                    placed = window._item_by_id(sk_id)
                    self.assertEqual(placed.keypoints[17], [25.0, 30.0, 1.0])
                    self.assertIsNone(placed.keypoints[18])
                    entry = window.project.get_entry(sk_id)
                    self.assertEqual(len(entry["keypoints"]), 19)
                    self.assertEqual(entry["keypoints"][17], [25.0, 30.0, 1.0])
                finally:
                    skeletons_module.default_user_skeleton_dir = original_skeletons_dir
                    window_module.default_user_skeleton_dir = original_window_dir

                # Reject object, then exercise confirm-all (skips dialog for test) and frame nav.
                window._select_item(obj_id)
                window._set_selected_status(STATUS_REJECTED, advance=False)
                self.assertEqual(window.project.get_status(obj_id), STATUS_REJECTED)
                window._step_frame(1)
                self.assertEqual(window.frame_index, 1)
                window._set_camera(1)
                self.assertEqual(window.cam_id, 1)
                self.assertEqual(len(window.items), 1)
                window._confirm_all_in_camera(skip_dialog=True)
                self.assertEqual(window.items[0].status, STATUS_CONFIRMED)
                window._goto_frame(0)
                self.assertEqual(window.frame_index, 0)
            finally:
                window.close()
                window.deleteLater()
                self.app.processEvents()

            # Overlay persisted; raw recording directory contains no overlay files.
            saved = OverlayProject(project_path)
            self.assertEqual(saved.get_status("sk:0:0:7:0"), STATUS_CONFIRMED)
            self.assertEqual(saved.get_status("obj:0:0:3:0"), STATUS_REJECTED)
            self.assertEqual(saved.ui_state.get("schema_id"), "coco17_plus2")
            self.assertFalse(any(name.endswith(".zajx_mocap_annotation.json") for name, _, _ in os.walk(session_dir)))


class _FakeVlmServer:
    """Tiny OpenAI-compatible /v1/models + /v1/chat/completions stub on 127.0.0.1."""

    def __init__(
        self,
        reply: str = "lantern 92",
        good_key: str = "sk-good",
        context_length: int = 131072,
        max_tokens_limit: int = 0,
        fail_first: int = 0,
    ):
        import http.server
        import threading

        self.reply = reply
        self.good_key = good_key
        self.context_length = int(context_length)
        self.max_tokens_limit = int(max_tokens_limit)
        self.fail_first = int(fail_first)
        self.requests: list[dict] = []
        owner = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code: int, payload: dict) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _authorized(self) -> bool:
                if owner.good_key and self.headers.get("Authorization") != "Bearer " + owner.good_key:
                    self._send(401, {"error": {"message": "invalid api key"}})
                    return False
                return True

            def do_GET(self):
                if not self._authorized():
                    return
                if self.path.rstrip("/").endswith("/v1/models"):
                    self._send(
                        200,
                        {
                            "object": "list",
                            "data": [
                                {
                                    "id": "fake-vlm",
                                    "object": "model",
                                    "context_length": owner.context_length,
                                    "meta": {"n_ctx": owner.context_length},
                                }
                            ],
                        },
                    )
                    return
                self._send(404, {"error": {"message": "not found"}})

            def do_POST(self):
                if not self._authorized():
                    return
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                owner.requests.append(payload)
                if owner.fail_first:
                    code = owner.fail_first
                    owner.fail_first = 0
                    self._send(code, {"error": {"message": "transient"}})
                    return
                if owner.max_tokens_limit and int(payload.get("max_tokens") or 0) > owner.max_tokens_limit:
                    self._send(400, {"error": {"message": "max_tokens too large"}})
                    return
                content = payload.get("messages", [{}])[0].get("content")
                has_image = isinstance(content, list) and any(
                    part.get("type") == "image_url"
                    and str(part.get("image_url", {}).get("url", "")).startswith("data:image/jpeg;base64,")
                    for part in content
                )
                if not has_image:
                    self._send(400, {"error": {"message": "missing image"}})
                    return
                self._send(
                    200,
                    {"choices": [{"message": {"role": "assistant", "content": owner.reply}, "finish_reason": "stop"}]},
                )

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


class VlmClientTests(unittest.TestCase):
    def test_parse_verdict_and_decide_action(self):
        from zajx_mocap_annotation.mcrec.providers.vlm_client import decide_action, parse_verdict

        cases = {
            "lantern 85": ("lantern", 85),
            "not_lantern 70": ("not_lantern", 70),
            "verdict confidence\nlantern 72": ("lantern", 72),
            "最终输出一行：not_lantern 60。": ("not_lantern", 60),
            "uncertain": ("uncertain", -1),
            "": ("uncertain", -1),
            "随便什么": ("uncertain", -1),
            "LANTERN 90": ("lantern", 90),
        }
        for text, expected in cases.items():
            self.assertEqual(parse_verdict(text), expected, text)
        self.assertEqual(decide_action("lantern", 85, 80, True, True), "confirmed")
        self.assertEqual(decide_action("lantern", 79, 80, True, True), None)
        self.assertEqual(decide_action("not_lantern", 80, 80, True, True), "rejected")
        self.assertEqual(decide_action("not_lantern", 90, 80, True, False), None)
        self.assertEqual(decide_action("lantern", 90, 80, False, True), None)
        self.assertEqual(decide_action("uncertain", 99, 80, True, True), None)
        self.assertEqual(decide_action("error", 100, 80, True, True), None)

    def test_crop_box_data_url_produces_scaled_jpeg(self):
        if not _qt_available():
            self.skipTest("PySide6 not installed")
        import base64

        from PySide6.QtGui import QImage

        from zajx_mocap_annotation.mcrec.providers.vlm_client import crop_box_data_url

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "img.png")
            _write_blank_png(path, width=64, height=48)
            url = crop_box_data_url(path, [10.0, 8.0, 40.0, 36.0])
            self.assertTrue(url.startswith("data:image/jpeg;base64,"))
            raw = base64.b64decode(url.split(",", 1)[1])
            self.assertTrue(raw.startswith(b"\xff\xd8"))
            image = QImage()
            self.assertTrue(image.loadFromData(raw, "JPEG"))
            self.assertGreaterEqual(min(image.width(), image.height()), 384)
            self.assertLessEqual(max(image.width(), image.height()), 896)

    def test_connection_classify_and_worker_with_fake_server(self):
        if not _qt_available():
            self.skipTest("PySide6 not installed")
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])
        from zajx_mocap_annotation.mcrec.providers import vlm_client
        from zajx_mocap_annotation.mcrec.vlm_dialog import VlmReviewWorker

        server = _FakeVlmServer(reply="lantern 92", good_key="sk-good")
        try:
            ok, message = vlm_client.test_connection(server.base_url, "fake-vlm", "sk-good", timeout=5)
            self.assertTrue(ok, message)
            self.assertIn("fake-vlm", message)
            ok_model, message_model = vlm_client.test_connection(server.base_url, "missing", "sk-good", timeout=5)
            self.assertFalse(ok_model)
            self.assertIn("missing", message_model)
            ok_key, message_key = vlm_client.test_connection(server.base_url, "fake-vlm", "wrong", timeout=5)
            self.assertFalse(ok_key)
            self.assertIn("401", message_key)
            self.assertFalse(vlm_client.test_connection("", "m", "", timeout=1)[0])
            from unittest import mock as umock

            with umock.patch.object(vlm_client, "_request_json", return_value={"data": []}):
                ok_empty, message_empty = vlm_client.test_connection(server.base_url, "fake-vlm", "sk-good", timeout=5)
            self.assertFalse(ok_empty)
            self.assertIn("没有已加载的模型", message_empty)
            self.assertEqual(vlm_client.resolve_max_tokens(server.base_url, "fake-vlm", "sk-good", timeout=5), 131072)
            self.assertEqual(
                vlm_client.resolve_max_tokens(server.base_url, "missing", "sk-good", timeout=5),
                vlm_client.MAX_TOKENS_FALLBACK,
            )

            with tempfile.TemporaryDirectory() as tmp:
                img = os.path.join(tmp, "frame.png")
                _write_blank_png(img, width=64, height=48)
                result = vlm_client.classify_box(server.base_url, "fake-vlm", "sk-good", img, [10.0, 8.0, 40.0, 36.0], timeout=5)
                self.assertEqual(result["verdict"], "lantern")
                self.assertEqual(result["confidence"], 92)
                self.assertEqual(server.requests[-1]["max_tokens"], vlm_client.MAX_TOKENS_FALLBACK)
                self.assertTrue(
                    any(part.get("type") == "image_url" for part in server.requests[-1]["messages"][0]["content"])
                )
                limited = _FakeVlmServer(reply="not_lantern 81", good_key="sk-good", max_tokens_limit=8192)
                try:
                    retried = vlm_client.classify_box(
                        limited.base_url, "fake-vlm", "sk-good", img, [10.0, 8.0, 40.0, 36.0], timeout=5
                    )
                    self.assertEqual(retried["verdict"], "not_lantern")
                    self.assertEqual(limited.requests[0]["max_tokens"], vlm_client.MAX_TOKENS_FALLBACK)
                    self.assertEqual(limited.requests[-1]["max_tokens"], 8192)
                finally:
                    limited.close()
                decided = []
                completed = []
                before_worker = len(server.requests)
                worker = VlmReviewWorker(
                    [
                        {"id": "obj:0:0:3:0", "image_path": img, "bbox": [10.0, 8.0, 40.0, 36.0], "title": "object lantern #3"},
                        {"id": "obj:0:0:4:0", "image_path": img, "bbox": [5.0, 5.0, 20.0, 20.0], "title": "object lantern #4"},
                    ],
                    server.base_url,
                    "fake-vlm",
                    "sk-good",
                    5.0,
                    2,
                )
                worker.decided.connect(lambda obs_id, verdict, conf: decided.append((obs_id, verdict, conf)))
                worker.completed.connect(completed.append)
                worker.run()
                app.processEvents()
                self.assertEqual(sorted(decided), [("obj:0:0:3:0", "lantern", 92), ("obj:0:0:4:0", "lantern", 92)])
                self.assertEqual(len(completed), 1)
                self.assertEqual(completed[0]["lantern"], 2)
                self.assertEqual(completed[0]["total"], 2)
                self.assertFalse(completed[0]["cancelled"])
                worker_requests = server.requests[before_worker:]
                self.assertEqual(len(worker_requests), 2)
                self.assertTrue(all(req["max_tokens"] == 131072 for req in worker_requests))
        finally:
            server.close()

    def test_classify_box_retries_transient_503(self):
        if not _qt_available():
            self.skipTest("PySide6 not installed")
        from unittest import mock as umock

        from zajx_mocap_annotation.mcrec.providers import vlm_client

        server = _FakeVlmServer(reply="lantern 88", fail_first=503)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                img = os.path.join(tmp, "f.png")
                _write_blank_png(img, width=64, height=48)
                with umock.patch.object(vlm_client.time, "sleep"):
                    result = vlm_client.classify_box(
                        server.base_url, "fake-vlm", "sk-good", img, [10.0, 8.0, 40.0, 36.0], timeout=5
                    )
            self.assertEqual(result["verdict"], "lantern")
            self.assertEqual(result["confidence"], 88)
            self.assertEqual(server.fail_first, 0)
            self.assertEqual(len(server.requests), 2)
        finally:
            server.close()


@unittest.skipUnless(_qt_available(), "PySide6 not installed in this interpreter")
class VlmDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_collect_pending_objects_dialog_and_apply_metadata(self):
        from zajx_mocap_annotation.mcrec.vlm_dialog import VlmReviewDialog, collect_pending_objects
        from zajx_mocap_annotation.mcrec.window import McrecReviewWindow

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            window = McrecReviewWindow(
                session_dir=session_dir,
                project_path=os.path.join(tmp, "overlay.zajx_mocap_annotation.json"),
            )
            window.show()
            self.app.processEvents()
            try:
                pending = collect_pending_objects(window.session, window.project)
                self.assertEqual([entry["id"] for entry in pending], ["obj:0:0:3:0"])
                self.assertEqual(pending[0]["image_path"], window.session.image_path(0, 0))
                self.assertEqual(len(collect_pending_objects(window.session, window.project, 0, 0)), 1)
                self.assertEqual(collect_pending_objects(window.session, window.project, 1, 0), [])
                dialog = VlmReviewDialog(window)
                try:
                    self.assertIn("1 个", dialog.radio_all.text())
                    self.assertTrue(dialog.chk_confirm.isChecked())
                    self.assertTrue(dialog.chk_reject.isChecked())
                    self.assertEqual(dialog.spin_threshold.value(), 80)
                    self.assertTrue(dialog.btn_start.isEnabled())
                finally:
                    dialog.close()
                    dialog.deleteLater()
                self.assertTrue(window._apply_vlm_status("obj:0:0:3:0", STATUS_CONFIRMED, "lantern", 88, "fake-vlm"))
                entry = window.project.items["obj:0:0:3:0"]
                self.assertEqual(entry["status"], STATUS_CONFIRMED)
                self.assertEqual(entry["vlm"]["verdict"], "lantern")
                self.assertEqual(entry["vlm"]["confidence"], 88)
                self.assertEqual(entry["vlm"]["model"], "fake-vlm")
                self.assertEqual(collect_pending_objects(window.session, window.project), [])
            finally:
                window.close()
                window.deleteLater()
                self.app.processEvents()

    def test_vlm_background_job_decisions_seen_skip_and_undo_flush(self):
        from zajx_mocap_annotation.mcrec.vlm_dialog import collect_pending_objects
        from zajx_mocap_annotation.mcrec.window import McrecReviewWindow

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            window = McrecReviewWindow(
                session_dir=session_dir,
                project_path=os.path.join(tmp, "overlay.zajx_mocap_annotation.json"),
            )
            window.show()
            self.app.processEvents()
            try:
                extra_id = window.project.add_extra(
                    KIND_OBJECT, 1, 0, [5.0, 5.0, 20.0, 20.0], label=0, label_name="lantern", source="manual"
                )
                pending = collect_pending_objects(window.session, window.project)
                self.assertEqual({p["id"] for p in pending}, {"obj:0:0:3:0", extra_id})
                window._vlm_job = {
                    "active": True,
                    "threshold": 80,
                    "auto_confirm": True,
                    "auto_reject": True,
                    "model": "fake-vlm",
                    "total": 2,
                    "done": 0,
                    "counts": {"confirmed": 0, "rejected": 0, "kept": 0, "errors": 0},
                    "last_label": "",
                    "pending_save": 0,
                    "cancelling": False,
                    "summary": "",
                }
                window._vlm_undo_snapshot = None
                window._on_vlm_decided("obj:0:0:3:0", "lantern", 92)
                self.assertEqual(window.project.get_status("obj:0:0:3:0"), STATUS_CONFIRMED)
                self.assertEqual(window.project.items["obj:0:0:3:0"]["vlm"]["verdict"], "lantern")
                window._on_vlm_decided(extra_id, "uncertain", 40)
                self.assertEqual(window.project.get_status(extra_id), STATUS_PENDING)
                self.assertIn(extra_id, window.project.data["vlm_seen"])
                self.assertEqual(
                    [p["id"] for p in collect_pending_objects(window.session, window.project)], [extra_id]
                )
                self.assertEqual(
                    collect_pending_objects(window.session, window.project, skip_seen=True), []
                )
                # A manual action during the run flushes the open VLM undo transaction first.
                manual_snapshot = window._snapshot_project()
                window._commit_undo(manual_snapshot, "人工操作")
                self.assertEqual([e["label"] for e in window._undo_stack][-2:], ["VLM 预审", "人工操作"])
                window._on_vlm_completed(
                    {"total": 2, "lantern": 1, "not_lantern": 0, "uncertain": 1, "errors": 0, "cancelled": False}
                )
                self.assertFalse(window._vlm_job["active"])
                self.assertIn("VLM 预审完成", window._vlm_job["summary"])
                # A late VLM decision must not overwrite an item the user already confirmed.
                window._vlm_job = {
                    "active": True,
                    "threshold": 80,
                    "auto_confirm": True,
                    "auto_reject": True,
                    "model": "fake-vlm",
                    "total": 1,
                    "done": 0,
                    "counts": {"confirmed": 0, "rejected": 0, "kept": 0, "errors": 0},
                    "last_label": "",
                    "pending_save": 0,
                    "cancelling": False,
                    "summary": "",
                }
                window._on_vlm_decided("obj:0:0:3:0", "not_lantern", 95)
                self.assertEqual(window.project.get_status("obj:0:0:3:0"), STATUS_CONFIRMED)
                self.assertEqual(window._vlm_job["counts"]["kept"], 1)
                window._vlm_job["active"] = False
            finally:
                window.close()
                window.deleteLater()
                self.app.processEvents()

    def test_train_dialog_runs_in_background_when_closed(self):
        from zajx_mocap_annotation.mcrec.window import McrecReviewWindow

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            window = McrecReviewWindow(
                session_dir=session_dir,
                project_path=os.path.join(tmp, "overlay.zajx_mocap_annotation.json"),
            )
            window.show()
            self.app.processEvents()
            try:
                window._open_train_dialog()
                dialog = window._train_dialog
                self.assertIsNotNone(dialog)
                self.assertTrue(dialog.isVisible())
                self.assertFalse(dialog.isModal())
                # Closing only hides; reopening reuses the same dialog instance.
                dialog.close()
                self.app.processEvents()
                self.assertFalse(dialog.isVisible())
                window._open_train_dialog()
                self.assertIs(window._train_dialog, dialog)
                self.assertTrue(dialog.isVisible())
                self.assertTrue(window.btnTrainYolo.isEnabled())
                dialog.hide()
            finally:
                window.close()
                window.deleteLater()
                self.app.processEvents()

    def test_model_config_dialog_vlm_test_connection_button(self):
        from zajx_mocap_annotation.mcrec.providers.model_config import ModelSettings
        from zajx_mocap_annotation.mcrec.runtime_dialog import ModelConfigDialog
        from zajx_mocap_annotation.mcrec.runtime_manager import RuntimeManager

        server = _FakeVlmServer(reply="lantern 90", good_key="sk-good")
        try:
            with tempfile.TemporaryDirectory() as tmp:
                manager = RuntimeManager(data_dir=os.path.join(tmp, "data"), revision="master")
                settings = ModelSettings(sapiens2_checkpoint="", locateanything_model_dir="", vlm_api_key="sk-good")
                dialog = ModelConfigDialog(manager, settings)
                try:
                    self.assertEqual(dialog.lbl_vlm_test.text(), "")
                    dialog.edit_vlm_base_url.setText(server.base_url)
                    dialog.edit_vlm_model.setText("fake-vlm")
                    dialog._on_vlm_test_clicked()
                    worker = dialog._vlm_test_worker
                    self.assertIsNotNone(worker)
                    self.assertTrue(worker.wait(5000))
                    self.app.processEvents()
                    self.app.processEvents()
                    self.assertIn("连接成功", dialog.lbl_vlm_test.text())
                    self.assertTrue(dialog.btn_vlm_test.isEnabled())
                finally:
                    dialog.close()
                    dialog.deleteLater()
                    self.app.processEvents()
        finally:
            server.close()


class TrainDialogPureTests(unittest.TestCase):
    def test_validate_train_inputs_and_command(self):
        from zajx_mocap_annotation.mcrec.train_dialog import build_train_command, validate_train_inputs

        with tempfile.TemporaryDirectory() as tmp:
            data = os.path.join(tmp, "data.yaml")
            with open(data, "w", encoding="utf-8") as f:
                f.write("names: {0: lantern}\n")
            base = os.path.join(tmp, "best.pt")
            with open(base, "wb") as f:
                f.write(b"pt")
            py = os.path.join(tmp, "python.exe")
            with open(py, "wb") as f:
                f.write(b"py")
            runs = os.path.join(tmp, "runs")
            os.makedirs(runs)
            self.assertIn("训练环境 Python", validate_train_inputs("", data, base, runs, "exp1"))
            self.assertIn("数据集 YAML", validate_train_inputs(py, os.path.join(tmp, "missing.yaml"), base, runs, "exp1"))
            self.assertIn("初始权重", validate_train_inputs(py, data, os.path.join(tmp, "missing.pt"), runs, "exp1"))
            self.assertIn("训练名称", validate_train_inputs(py, data, base, runs, "bad:name"))
            self.assertIn("训练名称", validate_train_inputs(py, data, base, runs, ""))
            self.assertIsNone(validate_train_inputs(py, data, base, runs, "exp1"))
            os.makedirs(os.path.join(runs, "exp1"))
            with open(os.path.join(runs, "exp1", "marker"), "w", encoding="utf-8") as f:
                f.write("x")
            self.assertIn("同名训练", validate_train_inputs(py, data, base, runs, "exp1"))
            cmd = build_train_command(
                py,
                "worker.py",
                {
                    "data": data,
                    "base": base,
                    "epochs": 60,
                    "imgsz": 640,
                    "batch": 16,
                    "lr0": 0.001,
                    "lrf": 0.001,
                    "patience": 20,
                    "device": "cuda:0",
                    "project": runs,
                    "name": "exp2",
                    "result_file": os.path.join(tmp, "r.json"),
                },
            )
            self.assertEqual(cmd[:2], [py, "worker.py"])
            self.assertEqual(cmd[cmd.index("--data") + 1], data)
            self.assertEqual(cmd[cmd.index("--base") + 1], base)
            self.assertEqual(cmd[cmd.index("--epochs") + 1], "60")
            self.assertEqual(cmd[cmd.index("--name") + 1], "exp2")
            self.assertEqual(cmd[cmd.index("--result-file") + 1], os.path.join(tmp, "r.json"))

    def test_default_train_python_prefers_shared_runtime_base(self):
        from unittest import mock as umock

        from zajx_mocap_annotation.mcrec import train_dialog

        with tempfile.TemporaryDirectory() as tmp:
            with umock.patch.object(train_dialog, "get_app_root_dir", return_value=tmp):
                self.assertEqual(train_dialog.default_train_python(), "")
            base = os.path.join(tmp, "data", "runtime-base", "py312-torch271-cu128")
            os.makedirs(base)
            with open(os.path.join(base, "python.exe"), "wb") as f:
                f.write(b"py")
            with umock.patch.object(train_dialog, "get_app_root_dir", return_value=tmp):
                self.assertEqual(train_dialog.default_train_python(), os.path.join(base, "python.exe"))

    def test_default_dataset_yaml_reads_detect_registry(self):
        from unittest import mock as umock

        from zajx_mocap_annotation.mcrec import train_dialog

        with tempfile.TemporaryDirectory() as tmp:
            yaml = os.path.join(tmp, "data.yaml")
            with open(yaml, "w", encoding="utf-8") as f:
                f.write("names: {0: lantern}\n")
            fake = [
                {"task": "pose", "yaml_path": os.path.join(tmp, "nope.yaml")},
                {"task": "detect", "yaml_path": yaml},
            ]
            with umock.patch.object(train_dialog, "recent_exports", return_value=fake):
                self.assertEqual(train_dialog.default_dataset_yaml(), yaml)
            with umock.patch.object(train_dialog, "recent_exports", return_value=[]):
                self.assertEqual(train_dialog.default_dataset_yaml(), "")

    def test_worker_script_reports_missing_ultralytics(self):
        import subprocess

        from zajx_mocap_annotation.mcrec.providers.process_client import worker_script_path

        script = worker_script_path("yolo_train_worker.py")
        self.assertTrue(os.path.isfile(script))
        with tempfile.TemporaryDirectory() as tmp:
            data = os.path.join(tmp, "data.yaml")
            with open(data, "w", encoding="utf-8") as f:
                f.write("names: {0: lantern}\n")
            base = os.path.join(tmp, "best.pt")
            with open(base, "wb") as f:
                f.write(b"pt")
            result_file = os.path.join(tmp, "result.json")
            proc = subprocess.run(
                [
                    sys.executable,
                    script,
                    "--data",
                    data,
                    "--base",
                    base,
                    "--epochs",
                    "1",
                    "--project",
                    os.path.join(tmp, "runs"),
                    "--name",
                    "smoke",
                    "--result-file",
                    result_file,
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("__TRAIN_FAILED__", proc.stdout)
            with open(result_file, encoding="utf-8") as f:
                payload = json.load(f)
            self.assertFalse(payload["ok"])
            self.assertIn("ultralytics", payload["error"])


@unittest.skipUnless(_qt_available(), "PySide6 not installed in this interpreter")
class TrainDialogWidgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_train_dialog_fields_running_state_and_markers(self):
        from PySide6.QtCore import QSettings

        from zajx_mocap_annotation.mcrec.train_dialog import TrainYoloDialog
        from zajx_mocap_annotation.mcrec.window import McrecReviewWindow

        qs = QSettings("ZAJX", "MocapAnnotation")
        keys = (
            "mcrec/train_data", "mcrec/train_base_weights", "mcrec/train_python",
            "mcrec/train_runs_dir", "mcrec/train_name", "mcrec/train_epochs",
            "mcrec/train_batch", "mcrec/train_imgsz", "mcrec/train_patience",
            "mcrec/train_lr0", "mcrec/train_lrf",
        )
        saved = {key: qs.value(key) for key in keys}
        for key in keys:
            qs.remove(key)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                session_dir = make_recording(tmp, write_images=True)
                window = McrecReviewWindow(
                    session_dir=session_dir,
                    project_path=os.path.join(tmp, "overlay.zajx_mocap_annotation.json"),
                )
                window.show()
                self.app.processEvents()
                try:
                    dialog = TrainYoloDialog(window)
                    try:
                        for name in (
                            "edit_data", "edit_base", "edit_python", "edit_runs", "edit_name",
                            "edit_epochs", "edit_batch", "edit_imgsz", "edit_patience", "edit_lr0", "edit_lrf",
                            "btn_browse_data", "btn_recent_data", "btn_browse_base", "btn_browse_python",
                            "btn_browse_runs",
                        ):
                            self.assertTrue(hasattr(dialog, name), name)
                        self.assertEqual(dialog.edit_epochs.text(), "60")
                        self.assertEqual(dialog.edit_batch.text(), "16")
                        self.assertEqual(dialog.edit_imgsz.text(), "640")
                        self.assertTrue(dialog.btn_start.isEnabled())
                        self.assertFalse(dialog.btn_stop.isEnabled())
                        self.assertFalse(dialog.btn_apply.isEnabled())
                        dialog._handle_line(
                            '__TRAIN_EPOCH__ {"epoch": 2, "total": 60, "map50": 0.512, '
                            '"map50_95": 0.301, "precision": 0.8, "recall": 0.7}'
                        )
                        self.assertEqual(dialog.progress.maximum(), 60)
                        self.assertEqual(dialog.progress.value(), 2)
                        self.assertIn("epoch 2/60", dialog.lbl_status.text())
                        dialog._handle_line('__TRAIN_DONE__ {"ok": true, "save_dir": "D:/x", "best": "D:/x/weights/best.pt"}')
                        self.assertTrue(dialog._done_payload.get("ok"))
                        dialog._set_running(True)
                        # Training runs in the background: it no longer locks the main window's AI flag.
                        self.assertFalse(window._ai_busy)
                        self.assertFalse(dialog.btn_start.isEnabled())
                        self.assertTrue(dialog.btn_stop.isEnabled())
                        self.assertTrue(dialog.btn_close.isEnabled())
                        dialog._set_running(False)
                        self.assertFalse(window._ai_busy)
                        self.assertTrue(dialog.btn_start.isEnabled())
                    finally:
                        dialog.close()
                        dialog.deleteLater()
                        self.app.processEvents()
                finally:
                    window.close()
                    window.deleteLater()
                    self.app.processEvents()
        finally:
            for key, value in saved.items():
                if value is None:
                    qs.remove(key)
                else:
                    qs.setValue(key, value)


class SimilarBoxTests(unittest.TestCase):
    def test_boxes_similar(self):
        from zajx_mocap_annotation.mcrec.similar_boxes import boxes_similar

        ref = [6.0, 8.0, 22.0, 26.0]
        self.assertTrue(boxes_similar(ref, list(ref), 640, 512))
        self.assertTrue(boxes_similar(ref, [7.0, 9.0, 23.0, 27.0], 640, 512))
        self.assertTrue(boxes_similar(ref, [5.0, 7.0, 21.0, 25.0], 640, 512))
        self.assertFalse(boxes_similar(ref, [40.0, 30.0, 56.0, 48.0], 640, 512))
        self.assertFalse(boxes_similar(ref, [6.0, 8.0, 50.0, 62.0], 640, 512))
        self.assertFalse(boxes_similar(ref, [6.0, 8.0, 0.0, 0.0], 640, 512))
        self.assertFalse(boxes_similar(None, ref, 640, 512))

    def test_find_similar_objects_status_partition(self):
        from zajx_mocap_annotation.mcrec.similar_boxes import find_similar_objects

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            obj1 = {
                "camera_count": 2,
                "detected_camera_count": 2,
                "detected_object_count": 3,
                "frame_id": 1,
                "object_status": "detected",
                "objects_2d": [
                    {
                        "cam_id": 0,
                        "detections": [
                            dict(_object_detection(track_id=10, label=0, confidence=0.6), aabb=[7.0, 9.0, 23.0, 27.0]),
                            dict(_object_detection(track_id=11, label=0, confidence=0.5), aabb=[40.0, 30.0, 56.0, 48.0]),
                        ],
                    },
                    {
                        "cam_id": 1,
                        "detections": [
                            dict(_object_detection(track_id=12, label=0, confidence=0.6), aabb=[6.0, 8.0, 22.0, 26.0]),
                        ],
                    },
                ],
                "objects_3d": [],
            }
            _dump(os.path.join(session_dir, "object", "frame_000001.json"), obj1)
            obj2_path = os.path.join(session_dir, "object", "frame_000002.json")
            with open(obj2_path, encoding="utf-8") as f:
                obj2 = json.load(f)
            for group in obj2["objects_2d"]:
                if group["cam_id"] == 0:
                    group["detections"].append(dict(_object_detection(track_id=13, label=0, confidence=0.6), aabb=[6.0, 8.0, 22.0, 26.0]))
            _dump(obj2_path, obj2)

            session = MCRecSession(session_dir)
            project = OverlayProject(os.path.join(tmp, "overlay.zajx_mocap_annotation.json"))
            project.apply_status("obj:0:0:3:0", STATUS_CONFIRMED)
            project.apply_status("obj:1:0:10:0", STATUS_REJECTED)
            matches = find_similar_objects(session, project, 0, [6.0, 8.0, 22.0, 26.0])
            got = {(m["id"], m["status"]) for m in matches}
            self.assertEqual(
                got,
                {
                    ("obj:0:0:3:0", STATUS_CONFIRMED),
                    ("obj:1:0:10:0", STATUS_REJECTED),
                    ("obj:2:0:13:0", STATUS_PENDING),
                },
            )
            self.assertFalse(any(m["id"] in ("obj:1:0:11:0", "obj:1:1:12:0") for m in matches))
            pending_only = find_similar_objects(session, project, 0, [6.0, 8.0, 22.0, 26.0], statuses=(STATUS_PENDING,))
            self.assertEqual([m["id"] for m in pending_only], ["obj:2:0:13:0"])


@unittest.skipUnless(_qt_available(), "PySide6 not installed in this interpreter")
class BulkRejectSimilarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def test_batch_reject_button_and_auto_suggest(self):
        from unittest import mock as umock

        from PySide6.QtWidgets import QMessageBox

        from zajx_mocap_annotation.mcrec.window import McrecReviewWindow

        with tempfile.TemporaryDirectory() as tmp:
            session_dir = make_recording(tmp, write_images=True)
            window = McrecReviewWindow(
                session_dir=session_dir,
                project_path=os.path.join(tmp, "overlay.zajx_mocap_annotation.json"),
            )
            window.show()
            self.app.processEvents()
            try:
                extra_ids = []
                for frame in (0, 1, 2, 2):
                    extra_ids.append(
                        window.project.add_extra(
                            KIND_OBJECT, frame, 0, [6.0, 8.0, 22.0, 26.0],
                            label=0, label_name="lantern", source="manual",
                        )
                    )
                confirmed_extra = window.project.add_extra(
                    KIND_OBJECT, 1, 0, [6.0, 8.0, 22.0, 26.0],
                    label=0, label_name="lantern", source="manual",
                )
                window.project.apply_status(confirmed_extra, STATUS_CONFIRMED)
                window._reload_view(keep_selection=True)
                window._select_item("obj:0:0:3:0")
                self.assertTrue(window.btnRejectSimilar.isEnabled())
                count = window._batch_reject_similar_to(window._item_by_id("obj:0:0:3:0"), interactive=False)
                self.assertEqual(count, 5)  # source object + 4 pending extras
                self.assertEqual(window.project.get_status("obj:0:0:3:0"), STATUS_REJECTED)
                for extra_id in extra_ids:
                    self.assertEqual(window.project.get_status(extra_id), STATUS_REJECTED)
                self.assertEqual(window.project.get_status(confirmed_extra), STATUS_CONFIRMED)
                self.assertEqual(window._undo_stack[-1]["label"], "批量弃用同位置误检")
                window._undo()
                self.assertEqual(window.project.get_status("obj:0:0:3:0"), STATUS_PENDING)
                for extra_id in extra_ids:
                    self.assertEqual(window.project.get_status(extra_id), STATUS_PENDING)

                # First manual reject at the spot does not prompt (no previous rejects).
                with umock.patch.object(QMessageBox, "question", return_value=QMessageBox.No) as ask:
                    window._select_item(extra_ids[0])
                    window._set_selected_status(STATUS_REJECTED, advance=False)
                self.assertFalse(ask.called)
                self.assertEqual(window.project.get_status(extra_ids[0]), STATUS_REJECTED)

                # Second manual reject at the same spot triggers the batch suggestion.
                window._select_item("obj:0:0:3:0")
                with umock.patch.object(QMessageBox, "question", return_value=QMessageBox.Yes) as ask:
                    window._set_selected_status(STATUS_REJECTED, advance=False)
                self.assertTrue(ask.called)
                for extra_id in extra_ids[1:]:
                    self.assertEqual(window.project.get_status(extra_id), STATUS_REJECTED)
                self.assertEqual(window.project.get_status(confirmed_extra), STATUS_CONFIRMED)
                self.assertIn("批量弃用", window.lblStatus.text())
            finally:
                window.close()
                window.deleteLater()
                self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
