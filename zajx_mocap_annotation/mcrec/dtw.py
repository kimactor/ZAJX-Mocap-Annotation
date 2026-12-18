# -*- coding: utf-8 -*-
"""Dependency-light DTW action recognition over 2D skeleton sequences.

Input sequences are per-frame keypoint lists ``[[[x, y, c], ...], ...]`` in
COCO order (or any consistent joint order). Missing keypoints are represented
by ``None`` or ``c <= 0`` and handled by per-joint masks; they are never filled
with zero coordinates.

V1 semantics: template-based nearest-template DTW classification with optional
rejection threshold. "Training" stores class templates and calibrates a
threshold; it is not gradient training.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

_LEFT_SHOULDER, _RIGHT_SHOULDER = 5, 6
_LEFT_HIP, _RIGHT_HIP = 11, 12


@dataclass
class PreparedSequence:
    coords: np.ndarray  # (T, K, 2) normalized coordinates
    mask: np.ndarray  # (T, K) bool, valid keypoints
    weights: np.ndarray  # (T, K) float, confidence weights
    length: int

    def to_dict(self) -> dict:
        return {
            "coords": self.coords.tolist(),
            "mask": self.mask.tolist(),
            "weights": self.weights.tolist(),
            "length": int(self.length),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "PreparedSequence":
        coords = np.asarray(data["coords"], dtype=np.float32)
        mask = np.asarray(data["mask"], dtype=bool)
        weights = np.asarray(data["weights"], dtype=np.float32)
        return cls(coords=coords, mask=mask, weights=weights, length=int(data.get("length", coords.shape[0])))


def _as_keypoint(point) -> Optional[tuple[float, float, float]]:
    if point is None:
        return None
    if isinstance(point, dict):
        x, y, c = point.get("x"), point.get("y"), point.get("c", point.get("confidence", 1.0))
    else:
        try:
            x, y = point[0], point[1]
            c = point[2] if len(point) > 2 else 1.0
        except (TypeError, IndexError):
            return None
    if x is None or y is None:
        return None
    try:
        x, y, c = float(x), float(y), float(c)
    except (TypeError, ValueError):
        return None
    if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(c)):
        return None
    return x, y, c


def prepare_sequence(
    keypoints: list,
    min_confidence: float = 0.05,
    normalize: bool = True,
) -> PreparedSequence:
    """Convert raw pixel keypoints to masked, translation/scale-normalized arrays."""
    frames = [f for f in (keypoints or []) if f is not None]
    if not frames:
        raise ValueError("骨架序列为空")
    joints_per_frame = [len(frame) for frame in frames]
    k = max(joints_per_frame) if joints_per_frame else 0
    if k <= 0:
        raise ValueError("骨架序列没有关键点")
    t = len(frames)
    coords = np.zeros((t, k, 2), dtype=np.float32)
    mask = np.zeros((t, k), dtype=bool)
    weights = np.zeros((t, k), dtype=np.float32)

    for ti, frame in enumerate(frames):
        for ki, point in enumerate(frame):
            parsed = _as_keypoint(point)
            if parsed is None:
                continue
            x, y, c = parsed
            if c < min_confidence or c <= 0:
                continue
            coords[ti, ki] = (x, y)
            mask[ti, ki] = True
            weights[ti, ki] = max(0.0, min(1.0, c))

    if normalize:
        for ti in range(t):
            valid = np.where(mask[ti])[0]
            if len(valid) == 0:
                continue
            center = coords[ti, valid].mean(axis=0)
            scale = 0.0
            has_shoulders = k > _RIGHT_SHOULDER and bool(mask[ti, _LEFT_SHOULDER] and mask[ti, _RIGHT_SHOULDER])
            if has_shoulders:
                center = 0.5 * (coords[ti, _LEFT_SHOULDER] + coords[ti, _RIGHT_SHOULDER])
                scale = float(np.linalg.norm(coords[ti, _LEFT_SHOULDER] - coords[ti, _RIGHT_SHOULDER]))
            has_hips = k > _RIGHT_HIP and bool(mask[ti, _LEFT_HIP] and mask[ti, _RIGHT_HIP])
            if scale <= 1e-3 and has_hips and has_shoulders:
                shoulder_mid = 0.5 * (coords[ti, _LEFT_SHOULDER] + coords[ti, _RIGHT_SHOULDER])
                hip_mid = 0.5 * (coords[ti, _LEFT_HIP] + coords[ti, _RIGHT_HIP])
                scale = float(np.linalg.norm(shoulder_mid - hip_mid))
            if scale <= 1e-3:
                scale = float(np.linalg.norm(coords[ti, valid] - center, axis=1).mean() * 2.0)
            if scale <= 1e-3:
                scale = 1.0
            coords[ti, valid] = (coords[ti, valid] - center) / scale
        coords[~mask] = 0.0
    return PreparedSequence(coords=coords, mask=mask, weights=weights, length=t)


def _frame_cost(a: PreparedSequence, a_index: int, b: PreparedSequence, b_index: int, no_shared_cost: float) -> float:
    shared = a.mask[a_index] & b.mask[b_index]
    if not np.any(shared):
        return float(no_shared_cost)
    w = a.weights[a_index, shared] * b.weights[b_index, shared]
    total_w = float(w.sum())
    if total_w <= 1e-6:
        return float(no_shared_cost)
    diff = a.coords[a_index, shared] - b.coords[b_index, shared]
    sq = np.sum(diff * diff, axis=1)
    return float(np.sum(sq * w) / total_w)


def dtw_distance(
    a: PreparedSequence,
    b: PreparedSequence,
    band_ratio: float = 0.25,
    no_shared_cost: float = 4.0,
) -> float:
    """Masked DTW distance normalized by the longer sequence length."""
    n, m = a.length, b.length
    if n <= 0 or m <= 0:
        return float("inf")
    band = max(abs(n - m), int(np.ceil(max(0.0, float(band_ratio)) * max(n, m))))
    inf = float("inf")
    prev = np.full(m + 1, inf, dtype=np.float64)
    prev[0] = 0.0
    for i in range(1, n + 1):
        curr = np.full(m + 1, inf, dtype=np.float64)
        j_start = max(1, i - band)
        j_end = min(m, i + band)
        for j in range(j_start, j_end + 1):
            cost = _frame_cost(a, i - 1, b, j - 1, no_shared_cost)
            curr[j] = cost + min(prev[j], curr[j - 1], prev[j - 1])
        prev = curr
    if not np.isfinite(prev[m]):
        return float("inf")
    return float(prev[m] / max(n, m))


class DtwClassifier:
    """Nearest-template DTW classifier with optional unknown rejection."""

    def __init__(
        self,
        band_ratio: float = 0.25,
        min_confidence: float = 0.05,
        no_shared_cost: float = 4.0,
        reject_threshold: Optional[float] = None,
    ):
        self.band_ratio = float(band_ratio)
        self.min_confidence = float(min_confidence)
        self.no_shared_cost = float(no_shared_cost)
        self.reject_threshold = reject_threshold
        self.templates: list[PreparedSequence] = []
        self.template_labels: list[str] = []
        self.classes: list[str] = []

    def _prepare(self, sequence) -> PreparedSequence:
        if isinstance(sequence, PreparedSequence):
            return sequence
        return prepare_sequence(sequence, min_confidence=self.min_confidence)

    def fit(self, sequences: list, labels: list[str]) -> "DtwClassifier":
        if len(sequences) != len(labels) or not sequences:
            raise ValueError("训练序列与标签数量不一致或为空")
        self.templates = [self._prepare(seq) for seq in sequences]
        self.template_labels = [str(label) for label in labels]
        self.classes = sorted(set(self.template_labels), key=lambda s: (s.casefold(), s))
        return self

    def template_distances(self, sequence) -> np.ndarray:
        prepared = self._prepare(sequence)
        return np.asarray(
            [dtw_distance(prepared, template, self.band_ratio, self.no_shared_cost) for template in self.templates],
            dtype=np.float64,
        )

    def predict(self, sequence, reject_threshold: Optional[float] = None) -> dict:
        if not self.templates:
            raise RuntimeError("模型尚未训练")
        distances = self.template_distances(sequence)
        class_scores: dict[str, float] = {}
        for label, distance in zip(self.template_labels, distances):
            if label not in class_scores or distance < class_scores[label]:
                class_scores[label] = float(distance)
        ranked = sorted(class_scores.items(), key=lambda item: (item[1], item[0]))
        best_class, best_distance = ranked[0]
        second_class, second_distance = ranked[1] if len(ranked) > 1 else (None, float("inf"))
        margin = float(second_distance - best_distance) if np.isfinite(second_distance) else float("inf")
        threshold = self.reject_threshold if reject_threshold is None else float(reject_threshold)
        rejected = bool(threshold is not None and best_distance > threshold)
        return {
            "label": "unknown" if rejected else best_class,
            "best_class": best_class,
            "best_distance": best_distance,
            "second_class": second_class,
            "second_distance": None if not np.isfinite(second_distance) else second_distance,
            "margin": None if not np.isfinite(margin) else margin,
            "rejected": rejected,
            "top": ranked,
        }

    def calibrate_threshold(self, quantile: float = 0.95, scale: float = 1.2) -> float:
        """Leave-one-out threshold from distances of known samples to other templates."""
        if len(self.templates) < 2:
            self.reject_threshold = None
            return float("nan")
        known_distances: list[float] = []
        for index, template in enumerate(self.templates):
            same_class = [
                dtw_distance(template, other, self.band_ratio, self.no_shared_cost)
                for other_index, other in enumerate(self.templates)
                if other_index != index and self.template_labels[other_index] == self.template_labels[index]
            ]
            if same_class:
                known_distances.append(float(min(same_class)))
                continue
            other_class = [
                dtw_distance(template, other, self.band_ratio, self.no_shared_cost)
                for other_index, other in enumerate(self.templates)
                if self.template_labels[other_index] != self.template_labels[index]
            ]
            if other_class:
                known_distances.append(float(min(other_class)) * 0.5)
        if not known_distances:
            self.reject_threshold = None
            return float("nan")
        self.reject_threshold = float(np.quantile(np.asarray(known_distances), quantile) * scale)
        return self.reject_threshold

    def evaluate(self, sequences: list, labels: list[str], reject_threshold: Optional[float] = None) -> dict:
        if len(sequences) != len(labels):
            raise ValueError("评估序列与标签数量不一致")
        predicted_labels = [str(label) for label in labels] + ["unknown"]
        confusion = {truth: {pred: 0 for pred in predicted_labels} for truth in sorted(set(map(str, labels)))}
        correct = 0
        rejected = 0
        details = []
        for sequence, truth in zip(sequences, labels):
            truth = str(truth)
            result = self.predict(sequence, reject_threshold)
            pred = result["label"]
            confusion.setdefault(truth, {key: 0 for key in predicted_labels})
            confusion[truth][pred] = confusion[truth].get(pred, 0) + 1
            if pred == truth:
                correct += 1
            if result["rejected"]:
                rejected += 1
            details.append({"truth": truth, "predicted": pred, "distance": result["best_distance"], "rejected": result["rejected"]})
        total = len(sequences)
        return {
            "total": total,
            "correct": correct,
            "accuracy": (correct / total) if total else 0.0,
            "rejected": rejected,
            "confusion": confusion,
            "details": details,
        }

    def to_dict(self) -> dict:
        return {
            "version": 1,
            "config": {
                "band_ratio": self.band_ratio,
                "min_confidence": self.min_confidence,
                "no_shared_cost": self.no_shared_cost,
                "reject_threshold": self.reject_threshold,
            },
            "classes": list(self.classes),
            "templates": [
                {"label": label, "sequence": template.to_dict()}
                for label, template in zip(self.template_labels, self.templates)
            ],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DtwClassifier":
        if not isinstance(data, dict) or "templates" not in data:
            raise ValueError("无效的 DTW 模型包")
        config = data.get("config") or {}
        classifier = cls(
            band_ratio=float(config.get("band_ratio", 0.25)),
            min_confidence=float(config.get("min_confidence", 0.05)),
            no_shared_cost=float(config.get("no_shared_cost", 4.0)),
            reject_threshold=config.get("reject_threshold"),
        )
        templates = data.get("templates") or []
        if not templates:
            raise ValueError("DTW 模型包没有模板")
        classifier.template_labels = [str(item.get("label")) for item in templates]
        classifier.templates = [PreparedSequence.from_dict(item["sequence"]) for item in templates]
        classifier.classes = sorted(set(classifier.template_labels), key=lambda s: (s.casefold(), s))
        return classifier

    def save(self, path: str) -> None:
        folder = os.path.dirname(os.path.abspath(path))
        if folder:
            os.makedirs(folder, exist_ok=True)
        tmp_path = path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False)
        os.replace(tmp_path, path)

    @classmethod
    def load(cls, path: str) -> "DtwClassifier":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)
