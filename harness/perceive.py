"""Frozen camera-only grounding and coarse RGB-D geometry, shared across policies."""
from __future__ import annotations

import base64
from io import BytesIO
import json
import math
from typing import Optional
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

from .schemas import CameraFrame, CoarseAnchor

CAMERA_ORDER = ("head_camera", "left_camera", "right_camera")
TABLE_CLEARANCE_M = 0.004
MIN_FOREGROUND_POINTS = 12
CLUSTER_CELL_M = 0.008


def _valid_depth(frame: CameraFrame) -> np.ndarray:
    return (
        (frame.depth_m > 0)
        & np.isfinite(frame.depth_m)
        & np.isfinite(frame.world_points).all(axis=-1)
        & np.any(frame.world_points != 0, axis=-1)
    )


def _table_height(points: np.ndarray) -> Optional[float]:
    if len(points) < 2 * MIN_FOREGROUND_POINTS:
        return None
    z = points[:, 2]
    # Quantize in world Z, using sparse bins so isolated depth spikes cannot expand the histogram.
    bins, counts = np.unique(np.floor(z / TABLE_CLEARANCE_M), return_counts=True)
    peak = (bins[counts.argmax()] + 0.5) * TABLE_CLEARANCE_M
    inliers = z[np.abs(z - peak) <= TABLE_CLEARANCE_M]
    return float(np.median(inliers)) if len(inliers) >= MIN_FOREGROUND_POINTS else None


def _clusters(points: np.ndarray):
    """Connected occupied cells on a metric XY grid (independent of image resolution)."""
    cells, inverse, counts = np.unique(
        np.floor(points[:, :2] / CLUSTER_CELL_M).astype(int), axis=0,
        return_inverse=True, return_counts=True,
    )
    remaining = {tuple(cell): i for i, cell in enumerate(cells)}
    while remaining:
        cell, index = remaining.popitem()
        component, frontier = [index], [cell]
        while frontier:
            x, y = frontier.pop()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    adjacent = (x + dx, y + dy)
                    if adjacent in remaining:
                        component.append(remaining.pop(adjacent))
                        frontier.append(adjacent)
        if counts[component].sum() >= MIN_FOREGROUND_POINTS:
            yield np.isin(inverse, component)


class CoarsePerception:
    def __init__(self, capture_frame, config=None, recorder=None, now=None):
        config = config or {}
        self.capture_frame = capture_frame
        self.recorder = recorder
        self.now = now
        if config.get("backend", "grounding_dino") != "grounding_dino":
            raise ValueError("coarse perception requires backend: grounding_dino")
        self.endpoint = config.get("endpoint", "http://127.0.0.1:8765/detect")
        self.threshold = float(config.get("conf_threshold", 0.30))
        self.margin = int(config.get("border_margin_px", 8))
        self.timeout_s = float(config.get("timeout_s", 10.0))

    def locate(self, query: str, camera: str = "auto") -> Optional[CoarseAnchor]:
        anchors = self.locate_all(query, camera)
        return anchors[0] if anchors else None

    def locate_all(self, query: str, camera: str = "auto") -> list[CoarseAnchor]:
        if not query.strip():
            raise ValueError("locate requires a non-empty query")
        return self._select_view(query.strip(), camera)

    def locate_objects(self, camera: str = "auto") -> list[CoarseAnchor]:
        return self._select_view(None, camera)

    def _select_view(self, query, camera):
        if camera != "auto":
            return self._inspect(query, self.capture_frame(camera))
        best = []
        for name in CAMERA_ORDER:
            try:
                frame = self.capture_frame(name)
            except KeyError:  # a task can omit a camera
                continue
            anchors = self._inspect(query, frame)
            if anchors and (not best or self._rank(anchors[0]) > self._rank(best[0])):
                best = anchors
            if name == "head_camera" and best and not best[0].on_border:
                break
        return best

    @staticmethod
    def _rank(anchor):
        return (not anchor.on_border, anchor.confidence or 0.0, anchor.valid_depth_ratio)

    def _detect(self, query, frame):
        image = BytesIO()
        Image.fromarray(frame.rgb).save(image, format="PNG")
        payload = {"query": query, "rgb_png_base64": base64.b64encode(image.getvalue()).decode("ascii")}
        request = Request(self.endpoint, json.dumps(payload).encode("utf-8"), {"Content-Type": "application/json"})
        with urlopen(request, timeout=self.timeout_s) as response:
            return json.load(response)

    def _inspect(self, query, frame):
        valid = _valid_depth(frame)
        table_z = _table_height(frame.world_points[valid])
        detections, anchors = [], []
        error = None
        if query is None:
            if table_z is not None:
                ys, xs = np.where(valid & (frame.world_points[..., 2] > table_z + TABLE_CLEARANCE_M))
                points = frame.world_points[ys, xs]
                for mask in _clusters(points):
                    x, y = xs[mask], ys[mask]
                    bbox = (int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1)
                    anchors.append(self._anchor(frame, valid, bbox, points[mask], "object", None))
        else:
            try:
                detections = self._detect(query, frame)
                for detection in detections:
                    score = float(detection["score"])
                    if score >= self.threshold:
                        anchor = self._lift(frame, valid, table_z, detection, score)
                        if anchor is not None:
                            anchors.append(anchor)
            except (OSError, KeyError, TypeError, ValueError) as exc:
                error = RuntimeError(f"coarse detector failed at {self.endpoint}: {exc}")
                error.__cause__ = exc
        anchors.sort(key=self._rank, reverse=True)
        if self.recorder is not None:
            self.recorder.record_perception(
                query, frame, detections, anchors, table_z,
                sim_time=self.now() if self.now is not None else None,
                error=str(error) if error is not None else None,
            )
        if error is not None:
            raise error
        return anchors

    def _lift(self, frame, valid, table_z, detection, score):
        x0, y0, x1, y1 = detection["bbox_xyxy"]
        x0, y0 = max(0, math.floor(x0)), max(0, math.floor(y0))
        x1, y1 = min(frame.width, math.ceil(x1)), min(frame.height, math.ceil(y1))
        if x1 <= x0 or y1 <= y0:
            return None
        points = frame.world_points[y0:y1, x0:x1][valid[y0:y1, x0:x1]]
        if table_z is not None:
            points = points[points[:, 2] > table_z + TABLE_CLEARANCE_M]
        if table_z is None or len(points) < MIN_FOREGROUND_POINTS:
            mx, my = int((x1 - x0) * 0.3), int((y1 - y0) * 0.3)
            inner = np.s_[y0 + my:y1 - my, x0 + mx:x1 - mx]
            points = frame.world_points[inner][valid[inner]]
        if not len(points):
            return None
        return self._anchor(frame, valid, (x0, y0, x1, y1), points, detection["label"], score)

    def _anchor(self, frame, valid, bbox, points, label, score):
        x0, y0, x1, y1 = bbox
        bottom, top = np.percentile(points[:, 2], [5, 95])
        trimmed = points[(points[:, 2] >= bottom) & (points[:, 2] <= top)]
        if len(trimmed):
            points = trimmed
        low, high = np.percentile(points[:, :2], [5, 95], axis=0)
        return CoarseAnchor(
            str(label), tuple(map(float, np.median(points, axis=0))), float(top), float(bottom),
            (float(high[0] - low[0]), float(high[1] - low[1]), float(top - bottom)), score, frame.camera,
            min(x0, y0, frame.width - x1, frame.height - y1) < self.margin,
            float(valid[y0:y1, x0:x1].mean()), bbox,
        )
