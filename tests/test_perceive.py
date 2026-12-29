import base64
from io import BytesIO
import json

import numpy as np
from PIL import Image
import pytest

from harness.schemas import CameraFrame, Pose3D


def _scene(camera="head_camera", thin=False):
    y, x = np.mgrid[:64, :80]
    world = np.stack(((x - 40) / 400, (y - 32) / 400, np.full_like(x, 0.74, dtype=float)), axis=-1)
    world[22:42, 30:50, 2] = 0.742 if thin else 0.80
    world[22, 30, 2] = 5.0
    return CameraFrame(camera, np.full((64, 80, 3), (30, 90, 150), np.uint8), np.ones((64, 80)),
                       np.eye(3), np.eye(4), np.eye(4), world)


def _stub_http(monkeypatch, responses):
    requests = []

    def urlopen(request, timeout):
        payload = json.loads(request.data)
        rgb = Image.open(BytesIO(base64.b64decode(payload["rgb_png_base64"])))
        assert rgb.size == (80, 64) and rgb.getpixel((0, 0)) == (30, 90, 150)
        assert payload["query"] == "test object"
        requests.append(request.full_url)
        return BytesIO(json.dumps(next(responses)).encode())

    monkeypatch.setattr("harness.perceive.urlopen", urlopen)
    return requests


def _box(score, bbox=(28, 20, 52, 44)):
    return {"bbox_xyxy": bbox, "score": score, "label": "test object"}


@pytest.mark.parametrize("head", [[], [_box(0.29)], [_box(0.90, (4, 16, 55, 47))]])
def test_auto_uses_best_usable_wrist_when_head_is_missing_weak_or_on_border(monkeypatch, head):
    from harness.perceive import CoarsePerception

    calls = _stub_http(monkeypatch, iter([head, [_box(0.68)], [_box(0.75)]]))
    locator = CoarsePerception(_scene)
    anchor = locator.locate("test object")

    assert anchor.camera == "right_camera"
    assert anchor.confidence == 0.75
    assert not anchor.on_border
    assert len(calls) == 3
    assert anchor.center == pytest.approx((-0.00125, -0.00125, 0.8), abs=0.002)
    assert anchor.top_z == pytest.approx(0.80)


def test_geometry_ignores_table_and_outliers_and_logs_box(monkeypatch, tmp_path):
    from harness.monitor_runtime import MonitorConfig
    from harness.perceive import CoarsePerception
    from harness.telemetry import TelemetryRecorder

    calls = _stub_http(monkeypatch, iter([[_box(0.8)]]))
    cfg = MonitorConfig(name="test", latency_ms=0, sample_interval_ms=100, cameras=["head_camera"])
    recorder = TelemetryRecorder(str(tmp_path), {}, cfg, video=False)
    locator = CoarsePerception(_scene, recorder=recorder)
    anchor, = locator.locate_all("test object")
    assert len(calls) == 1
    assert anchor.bbox_xyxy == (28, 20, 52, 44)
    assert anchor.bottom_z == pytest.approx(0.8)  # visible surface, not inferred object thickness
    assert anchor.valid_depth_ratio == 1.0
    recorder.finish(False)
    entry, = json.loads((tmp_path / "telemetry.json").read_text())["perception"]
    assert entry["anchors"][0]["bbox_xyxy"] == [28, 20, 52, 44]
    overlay = Image.open(tmp_path / entry["image"])
    assert overlay.getpixel((28, 20)) != (30, 90, 150)


def test_thin_object_uses_depth_median_in_box_center(monkeypatch):
    from harness.perceive import CoarsePerception

    frame = _scene(thin=True)
    frame.depth_m[20, 28] = 0
    _stub_http(monkeypatch, iter([[_box(0.85)]]))
    anchor = CoarsePerception(lambda _: frame).locate("test object", camera="head_camera")
    assert anchor.center[2] == pytest.approx(0.742)
    assert anchor.top_z == pytest.approx(0.742)
    assert anchor.bottom_z == pytest.approx(0.742)
    assert anchor.valid_depth_ratio == pytest.approx(575 / 576)


def test_depth_only_fallback_separates_above_table_objects():
    from harness.perceive import CoarsePerception

    frame = _scene()
    frame.world_points[22, 30, 2] = 0.8
    frame.world_points[36:48, 59:71, 2] = 0.86
    locator = CoarsePerception(lambda _: frame)
    anchors = sorted(locator.locate_objects(), key=lambda item: item.center[0])
    assert len(anchors) == 2
    assert [anchor.center[0] for anchor in anchors] == pytest.approx([-0.00125, 0.06125])
    assert [anchor.top_z for anchor in anchors] == pytest.approx([0.80, 0.86])


def test_aloha_approach_axis_and_tcp_offset():
    def x_axis(pose):
        _, _, _, w, x, y, z = pose.to_list()
        return 1 - 2 * (y*y + z*z), 2 * (x*y + w*z), 2 * (x*z - w*y)

    pose = Pose3D.top_down(1, 2, 3, yaw=0.6)
    assert x_axis(pose) == pytest.approx((0, 0, -1))
    assert pose.tcp_position() == pytest.approx((1, 2, 2.88))
    assert x_axis(Pose3D.side_grasp(1, 2, 3, yaw=np.pi / 2)) == pytest.approx((0, 1, 0))
