import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from harness.monitor_runtime import MonitorConfig
from harness.schemas import MonitorReading, MonitorStatus, Pose3D
from harness.telemetry import TelemetryRecorder, _sanitize


def make_cfg():
    return MonitorConfig(
        name="monitor_fast_dual",
        latency_ms=30,
        sample_interval_ms=30,
        cameras=["head", "wrist"],
        resolution=(32, 24),
    )


def obs(seed=0):
    return {
        "head": np.full((24, 32, 3), 100 + seed, dtype=np.uint8),
        "wrist": np.full((24, 32, 3), 180 + seed, dtype=np.uint8),
    }


def reading(pid=1, t=0.0, deliver=0.03, status=MonitorStatus.COMPLETE, prob=0.85, abort=0.02):
    return MonitorReading(
        phase_id=pid,
        condition="gripper straddles rim",
        sample_time_s=t,
        deliver_time_s=deliver,
        status=status,
        prob=prob,
        abort_prob=abort,
        raw_output="B=0.85",
    )


def make_recorder(tmp_path, video=True):
    meta = {
        "task": "place_empty_cup",
        "seed": 0,
        "exp_id": "exp0",
        "policy": "policies/place_empty_cup/policy_v0.py",
        "monitor": make_cfg().to_dict(),
    }
    return TelemetryRecorder(str(tmp_path / "run"), meta=meta, monitor_cfg=make_cfg(), video=video, fps=10)


def run_monitor_phase(rec, pid=1, name="descend to grasp"):
    rec.begin_phase(pid, name, "act_until", until="gripper straddles rim", abort_if="cup tipped")
    rec.observe(pid, 0.0, Pose3D(0, 0, 0.30), 0.0, frames=obs(0))
    r = reading(pid, 0.0, 0.03, MonitorStatus.COMPLETE, 0.85)
    rec.record_sample(pid, r, frames=obs(0))
    rec.observe(pid, 0.03, Pose3D(0, 0, 0.296), 0.08)
    rec.record_delivery(pid, r)
    rec.mark(pid, "trigger", status="complete", sample_time_s=0.0)
    rec.observe_trace(
        pid,
        [
            {"t": 0.05, "ee": [0, 0, 0.29], "speed": 0.06},
            {"t": 0.09, "ee": [0, 0, 0.288], "speed": 0.0},
        ],
    )
    rec.mark(pid, "settled")
    rec.end_phase(
        pid,
        {
            "kind": "act_until",
            "stopped_by": "complete",
            "brake_overshoot_m": 0.008,
            "elapsed_s": 0.09,
            "num_checks": 1,
            "min_prob": 0.85,
            "max_prob": 0.85,
            "oscillation_count": 0,
            "unknown_ratio": 0.0,
        },
    )


def test_sanitize_strips_path_and_spaces():
    assert _sanitize("descend to grasp/a b") == "descend_to_grasp_a_b"
    assert "/" not in _sanitize("../../etc/passwd")


def test_recorder_writes_telemetry_meta_feedback_and_video(tmp_path):
    rec = make_recorder(tmp_path, video=True)
    run_monitor_phase(rec)
    rec.finish(success=True, extra={"episode_time_s": 0.09, "task_success": True})
    out = tmp_path / "run"
    for name in ["telemetry.json", "meta.json", "human_feedback.md", "video_hud.mp4"]:
        assert (out / name).exists(), name

    telemetry = json.loads((out / "telemetry.json").read_text(encoding="utf-8"))
    assert telemetry["success"] is True
    assert telemetry["task"] == "place_empty_cup"
    assert len(telemetry["phases"]) == 1
    phase = telemetry["phases"][0]
    assert phase["phase_name"] == "descend to grasp"
    assert phase["summary"]["stopped_by"] == "complete"
    assert phase["summary"]["brake_overshoot_m"] == pytest.approx(0.008)
    assert phase["samples"][0]["delivered"] is True
    assert phase["samples"][0]["prob"] == pytest.approx(0.85)
    assert len(phase["trajectory"]) >= 4
    assert phase["keyframe_events"]["trigger_sample_time_s"] == pytest.approx(0.0)
    assert telemetry["probe_history"][0]["prob"] == pytest.approx(0.85)

    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["success"] is True
    assert meta["seed"] == 0
    assert meta["monitor"]["name"] == "monitor_fast_dual"
    assert meta["episode_time_s"] == pytest.approx(0.09)

    feedback = (out / "human_feedback.md").read_text(encoding="utf-8")
    assert "place_empty_cup" in feedback and "exp0" in feedback
    assert "三路归因" in feedback
    assert "视野" in feedback or "①" in feedback

    video = (out / "video_hud.mp4").read_bytes()
    assert len(video) > 1000
    assert video[4:8] == b"ftyp"


def test_keyframe_mosaic_created_for_monitor_phase(tmp_path):
    rec = make_recorder(tmp_path, video=False)
    run_monitor_phase(rec, pid=1, name="descend to grasp")
    rec.finish(success=False)
    kf_dir = tmp_path / "run" / "keyframes"
    files = sorted(p.name for p in kf_dir.glob("*.png"))
    assert files == ["phase_01_descend_to_grasp.png"]
    img = Image.open(kf_dir / files[0])
    assert img.size[0] >= 600 and img.size[1] >= 400


def test_recorder_without_video_skips_mp4_and_move_phase_has_no_keyframe(tmp_path):
    rec = make_recorder(tmp_path, video=False)
    rec.begin_phase(1, "move_above_cup", "move")
    rec.observe(1, 0.0, Pose3D(0, 0, 0.30), 0.0)
    rec.observe(1, 0.01, Pose3D(0, 0, 0.25), 0.2)
    rec.mark(1, "settled")
    rec.end_phase(1, {"kind": "move", "stopped_by": "complete", "elapsed_s": 0.01})
    run_monitor_phase(rec, pid=2, name="descend_to_grasp")
    rec.finish(success=False)
    out = tmp_path / "run"
    assert not (out / "video_hud.mp4").exists()
    telemetry = json.loads((out / "telemetry.json").read_text(encoding="utf-8"))
    assert [p["phase_id"] for p in telemetry["phases"]] == [1, 2]
    files = sorted(p.name for p in (out / "keyframes").glob("*.png"))
    assert files == ["phase_02_descend_to_grasp.png"]
