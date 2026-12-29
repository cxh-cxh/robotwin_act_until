import math
from pathlib import Path

import numpy as np
import pytest

from harness.monitor_runtime import DelayedMonitorChannel, HumanMonitor, MonitorConfig
from harness.primitives import (
    LegacyGTContext,
    PolicyContext,
    PolicyValidationError,
    load_policy,
    validate_policy_source,
)
from harness.schemas import (
    ActResult,
    Anchor3D,
    BrakeOutcome,
    CameraFrame,
    MonitorReading,
    MonitorStatus,
    MoveToward,
    Pose3D,
    StepOutcome,
    Translate,
    resolve_motion,
)
from harness.telemetry import TelemetryRecorder


# --------------------------------------------------------------------------- helpers


class FakeHandle:
    def __init__(self, direction, total_dist, speed, profile, slow_factor=0.25):
        self.direction = direction
        self.total_dist = float(total_dist)
        self.speed = float(speed)
        self.profile = profile
        self.slow_factor = slow_factor
        self.s = 0.0

    def speed_at(self, s):
        if self.profile == "fast_then_slow" and self.total_dist > 0:
            knee = 0.7 * self.total_dist
            if s > knee:
                frac = min(1.0, (s - knee) / max(self.total_dist - knee, 1e-9))
                return self.speed * (1.0 - frac * (1.0 - self.slow_factor))
        return self.speed


class FakeDriver:
    dt_sim = 0.02
    a_max = 0.5
    settle_ticks = 4

    def __init__(self, ee=(0.0, 0.0, 0.30), objects=None):
        self.now = 0.0
        self._ee = list(ee)
        self.objects = objects or {}
        self.gripper = 1.0
        self.advance_calls = 0

    def get_ee_pose(self):
        return Pose3D(*self._ee)

    def locate(self, name):
        return self.objects[name]

    def select_arm(self, arm):
        self.selected_arm = arm

    def get_arm(self):
        return getattr(self, "selected_arm", "right")

    def capture_frame(self, camera="head_camera"):
        return CameraFrame(
            camera=camera,
            rgb=np.zeros((4, 4, 3), dtype=np.uint8),
            depth_m=np.zeros((4, 4), dtype=np.float32),
            intrinsic=np.eye(3, dtype=np.float64),
            extrinsic_cv=np.eye(4, dtype=np.float64),
            cam2world_gl=np.eye(4, dtype=np.float64),
            world_points=np.zeros((4, 4, 3), dtype=np.float32),
        )

    def plan_motion(self, motion, speed, profile, slow_factor=0.25):
        direction, total = resolve_motion(motion, self._ee)
        return FakeHandle(direction, total, speed, profile, slow_factor)

    def advance(self, handle, dt):
        self.advance_calls += 1
        v = handle.speed_at(handle.s)
        remaining = handle.total_dist - handle.s
        step = min(v * dt, remaining)
        for i in range(3):
            self._ee[i] += handle.direction[i] * step
        handle.s += step
        self.now += dt
        done = handle.s >= handle.total_dist - 1e-12
        return StepOutcome(s=handle.s, speed=v, done=done)

    def brake(self, handle, v_cur):
        trigger = list(self._ee)
        v = float(v_cur)
        trace = []
        while v > 1e-12:
            v = max(0.0, v - self.a_max * self.dt_sim)
            if v <= 0:
                break
            for i in range(3):
                self._ee[i] += handle.direction[i] * v * self.dt_sim
            self.now += self.dt_sim
            trace.append({"t": self.now, "ee": self.get_ee_pose().to_list(), "speed": v})
        for _ in range(self.settle_ticks):
            self.now += self.dt_sim
            trace.append({"t": self.now, "ee": self.get_ee_pose().to_list(), "speed": 0.0})
        final = self.get_ee_pose()
        overshoot = math.dist(trigger, self._ee)
        return BrakeOutcome(final_pose=final, overshoot_m=overshoot, trace=trace)

    def hold(self, dt):
        self.now += dt
        return self.get_ee_pose()

    def set_gripper(self, ratio, *, on_step=None):
        self.gripper = float(ratio)
        self.now += self.dt_sim
        if on_step is not None:
            on_step()
        return [{"t": self.now, "ee": self.get_ee_pose().to_list(), "speed": 0.0}]

    def render_frames(self):
        return {
            "head": np.zeros((24, 32, 3), dtype=np.uint8),
            "wrist": np.zeros((24, 32, 3), dtype=np.uint8),
        }


class SpyRecorder:
    def __init__(self):
        self.phases = []
        self.current = None
        self.calls = []

    def begin_phase(self, phase_id, phase_name, kind, until=None, abort_if=None):
        self.current = {
            "phase_id": phase_id,
            "phase_name": phase_name,
            "kind": kind,
            "until": until,
            "abort_if": abort_if,
            "trajectory": [],
            "samples": [],
            "delivered": [],
            "sample_frames": {},
            "events": [],
            "summary": None,
        }
        self.phases.append(self.current)

    def observe(self, phase_id, sim_time, ee_pose, speed, frames=None):
        assert phase_id == self.current["phase_id"]
        self.current["trajectory"].append({"t": sim_time, "ee": ee_pose.to_list()[:3], "speed": speed})

    def record_sample(self, phase_id, reading, frames=None):
        self.current["samples"].append(reading)
        if frames is not None:
            self.current["sample_frames"][round(reading.sample_time_s, 6)] = frames

    def record_delivery(self, phase_id, reading):
        self.current["delivered"].append(reading)

    def observe_trace(self, phase_id, points):
        self.current["trajectory"].extend(points)

    def mark(self, phase_id, name, status=None, sample_time_s=None):
        self.current["events"].append({"name": name, "status": status, "sample_time_s": sample_time_s})

    def end_phase(self, phase_id, summary):
        self.current["summary"] = summary


class ScriptedBackend:
    """Returns a scripted list of (status, prob, abort_prob) per call (last item repeats)."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0

    def query(self, frames, until_cond, abort_cond, phase_id, sample_time_s):
        idx = min(self.calls, len(self.script) - 1)
        status, prob, abort_prob = self.script[idx]
        self.calls += 1
        return MonitorReading(
            phase_id=phase_id,
            condition=until_cond,
            sample_time_s=sample_time_s,
            deliver_time_s=0.0,
            status=status,
            prob=prob,
            abort_prob=abort_prob,
        )


class PositionBackend:
    """Probability peaks when the EE xy is near a target xy (reads FakeDriver directly)."""

    def __init__(self, driver, target_xy, th_complete=0.65):
        self.driver = driver
        self.target_xy = target_xy
        self.th_complete = th_complete

    def query(self, frames, until_cond, abort_cond, phase_id, sample_time_s):
        ee = self.driver.get_ee_pose()
        d = math.hypot(ee.x - self.target_xy[0], ee.y - self.target_xy[1])
        prob = max(0.02, min(0.95, 1.0 - d / 0.05))
        status = MonitorStatus.COMPLETE if prob >= self.th_complete else MonitorStatus.CONTINUE
        return MonitorReading(
            phase_id=phase_id,
            condition=until_cond,
            sample_time_s=sample_time_s,
            deliver_time_s=0.0,
            status=status,
            prob=prob,
            abort_prob=0.0,
        )


def make_ctx(script, latency_ms=60, sample_interval_ms=20, th_complete=0.65, th_conf=0.55):
    driver = FakeDriver()
    cfg = MonitorConfig(
        name="test",
        latency_ms=latency_ms,
        sample_interval_ms=sample_interval_ms,
        cameras=["head"],
        resolution=(16, 12),
        th_complete=th_complete,
        th_abort=th_complete,
        th_conf=th_conf,
    )
    backend = ScriptedBackend(script)
    channel = DelayedMonitorChannel(backend, cfg)
    recorder = SpyRecorder()
    ctx = LegacyGTContext(driver, channel, recorder)
    return ctx, driver, backend, recorder


# --------------------------------------------------------------------------- AST gate

FORBIDDEN_SOURCES = [
    "import cv2\ndef run_policy(ctx, task_info): pass\n",
    "from PIL import Image\ndef run_policy(ctx, task_info): pass\n",
    "from scipy import ndimage\ndef run_policy(ctx, task_info): pass\n",
    "import skimage\ndef run_policy(ctx, task_info): pass\n",
    "from harness import robotwin_env\ndef run_policy(ctx, task_info): pass\n",
    "from harness.perceive import CoarsePerception\ndef run_policy(ctx, task_info): pass\n",
    "def run_policy(ctx, task_info): ctx.get_camera_frame()\n",
    "import torch\nfrom harness.primitives import PolicyContext\ndef run_policy(ctx, task_info):\n    pass\n",
    "import tensorflow\nfrom harness.primitives import PolicyContext\ndef run_policy(ctx, task_info):\n    pass\n",
    "from transformers import AutoModel\nfrom harness.primitives import PolicyContext\ndef run_policy(ctx, task_info):\n    pass\n",
    "import os\nfrom harness.primitives import PolicyContext\ndef run_policy(ctx, task_info):\n    pass\n",
    "from harness.primitives import PolicyContext\ndef run_policy(ctx, task_info):\n    ctx._driver.move()\n",
    "from harness.primitives import PolicyContext\ndef run_policy(ctx, task_info):\n    x = ctx.__class__\n",
    "from harness.primitives import PolicyContext\ndef run_policy(ctx, task_info):\n    open('/tmp/x', 'w')\n",
    "from harness.primitives import PolicyContext\ndef run_policy(ctx, task_info):\n    eval('1+1')\n",
    "from harness.primitives import PolicyContext\ndef run_policy(ctx, task_info):\n    getattr(ctx, '_driver')\n",
]


@pytest.mark.parametrize("source", FORBIDDEN_SOURCES)
def test_ast_gate_rejects_forbidden_policy_source(tmp_path, source):
    path = tmp_path / "policy.py"
    path.write_text(source, encoding="utf-8")
    with pytest.raises(PolicyValidationError):
        validate_policy_source(str(path))


def test_ast_gate_requires_run_policy_with_two_positional_args(tmp_path):
    cases = [
        "x = 1\n",
        "from harness.primitives import PolicyContext\ndef run_policy(ctx):\n    pass\n",
        "from harness.primitives import PolicyContext\ndef run_policy(ctx, task_info, extra):\n    pass\n",
        "from harness.primitives import PolicyContext\ndef run_policy(*args):\n    pass\n",
    ]
    for i, source in enumerate(cases):
        path = tmp_path / f"bad_{i}.py"
        path.write_text(source, encoding="utf-8")
        with pytest.raises(PolicyValidationError):
            validate_policy_source(str(path))


def test_ast_gate_accepts_well_formed_policy_with_helpers(tmp_path):
    source = (
        "import math\n"
        "from harness.schemas import Translate\n"
        "from harness.primitives import PolicyContext\n\n"
        "def _helper(a, b):\n"
        "    return math.sqrt(a * a + b * b)\n\n"
        "def run_policy(ctx: PolicyContext, task_info: dict) -> None:\n"
        "    anchor = ctx.locate(task_info['target'])\n"
        "    ctx.select_arm('right')\n"
        "    ctx.move_relative(dx=0.02, speed=0.2, phase_name='side')\n"
    )
    path = tmp_path / "ok.py"
    path.write_text(source, encoding="utf-8")
    validate_policy_source(str(path))
    module = load_policy(str(path))
    assert callable(module.run_policy)


def test_load_policy_validates_before_executing(tmp_path):
    marker = tmp_path / "executed.txt"
    source = (
        "from harness.primitives import PolicyContext\n"
        f"open({str(marker)!r}, 'w').write('x')\n"
        "def run_policy(ctx, task_info):\n"
        "    pass\n"
    )
    path = tmp_path / "evil.py"
    path.write_text(source, encoding="utf-8")
    with pytest.raises(PolicyValidationError):
        load_policy(str(path))
    assert not marker.exists()


# --------------------------------------------------------------------------- primitives


def test_move_to_reaches_target_and_records_phase():
    ctx, driver, _, recorder = make_ctx([(MonitorStatus.CONTINUE, 0.1, 0.0)])
    ok = ctx.move_to(Pose3D(0.05, 0.0, 0.30), speed=0.2, phase_name="side_step")
    assert ok is True
    pose = driver.get_ee_pose()
    assert pose.x == pytest.approx(0.05, abs=1e-6)
    assert recorder.current["kind"] == "move"
    assert recorder.current["phase_name"] == "side_step"
    assert recorder.current["summary"]["stopped_by"] == "complete"


def test_move_relative_offsets_position_and_preserves_orientation():
    ctx, driver, _, _ = make_ctx([(MonitorStatus.CONTINUE, 0.1, 0.0)])
    assert ctx.move_relative(dx=0.02, dy=-0.01, dz=0.03, speed=0.1) is True
    pose = driver.get_ee_pose()
    assert (pose.x, pose.y, pose.z) == pytest.approx((0.02, -0.01, 0.33), abs=1e-6)


def test_act_until_complete_triggers_braking_and_records_overshoot():
    # triggers on 4th delivered reading, well before the 1 m limit
    script = [
        (MonitorStatus.CONTINUE, 0.2, 0.0),
        (MonitorStatus.CONTINUE, 0.3, 0.0),
        (MonitorStatus.COMPLETE, 0.8, 0.0),
    ]
    ctx, driver, backend, recorder = make_ctx(script, latency_ms=60, sample_interval_ms=20)
    result = ctx.act_until(
        Translate(axis="down", max_dist=1.0),
        until="contact",
        speed=0.2,
        timeout_s=5.0,
        phase_name="descend",
    )
    assert isinstance(result, ActResult)
    assert result.stopped_by == "complete"
    assert result.phase_name == "descend"
    assert result.phase_id == 1
    trigger_z = result.trigger_pose[2]
    final_z = result.final_pose[2]
    assert trigger_z < 0.30
    assert final_z < trigger_z
    assert result.brake_overshoot_m == pytest.approx(trigger_z - final_z, abs=1e-6)
    assert result.brake_overshoot_m > 0.005
    assert result.num_checks >= 3
    assert result.min_prob == pytest.approx(0.2)
    assert result.elapsed_s > 0
    summary = recorder.current["summary"]
    assert summary["stopped_by"] == "complete"
    assert summary["max_prob"] == pytest.approx(0.8)
    events = [e["name"] for e in recorder.current["events"]]
    assert events == ["trigger", "settled"]
    assert any(s.status is MonitorStatus.COMPLETE for s in recorder.current["delivered"])


def test_act_until_abort_stops_and_brakes():
    script = [(MonitorStatus.CONTINUE, 0.1, 0.0), (MonitorStatus.ABORT, 0.1, 0.9)]
    ctx, driver, _, _ = make_ctx(script, latency_ms=60, sample_interval_ms=20)
    result = ctx.act_until(Translate(axis="down", max_dist=1.0), until="ok", abort_if="bad", speed=0.2, timeout_s=5.0)
    assert result.stopped_by == "abort"
    assert result.final_pose[2] < result.trigger_pose[2]


def test_act_until_timeout_has_no_overshoot():
    ctx, driver, _, _ = make_ctx([(MonitorStatus.CONTINUE, 0.1, 0.0)])
    result = ctx.act_until(Translate(axis="down", max_dist=5.0), until="never", speed=0.1, timeout_s=0.2)
    assert result.stopped_by == "timeout"
    assert result.brake_overshoot_m == 0.0
    assert result.elapsed_s == pytest.approx(0.2, abs=0.05)


def test_act_until_limit_when_path_ends_first():
    ctx, driver, _, _ = make_ctx([(MonitorStatus.CONTINUE, 0.1, 0.0)])
    result = ctx.act_until(Translate(axis="down", max_dist=0.04), until="never", speed=0.2, timeout_s=5.0)
    assert result.stopped_by == "limit"
    assert result.final_pose[2] == pytest.approx(0.26, abs=1e-6)
    assert result.brake_overshoot_m == 0.0


def test_act_until_fast_then_slow_profile_reduces_final_speed():
    ctx, driver, _, _ = make_ctx([(MonitorStatus.CONTINUE, 0.1, 0.0)])
    handle = driver.plan_motion(Translate(axis="down", max_dist=0.2), 0.2, "fast_then_slow")
    assert handle.speed_at(0.05) == pytest.approx(0.2)
    assert handle.speed_at(0.14) == pytest.approx(0.2)
    assert handle.speed_at(0.17) == pytest.approx(0.2 * (1.0 - 0.5 * 0.75))
    assert handle.speed_at(0.20) == pytest.approx(0.2 * 0.25)


def test_act_until_counts_oscillations_unknown_ratio_and_stats():
    script = [
        (MonitorStatus.CONTINUE, 0.2, 0.0),
        (MonitorStatus.CONTINUE, 0.6, 0.0),
        (MonitorStatus.CONTINUE, 0.3, 0.0),
        (MonitorStatus.UNKNOWN, 0.5, 0.5),
        (MonitorStatus.COMPLETE, 0.75, 0.0),
    ]
    ctx, driver, backend, recorder = make_ctx(script, latency_ms=40, sample_interval_ms=20)
    result = ctx.act_until(Translate(axis="down", max_dist=1.0), until="ok", speed=0.2, timeout_s=5.0)
    assert result.stopped_by == "complete"
    summary = recorder.current["summary"]
    delivered = [s.prob for s in recorder.current["delivered"]]
    assert result.num_checks == len(delivered) == 5
    assert result.min_prob == pytest.approx(min(delivered))
    assert result.oscillation_count == summary["oscillation_count"] == 2
    assert summary["unknown_ratio"] == pytest.approx(1 / 5)


def test_check_blocks_for_virtual_latency_and_require_maps_status():
    ctx, driver, backend, recorder = make_ctx([(MonitorStatus.COMPLETE, 0.9, 0.0)], latency_ms=300)
    t0 = driver.now
    reading = ctx.check("cup is lifted", phase_name="verify_grasp")
    assert reading.status is MonitorStatus.COMPLETE
    assert reading.deliver_time_s - reading.sample_time_s == pytest.approx(0.3)
    assert driver.now - t0 == pytest.approx(0.3, abs=1e-6)
    assert recorder.current["kind"] == "check"
    assert recorder.current["summary"]["status"] == "complete"
    assert ctx.require("cup is lifted") is True

    ctx2, _, _, _ = make_ctx([(MonitorStatus.CONTINUE, 0.1, 0.0)], latency_ms=50)
    assert ctx2.require("cup is lifted") is False


def test_set_gripper_records_phase_and_trace():
    ctx, driver, _, recorder = make_ctx([(MonitorStatus.CONTINUE, 0.1, 0.0)])
    ctx.set_gripper(0.0, phase_name="close_gripper")
    assert driver.gripper == 0.0
    assert recorder.current["kind"] == "gripper"
    assert recorder.current["summary"]["open_ratio"] == 0.0
    assert recorder.current["trajectory"][-1]["t"] == driver.now


def test_nudge_until_converges_along_x_with_scalar_probability():
    driver = FakeDriver(ee=(0.0, 0.0, 0.30))
    target = (0.02, 0.0)
    driver._ee[0] = -0.02  # starts 2 cm off in -x (need to move +x)
    cfg = MonitorConfig(name="t", latency_ms=40, sample_interval_ms=20, cameras=["head"], resolution=(16, 12), th_complete=0.65, th_conf=0.55)
    channel = DelayedMonitorChannel(PositionBackend(driver, target), cfg)
    recorder = SpyRecorder()
    ctx = LegacyGTContext(driver, channel, recorder)
    result = ctx.nudge_until("gripper centered directly above cup", step_m=0.015, max_steps=8, phase_name="align")
    assert result.stopped_by == "complete"
    assert math.hypot(driver.get_ee_pose().x - target[0], driver.get_ee_pose().y - target[1]) < 0.016
    assert result.num_checks <= 9
    assert result.brake_overshoot_m == 0.0
    assert recorder.current["kind"] == "nudge"


def test_nudge_until_reverts_wrong_direction_and_moves_along_y():
    driver = FakeDriver(ee=(0.0, -0.02, 0.30))
    target = (0.0, 0.0)
    cfg = MonitorConfig(name="t", latency_ms=40, sample_interval_ms=20, cameras=["head"], resolution=(16, 12), th_complete=0.65, th_conf=0.55)
    channel = DelayedMonitorChannel(PositionBackend(driver, target), cfg)
    ctx = LegacyGTContext(driver, channel, SpyRecorder())
    result = ctx.nudge_until("gripper centered directly above cup", step_m=0.015, max_steps=8)
    assert result.stopped_by == "complete"
    assert math.hypot(driver.get_ee_pose().x - target[0], driver.get_ee_pose().y - target[1]) < 0.016
    assert result.oscillation_count >= 0


def test_vision_policy_context_exposes_semantic_perception_and_arm_only():
    driver = FakeDriver()
    cfg = MonitorConfig(name="t", latency_ms=40, sample_interval_ms=20, cameras=["head"], resolution=(16, 12))
    ctx = PolicyContext(driver, DelayedMonitorChannel(ScriptedBackend([(MonitorStatus.CONTINUE, 0.1, 0.0)]), cfg))
    assert ctx.locate_objects() == []
    assert not hasattr(ctx, "get_camera_frame")
    # the policy-facing backend facade must not carry env/adapter/GT locate paths
    for leaked in ("env", "adapter", "locate", "objects", "evaluate_condition", "task_success", "_gt_state"):
        assert not hasattr(ctx._driver, leaked), leaked
    ctx.select_arm("left")
    assert ctx.get_arm() == "left" and driver.selected_arm == "left"
    with pytest.raises(ValueError):
        ctx.select_arm("both")


def test_vision_act_keyframes_capture_sample_delivery_and_brake_separately(tmp_path):
    driver = FakeDriver()
    driver.render_frames = lambda: {"head": np.full((12, 16, 3), round(driver.now * 100), np.uint8)}
    cfg = MonitorConfig(name="test", latency_ms=60, sample_interval_ms=200, cameras=["head"], resolution=(16, 12))
    recorder = TelemetryRecorder(str(tmp_path), {}, cfg, video=False)
    backend = ScriptedBackend([(MonitorStatus.COMPLETE, 0.95, 0.05)])
    ctx = PolicyContext(driver, DelayedMonitorChannel(backend, cfg), recorder)

    result = ctx.act_until(Translate(axis="down"), "contact", speed=0.2)

    assert result.stopped_by == "complete"
    assert result.brake_overshoot_m > 0
    frames = recorder.phases[0]["_kf_frames"]
    assert frames["trigger_sample"]["head"][0, 0, 0] == 0
    assert frames["trigger_deliver"]["head"][0, 0, 0] == 6
    assert frames["settled"]["head"][0, 0, 0] == round(driver.now * 100)
    assert frames["settled"]["head"][0, 0, 0] > 6


def test_blocking_motion_renders_before_settled(tmp_path):
    driver = FakeDriver()
    render_times = []

    def render():
        render_times.append(driver.now)
        return {"head": np.full((12, 16, 3), len(render_times), np.uint8)}

    driver.render_frames = render
    cfg = MonitorConfig(name="test", latency_ms=0, sample_interval_ms=500, cameras=["head"])
    recorder = TelemetryRecorder(str(tmp_path), {}, cfg, video=False)
    ctx = PolicyContext(driver, DelayedMonitorChannel(ScriptedBackend([]), cfg), recorder)
    assert ctx.move_to(Pose3D(0.10, 0.0, 0.30), speed=0.2)
    assert len(render_times) >= 5
    assert render_times[-1] == driver.now
    ctx.set_gripper(0.0)
    assert render_times[-1] == driver.now
    assert recorder.phases[-1]["_kf_frames"]["settled"]["head"][0, 0, 0] == len(render_times)


def test_human_milestones_clear_latched_input_and_use_long_timeout():
    class HumanInput:
        def __init__(self):
            self.pending = MonitorStatus.COMPLETE
            self.requests = []

        def clear_pending(self):
            self.pending = None

        def decide(self, frames, until, abort, *, timeout_s=1.0, default_status=MonitorStatus.CONTINUE):
            self.requests.append((timeout_s, default_status))
            return self.pending or default_status

    human = HumanInput()
    cfg = MonitorConfig(name="test", latency_ms=200, sample_interval_ms=250, cameras=["head"],
                        extra={"check_timeout_ms": 8500})
    backend = HumanMonitor(cfg, human.decide, milestone_input_fn=human.decide, clear_pending=human.clear_pending)
    ctx = PolicyContext(FakeDriver(), DelayedMonitorChannel(backend, cfg))
    assert ctx.check("still held").status is MonitorStatus.UNKNOWN
    human.pending = MonitorStatus.COMPLETE
    assert ctx.require("still held") is False
    assert human.requests == [(8.5, MonitorStatus.UNKNOWN), (8.5, MonitorStatus.UNKNOWN)]
