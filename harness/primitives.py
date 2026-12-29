"""Policy DSL for a coding agent: PolicyContext + AST static gate (plan section 3.4)."""
from __future__ import annotations

import ast
import importlib.util
import math
from pathlib import Path
from typing import Any, Callable, Optional

from .monitor_runtime import DelayedMonitorChannel
from .perceive import CoarsePerception as _CoarsePerception
from .schemas import (
    ActResult,
    Anchor3D,
    CameraFrame,
    CoarseAnchor,
    MonitorReading,
    MonitorStatus,
    MotionSpec,
    MoveToward,
    Pose3D,
    count_oscillations,
)


class PolicyValidationError(ValueError):
    """Raised when a policy file violates the AST gate or is syntactically invalid."""


# --- AST gate -----------------------------------------------------------------------------

FORBIDDEN_MODULE_ROOTS = {
    # Pixels and model inference belong to the frozen perception infrastructure.
    "cv2",
    "PIL",
    "Pillow",
    "scipy",
    "skimage",
    "imageio",
    "torch",
    "torchvision",
    "tensorflow",
    "keras",
    "onnxruntime",
    "open3d",
    "transformers",
    # escape hatches: filesystem / network / process / dynamic import
    "os",
    "sys",
    "subprocess",
    "socket",
    "pathlib",
    "shutil",
    "glob",
    "io",
    "importlib",
    "pickle",
    "ctypes",
    "requests",
    "httpx",
    "urllib",
}
POLICY_HARNESS_MODULES = {"harness.primitives", "harness.schemas"}

FORBIDDEN_CALLS = {
    "open",
    "eval",
    "exec",
    "compile",
    "__import__",
    "input",
    "breakpoint",
    "getattr",
    "setattr",
    "delattr",
    "hasattr",
    "globals",
    "locals",
    "vars",
}


def validate_policy_source(path: str) -> None:
    """Parse policy source and enforce the plan's static constraints (raises PolicyValidationError)."""
    source = Path(path).read_text(encoding="utf-8")
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        raise PolicyValidationError(f"syntax error in policy {path}: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_MODULE_ROOTS or (root == "harness" and alias.name not in POLICY_HARNESS_MODULES):
                    raise PolicyValidationError(
                        f"line {node.lineno}: forbidden import {alias.name!r} (vision/ML/IO modules are blocked)"
                    )
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            root = module.split(".")[0]
            if node.level or root in FORBIDDEN_MODULE_ROOTS or (root == "harness" and module not in POLICY_HARNESS_MODULES):
                raise PolicyValidationError(
                    f"line {node.lineno}: forbidden import from {module!r} (vision/ML/IO modules are blocked)"
                )
        elif isinstance(node, ast.Attribute):
            if node.attr == "get_camera_frame":
                raise PolicyValidationError(f"line {node.lineno}: use semantic locate() instead of raw camera frames")
            if node.attr.startswith("_"):
                raise PolicyValidationError(
                    f"line {node.lineno}: private attribute access {node.attr!r} is forbidden"
                )
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in FORBIDDEN_CALLS:
                raise PolicyValidationError(
                    f"line {node.lineno}: forbidden call {func.id}() (policies must stay inside the DSL)"
                )
            if isinstance(func, ast.Attribute) and func.attr in FORBIDDEN_CALLS:
                raise PolicyValidationError(
                    f"line {node.lineno}: forbidden call .{func.attr}() (policies must stay inside the DSL)"
                )

    run_fn = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "run_policy":
            run_fn = node
    if run_fn is None:
        raise PolicyValidationError("policy must define top-level `def run_policy(ctx: PolicyContext, task_info: dict) -> None`")
    args = run_fn.args
    positional = list(args.posonlyargs) + list(args.args)
    if len(positional) != 2 or args.vararg is not None or args.kwarg is not None:
        raise PolicyValidationError("run_policy must take exactly two positional arguments (ctx, task_info)")


def load_policy(path: str) -> Any:
    """Validate with the AST gate, then load the module and return it."""
    validate_policy_source(path)
    module_name = f"act_until_policy_{Path(path).stem}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise PolicyValidationError(f"cannot load policy from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "run_policy", None)):
        raise PolicyValidationError("policy module does not expose callable run_policy")
    return module


# --- small quaternion helpers --------------------------------------------------------------


def _quat_from_rpy(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def _quat_mul(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _offset_pose(pose: Pose3D, dx: float, dy: float, dz: float, d_rpy: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> Pose3D:
    new_x, new_y, new_z = pose.x + dx, pose.y + dy, pose.z + dz
    if all(abs(v) < 1e-15 for v in d_rpy):
        return Pose3D(new_x, new_y, new_z, roll=pose.roll, pitch=pose.pitch, yaw=pose.yaw, quat=pose.quat)
    q_cur = pose.quat if pose.quat is not None else _quat_from_rpy(pose.roll, pose.pitch, pose.yaw)
    q_new = _quat_mul(q_cur, _quat_from_rpy(*d_rpy))
    return Pose3D.from_pose_list([new_x, new_y, new_z, *q_new])


class _NullRecorder:
    def begin_phase(self, phase_id, phase_name, kind, until=None, abort_if=None):
        pass

    def observe(self, phase_id, sim_time, ee_pose, speed, frames=None):
        pass

    def record_sample(self, phase_id, reading, frames=None):
        pass

    def record_delivery(self, phase_id, reading):
        pass

    def observe_trace(self, phase_id, points):
        pass

    def mark(self, phase_id, name, status=None, sample_time_s=None):
        pass

    def end_phase(self, phase_id, summary):
        pass


class _BasePolicyContext:
    """Shared motion + monitor primitives over a driver-like backend."""

    def __init__(
        self,
        driver: Any,
        channel: DelayedMonitorChannel,
        recorder: Any = None,
        slow_factor: float = 0.25,
    ):
        self._driver = driver
        self._channel = channel
        self._recorder = recorder if recorder is not None else _NullRecorder()
        self._slow_factor = float(slow_factor)
        self._last_render_time = -math.inf

    # ---- robot proprioception ----

    def get_ee_pose(self) -> Pose3D:
        return self._driver.get_ee_pose()

    # ---- blocking base primitives ----

    def _begin_phase(self, phase_name: str, kind: str, until: Optional[str] = None, abort_if: Optional[str] = None) -> int:
        pid = self._channel.start_phase()
        self._recorder.begin_phase(pid, phase_name, kind, until=until, abort_if=abort_if)
        return pid

    def _render_frames(self):
        frames = self._driver.render_frames()
        self._last_render_time = self._driver.now
        return frames

    def _observe(self, pid: int, speed: float, *, fresh: bool = False, periodic: bool = False) -> None:
        now = self._driver.now
        refresh = fresh or (periodic and now - self._last_render_time >= 0.10 - 1e-9)
        obs = self._channel.visible(self._render_frames()) if refresh else None
        self._recorder.observe(pid, now, self._driver.get_ee_pose(), speed, frames=obs)

    def _drive_to_end(self, pid: int, handle: Any, t0: float, max_duration_s: float = 60.0) -> tuple[bool, Optional[str]]:
        dt = self._driver.dt_sim
        while True:
            outcome = self._driver.advance(handle, dt)
            self._observe(pid, outcome.speed, periodic=True)
            if outcome.blocked:
                return False, outcome.blocked
            if outcome.done:
                return True, None
            if self._driver.now - t0 > max_duration_s:
                return False, "timeout"

    def move_to(self, pose: Pose3D, speed: float = 0.20, phase_name: str = "") -> bool:
        name = phase_name or "move_to"
        pid = self._begin_phase(name, "move")
        t0 = self._driver.now
        start_pose = self._driver.get_ee_pose()
        self._observe(pid, 0.0, fresh=True)
        handle = self._driver.plan_motion(MoveToward(pose), speed, "constant", self._slow_factor)
        max_duration = max(15.0, 3.0 * float(getattr(handle, "estimated_duration_s", 5.0)) + 5.0)
        ok, blocked = self._drive_to_end(pid, handle, t0, max_duration)
        self._observe(pid, 0.0, fresh=True)
        self._recorder.mark(pid, "settled")
        final_pose = self._driver.get_ee_pose()
        self._recorder.end_phase(
            pid,
            {
                "kind": "move",
                "stopped_by": "complete" if ok else (blocked or "limit"),
                "elapsed_s": self._driver.now - t0,
                "start_pose": start_pose.to_list(),
                "final_pose": final_pose.to_list(),
                "brake_overshoot_m": 0.0,
            },
        )
        return ok

    def move_relative(
        self,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
        d_rpy: tuple[float, float, float] = (0, 0, 0),
        speed: float = 0.08,
        phase_name: str = "",
    ) -> bool:
        target = _offset_pose(self._driver.get_ee_pose(), dx, dy, dz, tuple(d_rpy))
        return self.move_to(target, speed=speed, phase_name=phase_name or "move_relative")

    def set_gripper(self, open_ratio: float, phase_name: str = "") -> None:
        name = phase_name or "set_gripper"
        pid = self._begin_phase(name, "gripper")
        t0 = self._driver.now
        self._observe(pid, 0.0, fresh=True)
        self._driver.set_gripper(float(open_ratio), on_step=lambda: self._observe(pid, 0.0, periodic=True))
        self._observe(pid, 0.0, fresh=True)
        self._recorder.mark(pid, "settled")
        self._recorder.end_phase(
            pid,
            {
                "kind": "gripper",
                "open_ratio": float(open_ratio),
                "stopped_by": "complete",
                "elapsed_s": self._driver.now - t0,
            },
        )

    # ---- core closed-loop primitive ----

    def _sample_if_due(self, pid: int, until: str, abort_if: Optional[str], speed: float) -> Optional[MonitorReading]:
        if not self._channel.sample_due(self._driver.now):
            return None
        frames = self._render_frames()
        obs = self._channel.visible(frames)
        reading = self._channel.maybe_sample(self._driver.now, frames, until, abort_if, obs=obs)
        if reading is not None:
            self._recorder.record_sample(pid, reading, frames=obs)
            self._recorder.observe(pid, self._driver.now, self._driver.get_ee_pose(), speed, frames=obs)
        return reading

    def act_until(
        self,
        motion: MotionSpec,
        until: str,
        abort_if: Optional[str] = None,
        speed: float = 0.08,
        speed_profile: str = "constant",
        timeout_s: float = 8.0,
        phase_name: str = "",
    ) -> ActResult:
        if speed_profile not in ("constant", "fast_then_slow"):
            raise ValueError(f"unknown speed_profile: {speed_profile!r}")
        name = phase_name or "act_until"
        pid = self._begin_phase(name, "act_until", until=until, abort_if=abort_if)
        t0 = self._driver.now
        start_pose = self._driver.get_ee_pose()
        handle = self._driver.plan_motion(motion, speed, speed_profile, self._slow_factor)
        dt = self._driver.dt_sim

        delivered: list[MonitorReading] = []
        trigger_reading: Optional[MonitorReading] = None
        stopped_by = "limit"
        last_speed = 0.0

        self._sample_if_due(pid, until, abort_if, 0.0)
        while True:
            now = self._driver.now
            for reading in self._channel.poll(now):
                delivered.append(reading)
                self._recorder.record_delivery(pid, reading)
                self._recorder.observe(pid, now, self._driver.get_ee_pose(), last_speed)
                if trigger_reading is None and reading.status in (MonitorStatus.COMPLETE, MonitorStatus.ABORT):
                    trigger_reading = reading
            if trigger_reading is not None:
                stopped_by = "complete" if trigger_reading.status is MonitorStatus.COMPLETE else "abort"
                break
            if now - t0 >= timeout_s - 1e-9:
                stopped_by = "timeout"
                break
            outcome = self._driver.advance(handle, dt)
            last_speed = outcome.speed
            self._observe(pid, outcome.speed, periodic=not self._channel.sample_due(self._driver.now))
            if outcome.blocked:
                stopped_by = outcome.blocked
                break
            if outcome.done:
                stopped_by = "limit"
                break
            self._sample_if_due(pid, until, abort_if, outcome.speed)

        trigger_pose = self._driver.get_ee_pose()
        if stopped_by in ("complete", "abort") and trigger_reading is not None:
            self._observe(pid, last_speed, fresh=True)
            self._recorder.mark(pid, "trigger", status=stopped_by, sample_time_s=trigger_reading.sample_time_s)
            braked = self._driver.brake(handle, last_speed)
            final_pose = braked.final_pose
            overshoot = float(braked.overshoot_m)
            if braked.trace:
                self._recorder.observe_trace(pid, braked.trace)
        else:
            final_pose = trigger_pose
            overshoot = 0.0
        self._observe(pid, 0.0, fresh=True)
        self._recorder.mark(pid, "settled")

        elapsed = self._driver.now - t0
        probs = [r.prob for r in delivered]
        min_prob = min(probs) if probs else 1.0
        max_prob = max(probs) if probs else 0.0
        oscillation_count = count_oscillations(probs)
        unknown_ratio = (
            sum(1 for r in delivered if r.status is MonitorStatus.UNKNOWN) / len(delivered) if delivered else 0.0
        )
        result = ActResult(
            phase_id=pid,
            phase_name=name,
            stopped_by=stopped_by,
            start_pose=start_pose.to_list(),
            trigger_pose=trigger_pose.to_list(),
            final_pose=final_pose.to_list(),
            brake_overshoot_m=overshoot,
            elapsed_s=elapsed,
            num_checks=len(delivered),
            min_prob=min_prob,
            oscillation_count=oscillation_count,
        )
        self._recorder.end_phase(
            pid,
            {
                "kind": "act_until",
                "until": until,
                "abort_if": abort_if,
                "stopped_by": stopped_by,
                "brake_overshoot_m": overshoot,
                "elapsed_s": elapsed,
                "num_checks": len(delivered),
                "min_prob": min_prob,
                "max_prob": max_prob,
                "oscillation_count": oscillation_count,
                "unknown_ratio": unknown_ratio,
                "start_pose": result.start_pose,
                "trigger_pose": result.trigger_pose,
                "final_pose": result.final_pose,
                "trigger_sample_time_s": trigger_reading.sample_time_s if trigger_reading is not None else None,
                "trigger_deliver_time_s": trigger_reading.deliver_time_s if trigger_reading is not None else None,
            },
        )
        return result

    # ---- milestone checks ----

    def check(self, condition: str, phase_name: str = "") -> MonitorReading:
        name = phase_name or "check"
        pid = self._begin_phase(name, "check", until=condition)
        t0 = self._driver.now
        dt = self._driver.dt_sim
        frames = self._render_frames()
        obs = self._channel.visible(frames)
        reading = self._channel.maybe_sample(t0, frames, condition, None, obs=obs, milestone=True)
        if reading is None:
            raise RuntimeError("delayed monitor channel refused a sample at phase start")
        self._recorder.record_sample(pid, reading, frames=obs)
        self._recorder.observe(pid, t0, self._driver.get_ee_pose(), 0.0, frames=obs)
        while self._driver.now + 1e-9 < reading.deliver_time_s:
            self._driver.hold(dt)
            self._observe(pid, 0.0, periodic=True)
        for delivered in self._channel.poll(self._driver.now):
            self._recorder.record_delivery(pid, delivered)
            self._recorder.observe(pid, self._driver.now, self._driver.get_ee_pose(), 0.0)
        self._observe(pid, 0.0, fresh=True)
        self._recorder.mark(pid, "settled")
        elapsed = self._driver.now - t0
        self._recorder.end_phase(
            pid,
            {
                "kind": "check",
                "condition": condition,
                "status": reading.status.value,
                "stopped_by": reading.status.value,
                "prob": reading.prob,
                "abort_prob": reading.abort_prob,
                "sample_time_s": reading.sample_time_s,
                "deliver_time_s": reading.deliver_time_s,
                "elapsed_s": elapsed,
            },
        )
        return reading

    def require(self, condition: str, phase_name: str = "") -> bool:
        return self.check(condition, phase_name=phase_name).status is MonitorStatus.COMPLETE

    # ---- experimental switch: discrete relative visual nudge (decision point 1 A/B) ----

    def nudge_until(
        self,
        target_relation: str,
        step_m: float = 0.015,
        max_steps: int = 8,
        phase_name: str = "",
    ) -> ActResult:
        name = phase_name or "nudge_until"
        pid = self._begin_phase(name, "nudge", until=target_relation)
        t0 = self._driver.now
        dt = self._driver.dt_sim
        start_pose = self._driver.get_ee_pose()
        probs: list[float] = []
        readings: list[MonitorReading] = []
        trigger_reading: Optional[MonitorReading] = None
        stopped_by = "limit"

        def eval_relation() -> MonitorReading:
            guard = 0
            while not self._channel.sample_due(self._driver.now) and guard < 100000:
                self._driver.hold(dt)
                self._recorder.observe(pid, self._driver.now, self._driver.get_ee_pose(), 0.0)
                guard += 1
            t = self._driver.now
            frames = self._driver.render_frames()
            obs = self._channel.visible(frames)
            reading = self._channel.maybe_sample(t, frames, target_relation, None, obs=obs)
            if reading is None:
                raise RuntimeError("delayed monitor channel refused a sample while nudging")
            self._recorder.record_sample(pid, reading, frames=obs)
            self._recorder.observe(pid, t, self._driver.get_ee_pose(), 0.0, frames=obs)
            while self._driver.now + 1e-9 < reading.deliver_time_s:
                self._driver.hold(dt)
                self._recorder.observe(pid, self._driver.now, self._driver.get_ee_pose(), 0.0)
            for delivered in self._channel.poll(self._driver.now):
                self._recorder.record_delivery(pid, delivered)
                self._recorder.observe(pid, self._driver.now, self._driver.get_ee_pose(), 0.0)
            probs.append(reading.prob)
            readings.append(reading)
            return reading

        def small_move(dx: float, dy: float) -> None:
            target = _offset_pose(self._driver.get_ee_pose(), dx, dy, 0.0)
            handle = self._driver.plan_motion(MoveToward(target), 0.05, "constant", self._slow_factor)
            self._drive_to_end(pid, handle, self._driver.now, max_duration_s=10.0)

        first = eval_relation()
        if first.status is MonitorStatus.COMPLETE:
            stopped_by = "complete"
            trigger_reading = first
        else:
            best = first.prob
            directions = [(1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)]
            dir_idx = 0
            step_idx = 0
            while step_idx < max_steps and stopped_by != "complete":
                dx, dy = directions[dir_idx]
                small_move(dx * step_m, dy * step_m)
                reading = eval_relation()
                if reading.status is MonitorStatus.COMPLETE:
                    stopped_by = "complete"
                    trigger_reading = reading
                    break
                if reading.prob > best + 1e-3:
                    best = reading.prob  # keep the move and keep probing the same direction
                else:
                    small_move(-dx * step_m, -dy * step_m)  # revert and try the next direction
                    dir_idx = (dir_idx + 1) % len(directions)
                step_idx += 1

        final_pose = self._driver.get_ee_pose()
        if trigger_reading is not None:
            self._recorder.mark(pid, "trigger", status="complete", sample_time_s=trigger_reading.sample_time_s)
        self._recorder.mark(pid, "settled")
        elapsed = self._driver.now - t0
        min_prob = min(probs) if probs else 1.0
        max_prob = max(probs) if probs else 0.0
        oscillation_count = count_oscillations(probs)
        result = ActResult(
            phase_id=pid,
            phase_name=name,
            stopped_by=stopped_by,
            start_pose=start_pose.to_list(),
            trigger_pose=final_pose.to_list(),
            final_pose=final_pose.to_list(),
            brake_overshoot_m=0.0,
            elapsed_s=elapsed,
            num_checks=len(probs),
            min_prob=min_prob,
            oscillation_count=oscillation_count,
        )
        self._recorder.end_phase(
            pid,
            {
                "kind": "nudge",
                "until": target_relation,
                "stopped_by": stopped_by,
                "brake_overshoot_m": 0.0,
                "elapsed_s": elapsed,
                "num_checks": len(probs),
                "min_prob": min_prob,
                "max_prob": max_prob,
                "oscillation_count": oscillation_count,
                "unknown_ratio": (
                    sum(1 for r in readings if r.status is MonitorStatus.UNKNOWN) / len(readings) if readings else 0.0
                ),
                "start_pose": result.start_pose,
                "trigger_pose": result.trigger_pose,
                "final_pose": result.final_pose,
            },
        )
        return result


class _VisionBackendFacade:
    """Narrow gateway over RoboTwinDriver used by the vision-only PolicyContext.

    Only camera capture, arm selection, robot proprioception and motion/hold/gripper calls are
    forwarded. The driver, environment, adapter and ground-truth state are not reachable through this
    object; closures keep the bound methods private.
    """

    def __init__(self, driver: Any):
        self._capture_frame = driver.capture_frame
        self._render_frames = driver.render_frames
        self._select_arm = driver.select_arm
        self._get_arm = driver.get_arm
        self._get_ee_pose = driver.get_ee_pose
        self._plan_motion = driver.plan_motion
        self._advance = driver.advance
        self._brake = driver.brake
        self._hold = driver.hold
        self._set_gripper = driver.set_gripper
        self._dt_sim = float(driver.dt_sim)
        self._now_fn = lambda: float(driver.now)

    @property
    def dt_sim(self) -> float:
        return self._dt_sim

    @property
    def now(self) -> float:
        return self._now_fn()

    def capture_frame(self, camera: str = "head_camera") -> CameraFrame:
        return self._capture_frame(camera)

    def render_frames(self):
        return self._render_frames()

    def select_arm(self, arm: str) -> None:
        return self._select_arm(arm)

    def get_arm(self) -> str:
        return self._get_arm()

    def get_ee_pose(self) -> Pose3D:
        return self._get_ee_pose()

    def plan_motion(self, *args: Any, **kwargs: Any) -> Any:
        return self._plan_motion(*args, **kwargs)

    def advance(self, *args: Any, **kwargs: Any) -> Any:
        return self._advance(*args, **kwargs)

    def brake(self, *args: Any, **kwargs: Any) -> Any:
        return self._brake(*args, **kwargs)

    def hold(self, *args: Any, **kwargs: Any) -> Any:
        return self._hold(*args, **kwargs)

    def set_gripper(self, *args: Any, **kwargs: Any) -> Any:
        return self._set_gripper(*args, **kwargs)


class PolicyContext(_BasePolicyContext):
    """Vision-only API surface exposed to agent-authored `policy_v{k}.py` programs.

    Perception exposes coarse RGB-D anchors; frame capture stays inside the harness.
    """

    def __init__(
        self,
        driver: Any,
        channel: DelayedMonitorChannel,
        recorder: Any = None,
        slow_factor: float = 0.25,
        *,
        perceive_cfg: Optional[dict] = None,
    ):
        super().__init__(_VisionBackendFacade(driver), channel, recorder, slow_factor)
        self._perception = _CoarsePerception(
            self._driver.capture_frame, perceive_cfg, recorder, now=lambda: self._driver.now,
        )

    def locate(self, query: str, camera: str = "auto") -> Optional[CoarseAnchor]:
        return self._perception.locate(query, camera)

    def locate_all(self, query: str, camera: str = "auto") -> list[CoarseAnchor]:
        return self._perception.locate_all(query, camera)

    def locate_objects(self, camera: str = "auto") -> list[CoarseAnchor]:
        return self._perception.locate_objects(camera)

    def select_arm(self, arm: str) -> None:
        """Select the active arm ('left' or 'right'); call before get_ee_pose()/motion primitives."""
        if arm not in ("left", "right"):
            raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")
        self._driver.select_arm(arm)

    def get_arm(self) -> str:
        """Return the currently selected arm."""
        return self._driver.get_arm()


class LegacyGTContext(_BasePolicyContext):
    """Legacy operator-only context that still exposes simulator-truth locate().

    Kept solely for legacy unit tests. The runner and agent workspace never instantiate this class.
    """

    def locate(self, obj_name: str) -> Anchor3D:
        return self._driver.locate(obj_name)
