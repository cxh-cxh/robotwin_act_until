"""RoboTwin 2.0 driver: interruptible waypoint stepping, virtual clock, physical braking ramp.

Interfaces consumed by PolicyContext (plan sections 3.2 / 3.4):
  now, dt_sim, get_ee_pose(), locate(name), plan_motion(motion, speed, profile, slow_factor),
  advance(handle, dt), brake(handle, v_cur), hold(dt), set_gripper(ratio), render_frames()
plus ground-truth hooks used by the monitor backends:
  evaluate_condition(cond), visibility(cameras, cond), task_success(), get_task_info()
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from .schemas import Anchor3D, BrakeOutcome, MotionSpec, MoveToward, Pose3D, StepOutcome, resolve_motion


def target_pose7(base_pose7, direction, dist: float, motion: MotionSpec) -> list[float]:
    """Cartesian target for plan_path: shifted position + orientation (MoveToward target quat or current)."""
    if isinstance(motion, MoveToward) and hasattr(motion.target, "to_list"):
        quat = [float(v) for v in motion.target.to_list()[3:7]]
    elif isinstance(motion, MoveToward) and isinstance(motion.target, (list, tuple)) and len(motion.target) >= 7:
        quat = [float(v) for v in motion.target[3:7]]
    else:
        quat = [float(v) for v in base_pose7[3:7]]
    pos = [float(base_pose7[i] + direction[i] * dist) for i in range(3)]
    return pos + quat


def brake_speed_profile(v_cur: float, a_max: float, dt: float) -> list[float]:
    """Commanded speeds on consecutive braking ticks: v_k = v_cur - k*a_max*dt > 0."""
    speeds: list[float] = []
    k = 1
    while True:
        v = v_cur - k * a_max * dt
        if v <= 0:
            break
        speeds.append(v)
        k += 1
    return speeds


@dataclass
class _RTMotionHandle:
    arm: str
    direction: tuple[float, float, float]
    intended_dist: float
    planned_dist: float
    speed: float
    profile: str
    slow_factor: float
    nominal_speed: float
    path_pos: Optional[np.ndarray] = None  # (N, 6) joint positions
    path_vel: Optional[np.ndarray] = None  # (N, 6) joint velocities
    dt_sim: float = 0.004
    zero: bool = False
    infeasible: bool = False
    # runtime progress
    idx: float = 0.0
    last_speed: float = 0.0
    last_q: Optional[np.ndarray] = None
    last_dq: Optional[np.ndarray] = None

    @property
    def total_dist(self) -> float:
        return float(self.planned_dist)

    def speed_at(self, s: float) -> float:
        return self.v_cmd(s)

    def v_cmd(self, s: float) -> float:
        if self.profile == "fast_then_slow" and self.planned_dist > 0:
            knee = 0.7 * self.planned_dist
            if s > knee:
                frac = min(1.0, (s - knee) / max(self.planned_dist - knee, 1e-9))
                return self.speed * (1.0 - frac * (1.0 - self.slow_factor))
        return self.speed

    @property
    def estimated_duration_s(self) -> float:
        if self.zero or self.infeasible or self.planned_dist <= 0:
            return 0.0
        final_speed = self.speed * (self.slow_factor if self.profile == "fast_then_slow" else 1.0)
        return self.planned_dist / max(final_speed, 1e-3) * 0.5 + 2.0


class RoboTwinDriver:
    """Drives a live RoboTwin 2.0 task env for a single episode."""

    def __init__(
        self,
        env: Any,
        adapter: Any,
        perceive_cfg: Optional[dict] = None,
        dt_sim: Optional[float] = None,
        a_max: float = 0.5,
        settle_ticks: int = 4,
        seed: int = 0,
        gripper_move_s: float = 1.2,
    ):
        self.env = env
        self.adapter = adapter
        self.perceive = dict(perceive_cfg or {})
        self.dt_sim = float(dt_sim) if dt_sim else float(env.scene.get_timestep())
        self.a_max = float(a_max)
        self.settle_ticks = int(settle_ticks)
        self.gripper_steps = max(1, int(round(float(gripper_move_s) / self.dt_sim)))
        self.now = 0.0
        self.arm = adapter.select_arm(env)
        self.rng = np.random.default_rng(int(seed) + 9001)
        self._bias = np.asarray(self.perceive.get("bias_xyz", [0.0, 0.0, 0.0]), dtype=float)
        self._std = np.asarray(self.perceive.get("std_xyz", [0.0, 0.0, 0.0]), dtype=float)
        self._anchors: dict[str, Anchor3D] = {}
        self._perturbations = self._normalize_perturbations(self.perceive.get("perturbations", []))
        self.perturbation_log: list[dict] = []
        self.grasp_anchor = self._base_anchor(adapter.target_object)
        self.zone_anchor = self._base_anchor(adapter.target_zone)
        obj = adapter.get_actor(env, adapter.target_object)
        obj0 = np.asarray(obj.get_pose().p, dtype=float)
        self._gt_state: dict[str, Any] = {
            "object_initial_pos": obj0.copy(),
            "object_initial_z": float(obj0[2]),
            "was_lifted": False,
            "grasp_anchor": self.grasp_anchor,
            "zone_anchor": self.zone_anchor,
        }

    # ------------------------------------------------------------------ helpers

    def _normalize_perturbations(self, items: list[dict]) -> list[dict]:
        out = []
        for item in items or []:
            name = item.get("object", "_target_")
            if name == "_target_":
                name = self.adapter.target_object
            out.append(
                {
                    "at_sim_time": float(item.get("at_sim_time", 1e9)),
                    "object": name,
                    "delta_xyz": [float(v) for v in item.get("delta_xyz", [0.0, 0.0, 0.0])],
                    "fired": False,
                }
            )
        return out

    def _base_anchor(self, name: str) -> Anchor3D:
        if name not in self._anchors:
            self._anchors[name] = self.adapter.anchor(self.env, name, self.arm)
        return self._anchors[name]

    def _gripper_val(self) -> float:
        return float(
            self.env.robot.get_right_gripper_val() if self.arm == "right" else self.env.robot.get_left_gripper_val()
        )

    def _maybe_fire_perturbations(self) -> None:
        for p in self._perturbations:
            if not p["fired"] and self.now + 1e-9 >= p["at_sim_time"]:
                p["fired"] = True
                ok = bool(self.adapter.perturb(self.env, p["object"], p["delta_xyz"]))
                self.perturbation_log.append(
                    {"at_sim_time": p["at_sim_time"], "object": p["object"], "delta_xyz": p["delta_xyz"], "applied": ok}
                )
                if ok:
                    # the actor moved: cached grasp/zone anchors are stale, re-perceive on next locate()
                    cache = self.env.__dict__.get("_act_until_cache")
                    if isinstance(cache, dict):
                        cache.clear()
                    self._anchors.clear()
                    self.grasp_anchor = self._base_anchor(self.adapter.target_object)
                    self.zone_anchor = self._base_anchor(self.adapter.target_zone)
                    self._gt_state["grasp_anchor"] = self.grasp_anchor
                    self._gt_state["zone_anchor"] = self.zone_anchor
                    # the scripted relocation is the object's new nominal position: re-baseline it
                    moved = self.adapter.get_actor(self.env, self.adapter.target_object)
                    self._gt_state["object_initial_pos"] = np.asarray(moved.get_pose().p, dtype=float).copy()
                    self._gt_state["object_initial_z"] = float(self._gt_state["object_initial_pos"][2])

    # ------------------------------------------------------------------ perception

    def get_ee_pose(self) -> Pose3D:
        vals = self.env.robot.get_right_ee_pose() if self.arm == "right" else self.env.robot.get_left_ee_pose()
        return Pose3D.from_pose_list([float(v) for v in vals])

    def locate(self, name: str) -> Anchor3D:
        base = self._base_anchor(name)
        noise = self.rng.normal(0.0, 1.0, size=3) * self._std if float(np.sum(self._std)) > 0 else np.zeros(3)
        return Anchor3D(
            x=float(base.x + self._bias[0] + noise[0]),
            y=float(base.y + self._bias[1] + noise[1]),
            z=float(base.z + self._bias[2] + noise[2]),
            label=base.label,
            yaw=base.yaw,
            quat=base.quat,
        )

    def render_frames(self) -> dict[str, np.ndarray]:
        obs = self.env.get_obs()
        observation = obs.get("observation", {}) if isinstance(obs, dict) else {}
        frames: dict[str, np.ndarray] = {}
        for cam in ("head_camera", "left_camera", "right_camera", "front_camera"):
            entry = observation.get(cam)
            if isinstance(entry, dict) and entry.get("rgb") is not None:
                frames[cam] = np.asarray(entry["rgb"])
        wrist_key = "right_camera" if self.arm == "right" else "left_camera"
        if wrist_key in frames:
            frames["wrist"] = frames[wrist_key]
        return frames

    # ------------------------------------------------------------------ ground-truth hooks

    def evaluate_condition(self, cond: str) -> tuple[Optional[bool], float]:
        return self.adapter.evaluate(self.env, self.arm, cond, self._gt_state)

    def visibility(self, cameras: list[str], cond: str) -> float:
        return self.adapter.visibility(self.env, self.arm, cameras, cond, self._gt_state)

    def task_success(self) -> bool:
        return bool(self.env.check_success())

    def get_task_info(self) -> dict:
        info = self.adapter.task_info(self.env, self.arm, self._gt_state)
        info["arm"] = self.arm
        info["single_arm_ready"] = bool(getattr(self.adapter, "single_arm_ready", True))
        return info

    # ------------------------------------------------------------------ motion planning / stepping

    def _call_plan(self, target_pose7: list[float]) -> Optional[dict]:
        fn = self.env.robot.right_plan_path if self.arm == "right" else self.env.robot.left_plan_path
        try:
            res = fn(list(target_pose7))
        except Exception:
            return None
        if not isinstance(res, dict) or str(res.get("status")) != "Success":
            return None
        if res.get("position") is None or len(res["position"]) < 2:
            return None
        return res

    def plan_motion(self, motion: MotionSpec, speed: float, profile: str, slow_factor: float = 0.25) -> _RTMotionHandle:
        ee = self.get_ee_pose()
        direction, total = resolve_motion(motion, (ee.x, ee.y, ee.z))
        base_pose = ee.to_list()
        if total <= 1e-9:
            return _RTMotionHandle(
                arm=self.arm, direction=direction, intended_dist=0.0, planned_dist=0.0, speed=speed,
                profile=profile, slow_factor=slow_factor, nominal_speed=1.0, dt_sim=self.dt_sim, zero=True,
            )
        chosen = None
        planned = 0.0
        for frac in (1.0, 0.75, 0.5, 0.35, 0.25, 0.15, 0.08, 0.04):
            dist = total * frac
            target = target_pose7(base_pose, direction, dist, motion)
            res = self._call_plan(target)
            if res is not None:
                chosen = res
                planned = dist
                break
        if chosen is None:
            return _RTMotionHandle(
                arm=self.arm, direction=direction, intended_dist=total, planned_dist=0.0, speed=speed,
                profile=profile, slow_factor=slow_factor, nominal_speed=1.0, dt_sim=self.dt_sim, infeasible=True,
            )
        pos = np.asarray(chosen["position"], dtype=float)
        vel = np.asarray(chosen["velocity"], dtype=float)
        nominal_time = max(len(pos) * self.dt_sim, 1e-9)
        nominal_speed = max(planned / nominal_time, 1e-6)
        return _RTMotionHandle(
            arm=self.arm, direction=direction, intended_dist=total, planned_dist=planned, speed=float(speed),
            profile=profile, slow_factor=slow_factor, nominal_speed=nominal_speed, path_pos=pos, path_vel=vel,
            dt_sim=self.dt_sim,
        )

    def _step_joint_target(self, q: np.ndarray, qd: np.ndarray) -> None:
        self.env.robot.set_arm_joints(q, qd, self.arm)
        self.env.scene.step()
        self.now += self.dt_sim
        self._maybe_fire_perturbations()

    def advance(self, handle: _RTMotionHandle, dt: float) -> StepOutcome:
        if handle.infeasible:
            return StepOutcome(s=0.0, speed=0.0, done=False, blocked="ik_fail")
        if handle.zero or handle.path_pos is None:
            return StepOutcome(s=0.0, speed=0.0, done=True)
        n = len(handle.path_pos)
        s_now = handle.idx / max(n - 1, 1) * handle.planned_dist
        v = float(handle.v_cmd(s_now))
        rate = v / handle.nominal_speed
        new_idx = min(float(n - 1), handle.idx + rate)
        lo = int(math.floor(new_idx))
        hi = min(n - 1, lo + 1)
        frac = new_idx - lo
        q = handle.path_pos[lo] * (1.0 - frac) + handle.path_pos[hi] * frac
        vel_scale = min(max(rate, 0.0), 4.0)
        qd = (handle.path_vel[lo] * (1.0 - frac) + handle.path_vel[hi] * frac) * vel_scale
        self._step_joint_target(q, qd)
        handle.last_dq = None if handle.last_q is None else (q - handle.last_q)
        handle.last_q = q.copy()
        handle.last_speed = v
        handle.idx = new_idx
        traveled = handle.idx / max(n - 1, 1) * handle.planned_dist
        done = handle.idx >= (n - 1) - 1e-9
        return StepOutcome(s=float(traveled), speed=v, done=bool(done))

    def brake(self, handle: _RTMotionHandle, v_cur: float) -> BrakeOutcome:
        trigger_xyz = np.asarray(self.get_ee_pose().position(), dtype=float)
        trace: list[dict] = []
        v_cur = float(v_cur)
        if handle is None or handle.zero or handle.infeasible or handle.path_pos is None or v_cur <= 1e-9:
            final = self._settle(trace)
            return BrakeOutcome(
                final_pose=final,
                overshoot_m=float(np.linalg.norm(np.asarray(final.position(), dtype=float) - trigger_xyz)),
                trace=trace,
            )
        n = len(handle.path_pos)
        speeds = brake_speed_profile(v_cur, self.a_max, self.dt_sim)
        last_dq = handle.last_dq
        last_speed = handle.last_speed if handle.last_speed > 1e-6 else v_cur
        dq_unit = None
        if last_dq is not None:
            dq_unit = last_dq / max(last_speed, 1e-6)
        q_extrap = handle.path_pos[-1].copy()
        for v_k in speeds:
            if handle.idx < (n - 1) - 1e-9:
                rate = v_k / handle.nominal_speed
                new_idx = min(float(n - 1), handle.idx + rate)
                lo = int(math.floor(new_idx))
                hi = min(n - 1, lo + 1)
                frac = new_idx - lo
                q = handle.path_pos[lo] * (1.0 - frac) + handle.path_pos[hi] * frac
                vel_scale = min(max(rate, 0.0), 4.0)
                qd = (handle.path_vel[lo] * (1.0 - frac) + handle.path_vel[hi] * frac) * vel_scale
                handle.idx = new_idx
            else:
                if dq_unit is None:
                    prev = handle.path_pos[max(0, n - 2)]
                    dq_unit = (handle.path_pos[-1] - prev) / max(last_speed, 1e-6)
                q = q_extrap + dq_unit * v_k
                q_extrap = q.copy()
                qd = np.zeros_like(q)
            self._step_joint_target(q, qd)
            ee_now = self.get_ee_pose()
            trace.append(
                {
                    "t": round(self.now, 6),
                    "ee": [round(float(c), 5) for c in ee_now.position()],
                    "speed": round(float(v_k), 5),
                }
            )
        final = self._settle(trace)
        return BrakeOutcome(
            final_pose=final,
            overshoot_m=float(np.linalg.norm(np.asarray(final.position(), dtype=float) - trigger_xyz)),
            trace=trace,
        )

    def _settle(self, trace: list[dict]) -> Pose3D:
        for _ in range(self.settle_ticks):
            self.env.scene.step()
            self.now += self.dt_sim
            self._maybe_fire_perturbations()
            ee_now = self.get_ee_pose()
            trace.append(
                {
                    "t": round(self.now, 6),
                    "ee": [round(float(c), 5) for c in ee_now.position()],
                    "speed": 0.0,
                }
            )
        return self.get_ee_pose()

    def hold(self, dt: float) -> Pose3D:
        n = max(1, int(round(float(dt) / self.dt_sim)))
        for _ in range(n):
            self.env.scene.step()
            self.now += self.dt_sim
            self._maybe_fire_perturbations()
        return self.get_ee_pose()

    def set_gripper(self, open_ratio: float) -> list[dict]:
        target = float(np.clip(open_ratio, 0.0, 1.0))
        cur = self._gripper_val()
        trace: list[dict] = []
        for i in range(1, self.gripper_steps + 1):
            val = cur + (target - cur) * (i / self.gripper_steps)
            self.env.robot.set_gripper(float(val), self.arm, 0.02)
            self.env.scene.step()
            self.now += self.dt_sim
            self._maybe_fire_perturbations()
            ee_now = self.get_ee_pose()
            trace.append(
                {
                    "t": round(self.now, 6),
                    "ee": [round(float(c), 5) for c in ee_now.position()],
                    "speed": 0.0,
                }
            )
        return trace

    def close(self) -> None:
        try:
            self.env.close_env()
        except Exception:
            pass
