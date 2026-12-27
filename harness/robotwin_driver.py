"""RoboTwin 2.0 driver: interruptible waypoint stepping, virtual clock, physical braking ramp.

Vision-only PolicyContext path (default in the runner):
  now, dt_sim, capture_frame(camera), select_arm(arm), get_arm(), get_ee_pose(),
  plan_motion(motion, speed, profile, slow_factor), advance(handle, dt), brake(handle, v_cur),
  hold(dt), set_gripper(ratio), render_frames()
Perception is pure camera sensor data (RGB + depth + calibration); no object poses / anchors are read.

Legacy operator-only GT mode (vision_only=False, simulated-monitor pilot tests only):
  locate(name), evaluate_condition(cond), visibility(cameras, cond)
Runtime scoring (never exposed to the policy): task_success(), get_task_info()
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from .schemas import Anchor3D, BrakeOutcome, CameraFrame, MotionSpec, MoveToward, Pose3D, StepOutcome, resolve_motion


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


def _as_4x4(matrix) -> np.ndarray:
    mat = np.asarray(matrix, dtype=np.float64)
    if mat.shape == (4, 4):
        return mat
    if mat.shape == (3, 4):
        out = np.eye(4, dtype=np.float64)
        out[:3, :4] = mat
        return out
    if mat.shape == (4, 3):
        out = np.eye(4, dtype=np.float64)
        out[:3, :3] = mat
        return out
    raise ValueError(f"expected a 3x4/4x4 camera matrix, got shape {mat.shape}")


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
        vision_only: bool = False,
    ):
        self.env = env
        self.adapter = adapter
        self.perceive = dict(perceive_cfg or {})
        self.dt_sim = float(dt_sim) if dt_sim else float(env.scene.get_timestep())
        self.a_max = float(a_max)
        self.settle_ticks = int(settle_ticks)
        self.gripper_steps = max(1, int(round(float(gripper_move_s) / self.dt_sim)))
        self.now = 0.0
        self.vision_only = bool(vision_only)
        self.rng = np.random.default_rng(int(seed) + 9001)
        self._bias = np.asarray(self.perceive.get("bias_xyz", [0.0, 0.0, 0.0]), dtype=float)
        self._std = np.asarray(self.perceive.get("std_xyz", [0.0, 0.0, 0.0]), dtype=float)
        self._anchors: dict[str, Anchor3D] = {}
        self._perturbations = self._normalize_perturbations(self.perceive.get("perturbations", []))
        self.perturbation_log: list[dict] = []
        self.arm: Optional[str] = None
        self._arm_locked = False
        self.grasp_anchor: Optional[Anchor3D] = None
        self.zone_anchor: Optional[Anchor3D] = None
        self._gt_state: Optional[dict[str, Any]] = None
        if not self.vision_only:
            # Legacy operator mode (simulated-monitor pilot experiments only): precompute GT anchors.
            self._init_legacy_gt()

    def _init_legacy_gt(self) -> None:
        self.arm = self.adapter.select_arm(self.env)
        self._arm_locked = True
        self.grasp_anchor = self._base_anchor(self.adapter.target_object)
        self.zone_anchor = self._base_anchor(self.adapter.target_zone)
        obj = self.adapter.get_actor(self.env, self.adapter.target_object)
        obj0 = np.asarray(obj.get_pose().p, dtype=float)
        self._gt_state = {
            "object_initial_pos": obj0.copy(),
            "object_initial_z": float(obj0[2]),
            "was_lifted": False,
            "grasp_anchor": self.grasp_anchor,
            "zone_anchor": self.zone_anchor,
        }

    def select_arm(self, arm: str) -> None:
        """Bind the single active arm (vision-only path: chosen by the policy from camera data)."""
        if arm not in ("left", "right"):
            raise ValueError(f"arm must be 'left' or 'right', got {arm!r}")
        if self._arm_locked and self.arm != arm:
            raise RuntimeError(f"arm already locked to {self.arm!r}; cannot switch to {arm!r}")
        if self.arm == arm:
            return
        self.arm = arm
        self._arm_locked = True

    def get_arm(self) -> str:
        if self.arm is None:
            raise RuntimeError("no arm selected yet: call ctx.select_arm('left' or 'right') first")
        return self.arm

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
        if self.vision_only:
            raise RuntimeError("simulator-truth anchors are disabled in vision-only mode; use RGB-D camera frames")
        if name not in self._anchors:
            self._anchors[name] = self.adapter.anchor(self.env, name, self.get_arm())
        return self._anchors[name]

    def _gripper_val(self) -> float:
        arm = self.get_arm()
        return float(
            self.env.robot.get_right_gripper_val() if arm == "right" else self.env.robot.get_left_gripper_val()
        )

    def _maybe_fire_perturbations(self) -> None:
        for p in self._perturbations:
            if not p["fired"] and self.now + 1e-9 >= p["at_sim_time"]:
                p["fired"] = True
                ok = bool(self.adapter.perturb(self.env, p["object"], p["delta_xyz"]))
                self.perturbation_log.append(
                    {"at_sim_time": p["at_sim_time"], "object": p["object"], "delta_xyz": p["delta_xyz"], "applied": ok}
                )
                if ok and not self.vision_only and self._gt_state is not None:
                    # legacy GT mode: the actor moved, so cached anchors/initial state are stale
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

    # ------------------------------------------------------------------ perception (vision-only path)

    _CAMERA_ALIASES = {"head": "head_camera", "left_wrist": "left_camera", "right_wrist": "right_camera"}

    def _resolve_camera_name(self, camera: str) -> str:
        name = str(camera).strip()
        if name == "wrist":
            arm = self.get_arm()
            return "right_camera" if arm == "right" else "left_camera"
        return self._CAMERA_ALIASES.get(name, name)

    def _camera_entity(self, camera: str):
        cams = self.env.cameras
        if camera == "left_camera":
            return cams.left_camera
        if camera == "right_camera":
            return cams.right_camera
        names = getattr(cams, "static_camera_name", [])
        for cam, cname in zip(getattr(cams, "static_camera_list", []), names):
            if cname == camera:
                return cam
        raise KeyError(f"unknown camera {camera!r}; available: head_camera, left_camera, right_camera")

    def capture_frame(self, camera: str = "head_camera") -> CameraFrame:
        """Render and return RGB-D + calibration for one camera. Reads only camera sensor data."""
        name = self._resolve_camera_name(camera)
        obs = self.env.get_obs()
        observation = obs.get("observation", {}) if isinstance(obs, dict) else {}
        if name not in observation:
            raise KeyError(f"camera {name!r} not present; available: {sorted(observation.keys())}")
        cam = observation[name]
        if cam.get("rgb") is None:
            raise RuntimeError(f"camera {name!r} did not return RGB; check data_type.rgb in task config")
        rgb = np.asarray(cam["rgb"], dtype=np.uint8)[:, :, :3]
        # RoboTwin Camera.get_depth() returns depth in millimetres (and 0 where alpha==0); convert to metres.
        depth_mm = np.asarray(self.env.cameras.get_depth()[name]["depth"], dtype=np.float32)
        depth_m = (depth_mm / 1000.0).astype(np.float32)
        intrinsic = np.asarray(cam["intrinsic_cv"], dtype=np.float64)
        extrinsic_cv = _as_4x4(cam["extrinsic_cv"])
        cam2world_gl = _as_4x4(cam["cam2world_gl"])
        # World point map from the camera's rendered Position buffer and GL camera->world matrix
        # (same math as RoboTwin Camera.get_pcd: points_world = p_gl @ R_gl.T + t_gl; no actor poses).
        entity = self._camera_entity(name)
        pos_gl = np.asarray(entity.get_picture("Position"), dtype=np.float64)
        world_points = np.zeros((rgb.shape[0], rgb.shape[1], 3), dtype=np.float32)
        valid = depth_m > 1e-6
        if (
            pos_gl.ndim == 3
            and pos_gl.shape[0] == depth_m.shape[0]
            and pos_gl.shape[1] == depth_m.shape[1]
            and pos_gl.shape[2] >= 3
        ):
            pts = pos_gl[..., :3][valid]
            world_points[valid] = (pts @ cam2world_gl[:3, :3].T + cam2world_gl[:3, 3]).astype(np.float32)
        return CameraFrame(
            camera=name,
            rgb=rgb,
            depth_m=depth_m,
            intrinsic=intrinsic,
            extrinsic_cv=extrinsic_cv,
            cam2world_gl=cam2world_gl,
            world_points=world_points,
        )

    def get_ee_pose(self) -> Pose3D:
        arm = self.get_arm()
        vals = self.env.robot.get_right_ee_pose() if arm == "right" else self.env.robot.get_left_ee_pose()
        return Pose3D.from_pose_list([float(v) for v in vals])

    def locate(self, name: str) -> Anchor3D:
        if self.vision_only:
            raise RuntimeError("locate() is disabled in vision-only mode: use RGB-D camera frames")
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
        wrist_key = "right_camera" if (self.arm or "right") == "right" else "left_camera"
        if wrist_key in frames:
            frames["wrist"] = frames[wrist_key]
        return frames

    # ------------------------------------------------------------------ evaluation / legacy ground-truth hooks

    def evaluate_condition(self, cond: str) -> tuple[Optional[bool], float]:
        if self.vision_only:
            raise RuntimeError("ground-truth predicate evaluation is disabled in vision-only mode")
        return self.adapter.evaluate(self.env, self.arm, cond, self._gt_state)

    def visibility(self, cameras: list[str], cond: str) -> float:
        if self.vision_only:
            raise RuntimeError("ground-truth visibility heuristics are disabled in vision-only mode")
        return self.adapter.visibility(self.env, self.arm, cameras, cond, self._gt_state)

    def task_success(self) -> bool:
        # Scoring only (never exposed to the policy): RoboTwin's own task success check.
        return bool(self.env.check_success())

    def get_task_info(self) -> dict:
        # clean agent-visible contract: only {"task", "instruction"} (no geometry / arm / success hints)
        return self.adapter.task_info(self.env, self.arm or "", self._gt_state or {})

    # ------------------------------------------------------------------ motion planning / stepping

    def _call_plan(self, target_pose7: list[float]) -> Optional[dict]:
        arm = self.get_arm()
        fn = self.env.robot.right_plan_path if arm == "right" else self.env.robot.left_plan_path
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
        arm = self.get_arm()
        ee = self.get_ee_pose()
        direction, total = resolve_motion(motion, (ee.x, ee.y, ee.z))
        base_pose = ee.to_list()
        if total <= 1e-9:
            return _RTMotionHandle(
                arm=arm, direction=direction, intended_dist=0.0, planned_dist=0.0, speed=speed,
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
                arm=arm, direction=direction, intended_dist=total, planned_dist=0.0, speed=speed,
                profile=profile, slow_factor=slow_factor, nominal_speed=1.0, dt_sim=self.dt_sim, infeasible=True,
            )
        pos = np.asarray(chosen["position"], dtype=float)
        vel = np.asarray(chosen["velocity"], dtype=float)
        nominal_time = max(len(pos) * self.dt_sim, 1e-9)
        nominal_speed = max(planned / nominal_time, 1e-6)
        return _RTMotionHandle(
            arm=arm, direction=direction, intended_dist=total, planned_dist=planned, speed=float(speed),
            profile=profile, slow_factor=slow_factor, nominal_speed=nominal_speed, path_pos=pos, path_vel=vel,
            dt_sim=self.dt_sim,
        )

    def _step_joint_target(self, q: np.ndarray, qd: np.ndarray) -> None:
        self.env.robot.set_arm_joints(q, qd, self.get_arm())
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
        arm = self.get_arm()
        target = float(np.clip(open_ratio, 0.0, 1.0))
        cur = self._gripper_val()
        trace: list[dict] = []
        for i in range(1, self.gripper_steps + 1):
            val = cur + (target - cur) * (i / self.gripper_steps)
            self.env.robot.set_gripper(float(val), arm, 0.02)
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
