"""Task adapters bridging the plan's generic DSL to specific RoboTwin 2.0 tasks.

A task adapter supplies, per episode:
  - which arm is active (single-arm DSL over RoboTwin's dual-arm Aloha),
  - semantic anchors for locate(obj): grasp TCP anchor for the target object, functional point for the zone,
  - ground-truth predicate evaluation (used by SimOracleMonitor and OracleVLMProbe),
  - a camera-visibility heuristic (used only by the simulated monitors; a real VLM does not need it),
  - optional mid-episode perturbation.
"""
from __future__ import annotations

import re
from typing import Any, Optional

import numpy as np

from .schemas import Anchor3D


def _quat_of(pose_list) -> tuple[float, float, float, float]:
    vals = list(pose_list)
    return (float(vals[3]), float(vals[4]), float(vals[5]), float(vals[6]))


_STRADDLE_WORDS = (
    "straddle",
    "around the rim",
    "around the cup",
    "around mug",
    "fingers around",
    "gripper around",
    "positioned around",
    "aligned around",
    "grasp pose",
    "grip pose",
    "gripper aligned",
    "gripper is around",
    "at the rim",
)
_CENTERED_WORDS = (
    "centered",
    "centred",
    "aligned above",
    "directly above the cup",
    "directly above the mug",
    "directly over the cup",
    "directly over the mug",
    "above the rim",
    "over the rim",
)
_ZONE_WORDS = ("coaster", "plate", "skillet", "dustbin", "basket", "bin", "pan", "target")
_SLIPPED_WORDS = ("slipped", "dropped", "fell out", "fell from", "lost grip", "not holding", "no longer holding", "released unexpectedly")
_TIPPED_WORDS = ("tipped", "pushed away", "knocked over", "toppled", "fell over", "knocked down", "pushed over")
_LIFTED_WORDS = ("lifted", "lifting", "holding", "held", "clear of the table", "off the table", "in the air", "raised", "picked up", "off the surface")
_SEATED_WORDS = ("seated", "touching", "in contact", "contact with", "lowered onto", "touching down")
_RESTING_WORDS = ("resting", "inside", "placed on", "sitting on", "on the coaster", "on the plate", "in the skillet", "in the dustbin", "in the bin", "in the basket")


def _has_any(text: str, words: tuple[str, ...]) -> bool:
    return any(w in text for w in words)


def _has_word(text: str, word: str) -> bool:
    """Whole-word match for short abbreviations (e.g. 'ee' must not match 'been')."""
    return re.search(r"(?<![a-z0-9_])" + re.escape(word) + r"(?![a-z0-9_])", text) is not None


class TaskAdapter:
    name = ""
    env_class = ""
    target_object = ""
    target_zone = ""
    single_arm_ready = True
    # Natural-language task statement shown to the coding agent (task requirement only).
    instruction = ""
    # One-line qualitative success criterion (no tolerances, geometry or strategy hints).
    success_description = ""

    # ---- arm selection ----
    def select_arm(self, env) -> str:  # pragma: no cover - overridden
        raise NotImplementedError

    # ---- anchors ----
    def anchor(self, env, name: str, arm: str) -> Anchor3D:  # pragma: no cover - overridden
        raise NotImplementedError

    def get_actor(self, env, name: str):
        attr = self.target_object if name == self.target_object else self.target_zone
        return getattr(env, attr)

    # ---- ground-truth predicates ----
    def evaluate(self, env, arm: str, cond: str, state: dict) -> tuple[Optional[bool], float]:  # pragma: no cover
        raise NotImplementedError

    # ---- camera visibility heuristic (simulated monitors only) ----
    def visibility(self, env, arm: str, cameras: list[str], cond: str, state: dict) -> float:  # pragma: no cover
        raise NotImplementedError

    # ---- perturbation ----
    def perturb(self, env, name: str, delta_xyz) -> bool:
        actor = self.get_actor(env, name)
        delta = np.asarray(delta_xyz, dtype=float)
        try:
            import sapien

            pose = actor.get_pose()
            new_pose = sapien.Pose(np.asarray(pose.p, dtype=float) + delta, pose.q)
            for target in (actor, getattr(actor, "actor", None)):
                if target is None:
                    continue
                for method in ("set_pose", "set_root_pose"):
                    fn = getattr(target, method, None)
                    if callable(fn):
                        fn(new_pose)
                        return True
        except Exception:
            return False
        return False

    def task_info(self, env=None, arm: str = "", state: dict | None = None) -> dict:
        """Agent-visible instruction and semantic slots; never reads scene state."""
        return {
            "task": self.name, "instruction": self.instruction,
            "target": self.target_object, "receptacle": self.target_zone,
        }


def _ee_xyz(env, arm: str) -> np.ndarray:
    vals = env.robot.get_right_ee_pose() if arm == "right" else env.robot.get_left_ee_pose()
    return np.asarray(vals[:3], dtype=float)


def _gripper_val(env, arm: str) -> float:
    return float(env.robot.get_right_gripper_val() if arm == "right" else env.robot.get_left_gripper_val())


class PlaceEmptyCupAdapter(TaskAdapter):
    """place_empty_cup: grasp the cup (021_cup) and place it on the coaster (019_coaster)."""

    name = "place_empty_cup"
    env_class = "place_empty_cup"
    target_object = "cup"
    target_zone = "coaster"
    single_arm_ready = True
    instruction = "Pick up the cup and place it on the coaster."
    success_description = "The task succeeds when the cup is resting on the coaster and the gripper is open."

    def select_arm(self, env) -> str:
        # mirrors envs/place_empty_cup.py: right arm when cup.x > 0 else left arm
        return "right" if float(env.cup.get_pose().p[0]) > 0 else "left"

    def _grasp_pose_list(self, env, arm: str) -> list[float]:
        cache = env.__dict__.setdefault("_act_until_cache", {})
        key = f"grasp_pose::{arm}"
        if key not in cache:
            from envs.utils.action import ArmTag

            pre, grasp = env.choose_grasp_pose(
                env.cup, arm_tag=ArmTag(arm), pre_dis=0.10, target_dis=0, contact_point_id=0
            )
            cache[key] = [float(v) for v in (grasp if grasp is not None else pre)]
        return cache[key]

    def anchor(self, env, name: str, arm: str) -> Anchor3D:
        cache = env.__dict__.setdefault("_act_until_cache", {})
        if name == self.target_object:
            grasp = self._grasp_pose_list(env, arm)
            return Anchor3D(x=grasp[0], y=grasp[1], z=grasp[2], label=name, quat=_quat_of(grasp))
        if name == self.target_zone:
            fp = env.coaster.get_functional_point(0, "pose")
            grasp = self._grasp_pose_list(env, arm)
            return Anchor3D(
                x=float(fp.p[0]), y=float(fp.p[1]), z=float(fp.p[2]), label=name, quat=_quat_of(grasp)
            )
        raise KeyError(f"unknown object {name!r} for task {self.name}")

    def evaluate(self, env, arm: str, cond: str, state: dict) -> tuple[Optional[bool], float]:
        c = " ".join(str(cond).lower().split())
        ee = _ee_xyz(env, arm)
        cup_p = np.asarray(env.cup.get_pose().p, dtype=float)
        init_p = np.asarray(state["object_initial_pos"], dtype=float)
        grasp = state["grasp_anchor"]
        zone = state["zone_anchor"]
        gval = _gripper_val(env, arm)
        anchor = np.array([grasp.x, grasp.y, grasp.z], dtype=float)
        d_ee_anchor = float(np.linalg.norm(ee - anchor))
        # "held" = cup tracks the EE horizontally AND the EE-cup vertical offset matches the grasp geometry
        grasp_offset_z = float(grasp.z - init_p[2])
        vertical_ok = abs((float(ee[2]) - float(cup_p[2])) - grasp_offset_z) < 0.05
        held_near = float(np.linalg.norm(cup_p[:2] - ee[:2])) < 0.075 and vertical_ok

        if _has_any(c, _STRADDLE_WORDS):
            d_xy = float(np.hypot(ee[0] - anchor[0], ee[1] - anchor[1]))
            dz = abs(float(ee[2] - anchor[2]))
            s_xy = (0.020 - d_xy) / 0.020
            s_z = (0.020 - dz) / 0.020
            s_open = (gval - 0.3) / 0.7
            score = min(s_xy, s_z, s_open)
            return bool(score > 0), float(score)
        # negative / failure predicates first: 'tipped over' or 'knocked over' also contains 'over'
        if _has_any(c, _SLIPPED_WORDS):
            slipped = bool(state.get("was_lifted", False)) and not held_near
            return bool(slipped), (1.0 if slipped else -1.0)
        if _has_any(c, _TIPPED_WORDS):
            disp = float(np.hypot(cup_p[0] - init_p[0], cup_p[1] - init_p[1]))
            s_disp = (disp - 0.05) / 0.02
            s_fall = (init_p[2] - 0.03 - cup_p[2]) / 0.02
            score = max(s_disp, s_fall)
            if held_near:
                score = min(score, -1.0)
            return bool(score > 0), float(score)
        centered = _has_any(c, _CENTERED_WORDS) or (
            (_has_any(c, ("gripper", "fingers", "end effector")) or _has_word(c, "ee"))
            and _has_any(c, ("above", "over"))
            and not _has_any(c, _ZONE_WORDS)
        )
        if centered:
            d_xy = float(np.hypot(ee[0] - anchor[0], ee[1] - anchor[1]))
            s_xy = (0.012 - d_xy) / 0.012
            s_z = (float(ee[2]) - (anchor[2] + 0.02)) / 0.05
            score = min(s_xy, s_z)
            return bool(score > 0), float(score)
        if _has_any(c, _LIFTED_WORDS):
            dz = float(cup_p[2] - init_p[2])
            score = (dz - 0.02) / 0.02
            if not held_near:
                score = min(score, -0.5)
            if score > 0:
                state["was_lifted"] = True
            return bool(score > 0), float(score)
        if "above" in c or "over" in c:
            d_xy = float(np.hypot(cup_p[0] - zone.x, cup_p[1] - zone.y))
            s_xy = (0.025 - d_xy) / 0.025
            s_z = (float(cup_p[2]) - (init_p[2] + 0.02)) / 0.03
            score = min(s_xy, s_z)
            return bool(score > 0), float(score)
        if _has_any(c, _SEATED_WORDS):
            # still held by the gripper, being lowered onto the coaster
            d_xy = float(np.hypot(cup_p[0] - zone.x, cup_p[1] - zone.y))
            s_xy = (0.030 - d_xy) / 0.030
            s_lo = (float(cup_p[2]) - (zone.z - 0.01)) / 0.02
            s_hi = ((zone.z + 0.03) - float(cup_p[2])) / 0.02
            score = min(s_xy, s_lo, s_hi)
            return bool(score > 0), float(score)
        if _has_any(c, _RESTING_WORDS):
            d_xy = float(np.hypot(cup_p[0] - zone.x, cup_p[1] - zone.y))
            s_xy = (0.035 - d_xy) / 0.035
            s_lo = (float(cup_p[2]) - (zone.z - 0.01)) / 0.02
            s_hi = ((zone.z + 0.03) - float(cup_p[2])) / 0.02
            s_rel = 1.0 if gval > 0.6 else -1.0  # released: gripper must be open
            score = min(s_xy, s_lo, s_hi, s_rel)
            return bool(score > 0), float(score)
        if "success" in c or c in ("complete", "done", "task complete") or "task is complete" in c:
            ok = bool(env.check_success())
            return ok, (1.0 if ok else -1.0)
        return None, 0.0

    def visibility(self, env, arm: str, cameras: list[str], cond: str, state: dict) -> float:
        ee = _ee_xyz(env, arm)
        grasp = state["grasp_anchor"]
        anchor = np.array([grasp.x, grasp.y, grasp.z], dtype=float)
        d_xy = float(np.hypot(ee[0] - anchor[0], ee[1] - anchor[1]))
        best = 0.0
        for cam in cameras:
            name = str(cam).lower()
            if "head" in name:
                # arm/gripper above the cup blocks the head camera; near rim height the rim is visible again
                if d_xy < 0.07 and ee[2] > anchor[2] + 0.02:
                    vis = float(np.clip((anchor[2] + 0.12 - ee[2]) / 0.10, 0.12, 1.0))
                else:
                    vis = 0.9
            elif "wrist" in name or "right_camera" in name or "left_camera" in name:
                vis = 1.0 if float(np.linalg.norm(ee - anchor)) < 0.30 else 0.15
            else:
                vis = 0.7
            best = max(best, vis)
        return best


class PlaceBreadSkilletAdapter(TaskAdapter):
    """place_bread_skillet requires BOTH arms (skillet held by one arm, bread by the other).

    The plan's single-arm DSL cannot execute it end-to-end; anchors/predicates are provided best-effort
    for future bimanual DSL work.
    """

    name = "place_bread_skillet"
    env_class = "place_bread_skillet"
    target_object = "bread"
    target_zone = "skillet"
    single_arm_ready = False
    instruction = "Put the bread into the skillet."
    success_description = "The task succeeds when the bread is resting in the skillet."

    def select_arm(self, env) -> str:
        return "right" if float(env.bread.get_pose().p[0]) > 0 else "left"

    def anchor(self, env, name: str, arm: str) -> Anchor3D:
        if name == self.target_object:
            from envs.utils.action import ArmTag

            pre, grasp = env.choose_grasp_pose(env.bread, arm_tag=ArmTag(arm), pre_dis=0.10, target_dis=0, contact_point_id=0)
            pose = grasp if grasp is not None else pre
            return Anchor3D(x=float(pose[0]), y=float(pose[1]), z=float(pose[2]), label=name, quat=_quat_of(pose))
        fp = env.skillet.get_functional_point(0)
        return Anchor3D(x=float(fp[0]), y=float(fp[1]), z=float(fp[2]), label=name)

    def evaluate(self, env, arm: str, cond: str, state: dict) -> tuple[Optional[bool], float]:
        c = str(cond).lower()
        if "success" in c or c in ("complete", "done"):
            ok = bool(env.check_success())
            return ok, (1.0 if ok else -1.0)
        return None, 0.0

    def visibility(self, env, arm: str, cameras: list[str], cond: str, state: dict) -> float:
        return 1.0 if cameras else 0.0


class PutBottlesDustbinAdapter(TaskAdapter):
    """put_bottles_dustbin requires alternating both arms across 3 bottles; single-arm DSL not ready."""

    name = "put_bottles_dustbin"
    env_class = "put_bottles_dustbin"
    target_object = "bottle"
    target_zone = "dustbin"
    single_arm_ready = False
    instruction = "Put the bottles into the dustbin."
    success_description = "The task succeeds when all bottles are resting in the dustbin."

    def select_arm(self, env) -> str:
        bottle = env.bottles[0]
        return "right" if float(bottle.get_pose().p[0]) > 0 else "left"

    def get_actor(self, env, name: str):
        if name == self.target_object:
            return env.bottles[0]
        return env.dustbin

    def anchor(self, env, name: str, arm: str) -> Anchor3D:
        if name == self.target_object:
            from envs.utils.action import ArmTag

            pre, grasp = env.choose_grasp_pose(env.bottles[0], arm_tag=ArmTag(arm), pre_dis=0.10, target_dis=0, contact_point_id=0)
            pose = grasp if grasp is not None else pre
            return Anchor3D(x=float(pose[0]), y=float(pose[1]), z=float(pose[2]), label=name, quat=_quat_of(pose))
        fp = env.dustbin.get_functional_point(0)
        if hasattr(fp, "p"):
            fp = fp.p
        return Anchor3D(x=float(fp[0]), y=float(fp[1]), z=float(fp[2]), label=name)

    def evaluate(self, env, arm: str, cond: str, state: dict) -> tuple[Optional[bool], float]:
        c = str(cond).lower()
        if "success" in c or c in ("complete", "done"):
            ok = bool(env.check_success())
            return ok, (1.0 if ok else -1.0)
        return None, 0.0

    def visibility(self, env, arm: str, cameras: list[str], cond: str, state: dict) -> float:
        return 1.0 if cameras else 0.0


TASK_ADAPTERS: dict[str, TaskAdapter] = {
    "place_empty_cup": PlaceEmptyCupAdapter(),
    "place_bread_skillet": PlaceBreadSkilletAdapter(),
    "put_bottles_dustbin": PutBottlesDustbinAdapter(),
}


def get_adapter(task_name: str) -> TaskAdapter:
    if task_name not in TASK_ADAPTERS:
        raise KeyError(f"unknown task {task_name!r}; known: {sorted(TASK_ADAPTERS)}")
    return TASK_ADAPTERS[task_name]
