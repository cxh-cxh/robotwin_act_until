"""OPERATOR-ONLY REFERENCE POLICY (pilot baseline/reference; not part of the agent-visible workspace).
G2 bidirectional-refactoring policy tuned for monitor_fast_dual (30 ms, head + wrist).

Refactoring operators exercised:
  (2) revealing motion: micro-lift 3 cm + require() to turn an ambiguous static contact into a clear lift,
      retry with (4) equivalent predicate/phase refinement + visual nudge when the grasp missed.
  (3) bandwidth/dynamics: fast_then_slow speed profile on the critical descend/place phases.
  (4) predicate/phase refinement: "cup seated on target coaster" and staged place verification.
"""
from harness.primitives import PolicyContext
from harness.schemas import Pose3D, Translate

# Operator-only reference constants measured from the RoboTwin scene geometry (NOT exposed to the coding agent).
REF_GRASP_OFFSET_Z = 0.2036
REF_GRASP_OFFSET_X = 0.0405
REF_GRASP_OFFSET_Y = 0.0

def _descend_and_grasp(ctx: PolicyContext, max_dist: float, tag: str) -> bool:
    ctx.act_until(
        Translate(axis="down", max_dist=max_dist),
        until="gripper fingers straddle mug rim",
        abort_if="mug tipped over or pushed away",
        speed=0.06,
        speed_profile="fast_then_slow",
        timeout_s=6.0,
        phase_name=f"descend_to_grasp_{tag}",
    )
    ctx.set_gripper(0.0, phase_name=f"close_gripper_{tag}")
    ctx.move_relative(dz=0.03, speed=0.05, phase_name=f"micro_lift_reveal_{tag}")
    return ctx.require("cup is lifted clear of the table", phase_name=f"verify_lift_{tag}")


def run_policy(ctx: PolicyContext, task_info: dict) -> None:
    cup = ctx.locate("cup")
    coaster = ctx.locate("coaster")
    place_z = coaster.z + REF_GRASP_OFFSET_Z + 0.006
    place_x, place_y = coaster.x + REF_GRASP_OFFSET_X, coaster.y + REF_GRASP_OFFSET_Y

    ctx.move_to(cup.to_pose(z_offset=0.10), speed=0.25, phase_name="approach_above_cup")
    grasped = _descend_and_grasp(ctx, max_dist=0.11, tag="v1")
    if not grasped:
        # static contact looked ambiguous / grasp missed (or object relocated): retreat, re-perceive,
        # visually re-center, retry once
        ctx.move_relative(dz=0.10, speed=0.12, phase_name="retreat_after_miss")
        ctx.set_gripper(1.0, phase_name="reopen_gripper")
        cup = ctx.locate("cup")
        ctx.move_to(cup.to_pose(z_offset=0.03), speed=0.20, phase_name="reapproach_after_miss")
        nudge = ctx.nudge_until(
            "gripper centered directly above mug rim",
            step_m=0.015,
            max_steps=8,
            phase_name="visual_nudge",
        )
        if nudge.stopped_by == "complete":
            grasped = _descend_and_grasp(ctx, max_dist=0.13, tag="retry")
        else:
            # nudge may have drifted; descend at the re-perceived anchor anyway and verify by lifting
            ctx.move_relative(dz=0.07, speed=0.15, phase_name="recenter_after_nudge")
            grasped = _descend_and_grasp(ctx, max_dist=0.13, tag="retry")
        if not grasped:
            return

    ctx.move_relative(dz=0.05, speed=0.10, phase_name="lift_clear")
    ctx.move_to(Pose3D(place_x, place_y, place_z + 0.09, quat=cup.quat), speed=0.20, phase_name="move_above_coaster")
    ctx.act_until(
        Translate(axis="down", max_dist=0.10),
        until="cup seated on target coaster",
        abort_if="cup slipped out of gripper",
        speed=0.06,
        speed_profile="fast_then_slow",
        timeout_s=6.0,
        phase_name="descend_to_place",
    )
    ctx.set_gripper(1.0, phase_name="open_gripper")
    ctx.move_relative(dz=0.08, speed=0.10, phase_name="retreat")
    ctx.require("cup resting on target coaster", phase_name="verify_place")
