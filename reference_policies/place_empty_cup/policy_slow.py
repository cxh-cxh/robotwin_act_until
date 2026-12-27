"""OPERATOR-ONLY REFERENCE POLICY (pilot baseline/reference; not part of the agent-visible workspace).
G3 bidirectional-refactoring policy tuned for monitor_slow_head (300 ms, head camera only).

Refactoring operators exercised:
  (1) observability: stop the descent above the cup so the head camera can actually see the gripper/rim relation
      (directly overhead the arm occludes the cup in the head view).
  (2) revealing motion: micro-lift + require() after closing the gripper; if the lift check fails after a
      mid-episode disturbance, re-perceive locate("cup") and retry the whole approach.
  (3) bandwidth/dynamics: fast_then_slow on every critical descend/place phase to shrink the latency overshoot.
  (4) predicate/phase refinement: visually re-center with a slow scalar nudge before the final short descent,
      and use the equivalent "cup seated on target coaster" predicate for placement.
"""
from harness.primitives import PolicyContext
from harness.schemas import Pose3D, Translate

# Operator-only reference constants measured from the RoboTwin scene geometry (NOT exposed to the coding agent).
REF_GRASP_OFFSET_Z = 0.2036
REF_GRASP_OFFSET_X = 0.0405
REF_GRASP_OFFSET_Y = 0.0

def _visible_align_and_grasp(ctx: PolicyContext, suffix: str) -> bool:
    # (1) stay 5 cm above the grasp height: from here the head camera still resolves the rim
    ctx.move_relative(dz=-0.05, speed=0.10, phase_name=f"pre_descend_visible_height_{suffix}")
    # (4)+(1) re-center using the scalar p_complete signal visible to the degraded head-only monitor
    nudge = ctx.nudge_until(
        "gripper centered directly above mug rim",
        step_m=0.012,
        max_steps=8,
        phase_name=f"visual_nudge_head_{suffix}",
    )
    if nudge.stopped_by != "complete":
        return False
    descend = ctx.act_until(
        Translate(axis="down", max_dist=0.08),
        until="gripper fingers straddle mug rim",
        abort_if="mug tipped over or pushed away",
        speed=0.06,
        speed_profile="fast_then_slow",
        timeout_s=6.0,
        phase_name=f"descend_to_grasp_{suffix}",
    )
    if descend.stopped_by == "abort":
        return False
    ctx.set_gripper(0.0, phase_name=f"close_gripper_{suffix}")
    ctx.move_relative(dz=0.03, speed=0.05, phase_name=f"micro_lift_reveal_{suffix}")
    return ctx.require("cup is lifted clear of the table", phase_name=f"verify_lift_{suffix}")


def run_policy(ctx: PolicyContext, task_info: dict) -> None:
    cup = ctx.locate("cup")
    coaster = ctx.locate("coaster")
    place_z = coaster.z + REF_GRASP_OFFSET_Z + 0.006
    place_x, place_y = coaster.x + REF_GRASP_OFFSET_X, coaster.y + REF_GRASP_OFFSET_Y

    ctx.move_to(cup.to_pose(z_offset=0.10), speed=0.25, phase_name="approach_above_cup")
    grasped = _visible_align_and_grasp(ctx, "v1")
    if not grasped:
        # mid-episode perturbation / miss: retreat, re-perceive, re-align and retry once
        ctx.move_relative(dz=0.08, speed=0.12, phase_name="retreat_after_miss")
        ctx.set_gripper(1.0, phase_name="reopen_gripper")
        cup = ctx.locate("cup")
        ctx.move_to(cup.to_pose(z_offset=0.10), speed=0.25, phase_name="reapproach_above_cup")
        grasped = _visible_align_and_grasp(ctx, "retry")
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
