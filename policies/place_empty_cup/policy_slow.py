"""G3 bidirectional-refactoring policy tuned for monitor_slow_head (300 ms, head camera only).

Refactoring operators exercised:
  (1) observability: stop the descent above the cup so the head camera can actually see the gripper/rim relation
      (directly overhead the arm occludes the cup in the head view).
  (2) revealing motion: micro-lift + require() after closing the gripper.
  (3) bandwidth/dynamics: fast_then_slow on every critical descend/place phase to shrink the latency overshoot.
  (4) predicate/phase refinement: visually re-center with a slow scalar nudge before the final short descent,
      and use the equivalent "cup seated on target coaster" predicate for placement.
"""
from harness.primitives import PolicyContext
from harness.schemas import Pose3D, Translate


def run_policy(ctx: PolicyContext, task_info: dict) -> None:
    cup = ctx.locate("cup")
    coaster = ctx.locate("coaster")
    place_z = coaster.z + task_info["object_grasp_offset_z"] + 0.006
    off_x, off_y = task_info.get("object_offset_xy", [0.0, 0.0])
    place_x, place_y = coaster.x + off_x, coaster.y + off_y

    ctx.move_to(cup.to_pose(z_offset=0.10), speed=0.25, phase_name="approach_above_cup")
    # (1) stay 5 cm above the grasp height: from here the head camera still resolves the rim (below this the arm occludes it)
    ctx.move_relative(dz=-0.05, speed=0.10, phase_name="pre_descend_visible_height")
    # (4)+(1) re-center using the scalar p_complete signal visible to the degraded head-only monitor
    ctx.nudge_until(
        "gripper centered directly above mug rim",
        step_m=0.012,
        max_steps=8,
        phase_name="visual_nudge_head",
    )
    ctx.act_until(
        Translate(axis="down", max_dist=0.08),
        until="gripper fingers straddle mug rim",
        abort_if="mug tipped over or pushed away",
        speed=0.06,
        speed_profile="fast_then_slow",
        timeout_s=6.0,
        phase_name="descend_to_grasp",
    )
    ctx.set_gripper(0.0, phase_name="close_gripper")
    ctx.move_relative(dz=0.03, speed=0.05, phase_name="micro_lift_reveal")
    if not ctx.require("cup is lifted clear of the table", phase_name="verify_lift"):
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
