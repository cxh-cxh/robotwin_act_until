"""Pick and place with one horizontal correction after carrying the object."""
import math

from harness.primitives import PolicyContext
from harness.schemas import ALOHA_TCP_OFFSET_M, Pose3D, Translate


def run_policy(ctx: PolicyContext, task_info: dict) -> None:
    target_name, destination_name = task_info["target"], task_info["receptacle"]
    target, destination = ctx.locate(target_name), ctx.locate(destination_name)
    if target is None or destination is None:
        raise RuntimeError("Could not locate both semantic slots with usable depth")

    x, y, _ = target.center
    dx, dy, _ = destination.center
    ctx.select_arm("right" if x > 0 else "left")
    approach_z = target.top_z + ALOHA_TCP_OFFSET_M + 0.06
    if not ctx.move_to(Pose3D.top_down(x, y, approach_z), speed=0.18, phase_name="approach_target"):
        return

    aligned = f"the open fingers straddle the upper part of the {target_name}"
    grasp = ctx.act_until(
        Translate(axis="down", max_dist=0.09),
        until=aligned,
        abort_if=f"the fingers push or tip the {target_name}",
        speed=0.05, speed_profile="fast_then_slow", phase_name="descend_to_grasp",
    )
    if grasp.stopped_by != "complete":
        if grasp.stopped_by != "limit" or not ctx.require(aligned, phase_name="verify_grasp_alignment"):
            return
    grasp_z = ctx.get_ee_pose().z
    ctx.set_gripper(0.0, phase_name="close_gripper")
    if not ctx.move_relative(dz=0.07, speed=0.08, phase_name="lift_target"):
        return
    if not ctx.require(f"the {target_name} is held and clear of the table", phase_name="verify_lift"):
        return

    # The last grasp height and the destination surface give a bounded search for contact.
    landing_z = max(grasp_z, destination.top_z + ALOHA_TCP_OFFSET_M)
    travel_z = max(ctx.get_ee_pose().z, landing_z + 0.07)
    if not ctx.move_to(Pose3D.top_down(dx, dy, travel_z), speed=0.16, phase_name="carry_to_destination"):
        return
    ee = ctx.get_ee_pose()
    tolerance = 0.010
    if math.hypot(dx - ee.x, dy - ee.y) > tolerance:
        if not ctx.move_relative(dx=dx - ee.x, dy=dy - ee.y, speed=0.04, phase_name="correct_destination_xy"):
            return
        ee = ctx.get_ee_pose()
        if math.hypot(dx - ee.x, dy - ee.y) > tolerance:
            centered = f"the {target_name} is centered over the {destination_name} and safe to lower"
            if not ctx.require(centered, phase_name="verify_destination_xy"):
                return
    seated = f"the {target_name} is supported by the {destination_name} and ready to release"
    lower = ctx.act_until(
        Translate(axis="down", max_dist=travel_z - landing_z + 0.015),
        until=seated,
        abort_if=f"the {target_name} has slipped or is no longer over the {destination_name}",
        speed=0.045, speed_profile="fast_then_slow", phase_name="descend_to_place",
    )
    if lower.stopped_by != "complete":
        if lower.stopped_by != "limit" or not ctx.require(seated, phase_name="verify_contact"):
            return
    ctx.set_gripper(1.0, phase_name="open_gripper")
    if ctx.move_relative(dz=0.07, speed=0.10, phase_name="retreat"):
        ctx.require(f"the {target_name} is resting on the {destination_name}", phase_name="verify_place")
