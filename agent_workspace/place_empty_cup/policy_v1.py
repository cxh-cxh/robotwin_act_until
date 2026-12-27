"""Policy v1 for place_empty_cup (round 1, written from the blank template).

Perceive: locate the cup (grasp anchor) and the coaster (placement anchor) at the start.
Act:
  1. approach above the cup; descend under monitor feedback until the fingers are around the rim;
  2. close the gripper, lift a little, and verify with the monitor that the cup left the table;
  3. move above the coaster at the same grasp height + clearance; lower under monitor feedback until
     the cup is seated on the coaster; release, retreat, and verify the cup rests on the coaster.
"""
from harness.primitives import PolicyContext
from harness.schemas import Pose3D, Translate


def run_policy(ctx: PolicyContext, task_info: dict) -> None:
    cup = ctx.locate("cup")
    coaster = ctx.locate("coaster")

    # ---- grasp ----
    ctx.move_to(cup.to_pose(z_offset=0.10), speed=0.25, phase_name="approach_above_cup")
    ctx.act_until(
        Translate(axis="down", max_dist=0.14),
        until="the gripper fingers are around the cup rim",
        abort_if="the cup has been tipped over or pushed away",
        speed=0.06,
        timeout_s=6.0,
        phase_name="descend_to_grasp",
    )
    ctx.set_gripper(0.0, phase_name="close_gripper")
    ctx.move_relative(dz=0.05, speed=0.08, phase_name="lift_cup")
    if not ctx.require("the cup is lifted off the table", phase_name="verify_lift"):
        # grasp not confirmed: reopen and back away instead of carrying on
        ctx.set_gripper(1.0, phase_name="reopen_after_failed_lift")
        ctx.move_relative(dz=0.08, speed=0.12, phase_name="retreat_after_failed_lift")
        return

    # ---- place ----
    # cup.z is the EE height at which the cup was grasped (cup on the table); use it as the reference
    # grasp height above the coaster anchor and leave 9 cm clearance for the transfer move.
    place_z = cup.z + 0.09
    ctx.move_to(Pose3D(coaster.x, coaster.y, place_z, quat=cup.quat), speed=0.20, phase_name="move_above_coaster")
    ctx.act_until(
        Translate(axis="down", max_dist=0.15),
        until="the cup is seated on the coaster",
        abort_if="the cup has slipped out of the gripper",
        speed=0.05,
        timeout_s=6.0,
        phase_name="descend_to_place",
    )
    ctx.set_gripper(1.0, phase_name="open_gripper")
    ctx.move_relative(dz=0.08, speed=0.10, phase_name="retreat")
    ctx.require("the cup is resting on the coaster", phase_name="verify_place")
