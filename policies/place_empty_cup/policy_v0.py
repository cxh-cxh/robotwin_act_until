"""G1 naive policy: straight act_until runs, constant speed, no refactoring, no verification micro-motion."""
from harness.primitives import PolicyContext
from harness.schemas import MoveToward, Pose3D, Translate


def run_policy(ctx: PolicyContext, task_info: dict) -> None:
    cup = ctx.locate("cup")
    coaster = ctx.locate("coaster")
    place_z = coaster.z + task_info["object_grasp_offset_z"] + 0.006
    off_x, off_y = task_info.get("object_offset_xy", [0.0, 0.0])
    place_x, place_y = coaster.x + off_x, coaster.y + off_y

    ctx.move_to(cup.to_pose(z_offset=0.10), speed=0.25, phase_name="approach_above_cup")
    ctx.act_until(
        Translate(axis="down", max_dist=0.11),
        until="gripper fingers straddle mug rim",
        abort_if="mug tipped over or pushed away",
        speed=0.08,
        timeout_s=6.0,
        phase_name="descend_to_grasp",
    )
    ctx.set_gripper(0.0, phase_name="close_gripper")
    ctx.move_relative(dz=0.08, speed=0.10, phase_name="lift_cup")

    ctx.move_to(Pose3D(place_x, place_y, place_z + 0.09, quat=cup.quat), speed=0.20, phase_name="move_above_coaster")
    ctx.act_until(
        MoveToward(Pose3D(place_x, place_y, place_z - 0.02, quat=cup.quat)),
        until="cup seated on target coaster",
        abort_if="cup slipped out of gripper",
        speed=0.08,
        timeout_s=6.0,
        phase_name="descend_to_place",
    )
    ctx.set_gripper(1.0, phase_name="open_gripper")
    ctx.move_relative(dz=0.08, speed=0.10, phase_name="retreat")
    ctx.require("cup resting on target coaster", phase_name="verify_place")
