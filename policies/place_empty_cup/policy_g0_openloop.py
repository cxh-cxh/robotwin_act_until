"""G0 open-loop baseline: no act_until, no monitor; blind execute from noisy locate()."""
from harness.primitives import PolicyContext
from harness.schemas import Pose3D


def run_policy(ctx: PolicyContext, task_info: dict) -> None:
    cup = ctx.locate("cup")
    coaster = ctx.locate("coaster")
    place_z = coaster.z + task_info["object_grasp_offset_z"] + 0.006
    off_x, off_y = task_info.get("object_offset_xy", [0.0, 0.0])
    place_x, place_y = coaster.x + off_x, coaster.y + off_y

    ctx.move_to(cup.to_pose(z_offset=0.10), speed=0.25, phase_name="g0_above_cup")
    ctx.move_to(cup.to_pose(z_offset=0.0), speed=0.10, phase_name="g0_descend_blind")
    ctx.set_gripper(0.0, phase_name="g0_close_gripper")
    ctx.move_relative(dz=0.08, speed=0.10, phase_name="g0_lift")

    ctx.move_to(Pose3D(place_x, place_y, place_z + 0.09, quat=cup.quat), speed=0.20, phase_name="g0_above_coaster")
    ctx.move_to(Pose3D(place_x, place_y, place_z, quat=cup.quat), speed=0.08, phase_name="g0_place_blind")
    ctx.set_gripper(1.0, phase_name="g0_open_gripper")
    ctx.move_relative(dz=0.08, speed=0.10, phase_name="g0_retreat")
