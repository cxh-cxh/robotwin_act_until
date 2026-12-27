"""Policy for task: place_empty_cup

Read API.md for the primitive reference. Only policy_v*.py and feedback_profile.md in this workspace may be edited.
"""
from harness.primitives import PolicyContext
from harness.schemas import MoveToward, Pose3D, Translate


def run_policy(ctx: PolicyContext, task_info: dict) -> None:
    # task_info == {"task": ..., "instruction": ...}
    # Generic structure:
    #   1) perceive from RGB-D cameras only:
    #      frame = ctx.get_camera_frame("head_camera")
    #      # frame.rgb, frame.depth_m, frame.world_points, frame.intrinsic, frame.extrinsic_cv
    #   2) choose the active arm from the visual observation:
    #      ctx.select_arm("left" or "right")
    #   3) act: ctx.move_to / ctx.move_relative / ctx.set_gripper
    #   4) close the loop with the monitor: ctx.act_until / ctx.check / ctx.require / ctx.nudge_until
    pass
