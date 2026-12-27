"""Operator demo: a human-monitored act_until descent with keyboard feedback in the terminal.

Run in an interactive terminal on agilex-1 (NOT through a non-interactive command runner):

  source ~/miniconda3/etc/profile.d/conda.sh && conda activate RoboTwin
  cd /home/agilex/robotwin_act_until
  DISPLAY=:0 ROBOTWIN_VIEWER=0 python -m harness.runner run \
      --task place_empty_cup \
      --policy demos/human_act_until_policy.py \
      --monitor configs/monitor_human_live.yaml \
      --perceive configs/perceive_nominal.yaml \
      --seed 0 --exp-id human_demo --no-video

Each prompt shows the current head-camera frame + the monitor conditions:
  Space = Continue    Enter = Complete    Esc = Abort    u = Unknown
The verdict is delivered after the configured 200 ms virtual latency, so overshoot/braking still apply.
"""
from harness.primitives import PolicyContext
from harness.schemas import Translate


def run_policy(ctx: PolicyContext, task_info: dict) -> None:
    cup = ctx.locate("cup")
    ctx.move_to(cup.to_pose(z_offset=0.10), speed=0.25, phase_name="approach_above_cup")
    ctx.act_until(
        Translate(axis="down", max_dist=0.11),
        until="the gripper fingers are around the cup rim",
        abort_if="the cup has tipped over or been pushed away",
        speed=0.06,
        speed_profile="fast_then_slow",
        timeout_s=8.0,
        phase_name="human_descend_to_grasp",
    )
    ctx.set_gripper(0.0, phase_name="close_gripper")
    ctx.move_relative(dz=0.03, speed=0.05, phase_name="micro_lift_reveal")
    ctx.require("the cup is lifted off the table", phase_name="verify_lift")
