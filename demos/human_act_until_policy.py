"""Operator demo: a human-monitored act_until descent with keyboard/mouse feedback in a standalone GUI window.

The window merges RoboTwin's live 3-camera monitor (HEAD CAMERA / LEFT WRIST / RIGHT WRIST) with the human
feedback panel (conditions + verdict buttons). Run from any shell on agilex-1:

  source ~/miniconda3/etc/profile.d/conda.sh && conda activate RoboTwin
  cd /home/agilex/robotwin_act_until
  DISPLAY=:0 ROBOTWIN_VIEWER=0 python -m harness.runner run \
      --task place_empty_cup \
      --policy demos/human_act_until_policy.py \
      --monitor configs/monitor_human_live.yaml \
      --perceive configs/perceive_nominal.yaml \
      --seed 0 --exp-id human_demo --no-video

Controls: Space = Continue, Enter = Complete, Esc = Abort, U = Unknown (or click the buttons).
The verdict is delivered after the configured 200 ms virtual latency, so overshoot/braking still apply.
"""
from harness.primitives import PolicyContext
from harness.schemas import Translate


def run_policy(ctx: PolicyContext, task_info: dict) -> None:
    cup = ctx.locate("cup")
    ctx.move_to(cup.to_pose(z_offset=0.10), speed=0.25, phase_name="approach_above_cup")
    ctx.act_until(
        Translate(axis="down", max_dist=0.13),
        until="the gripper fingers are around the cup rim",
        abort_if="the cup has tipped over or been pushed away",
        speed=0.06,
        speed_profile="constant",
        timeout_s=8.0,
        phase_name="human_descend_to_grasp",
    )
    ctx.set_gripper(0.0, phase_name="close_gripper")
    ctx.move_relative(dz=0.03, speed=0.05, phase_name="micro_lift_reveal")
    ctx.require("the cup is lifted off the table", phase_name="verify_lift")
