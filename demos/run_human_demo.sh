#!/usr/bin/env bash
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda activate RoboTwin
cd /home/agilex/robotwin_act_until
export DISPLAY=:0 ROBOTWIN_VIEWER=0
exec python -m harness.runner run --task place_empty_cup \
  --policy demos/human_act_until_policy.py \
  --monitor configs/monitor_human_live.yaml \
  --perceive configs/perceive_nominal.yaml \
  --seed 0 --exp-id human_demo --human-ready-gate
