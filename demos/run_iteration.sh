#!/usr/bin/env bash
# Launch one human-monitored iteration round on agilex-1.
#   usage: bash demos/run_iteration.sh <round> [seed] [exp_id] [monitor_config]
# Program: agent_workspace/place_empty_cup/policy_v<round>.py
# Monitor defaults to head-only, with configs/monitor_human_iter.yaml as the three-camera control.
# Perception: frozen RGB-D coarse anchors; start GroundingDINO on loopback before running.
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda activate RoboTwin
cd /home/agilex/robotwin_act_until
export DISPLAY=:0 ROBOTWIN_VIEWER=0

ROUND="$1"
SEED="${2:-$1}"
EXP_ID="${3:-$(printf 'iter%02d_v%d_seed%d' "$ROUND" "$ROUND" "$SEED")}"
POLICY="agent_workspace/place_empty_cup/policy_v${ROUND}.py"
MONITOR="${4:-configs/monitor_human_head_only.yaml}"

exec python -m harness.runner run --task place_empty_cup \
  --policy "$POLICY" \
  --monitor "$MONITOR" \
  --perceive configs/perceive_vision.yaml \
  --seed "$SEED" --exp-id "$EXP_ID" --human-ready-gate
