#!/usr/bin/env bash
# Launch one human-monitored iteration round on agilex-1.
#   usage: bash demos/run_iteration.sh <round> [seed] [exp_id]
# Program: agent_workspace/place_empty_cup/policy_v<round>.py
# Monitor: configs/monitor_human_iter.yaml (3 cameras, 200 ms latency, 1000 ms non-blocking wait)
# Perception: policy-side RGB-D vision only (runner refuses GT oracle monitor backends)
# Perceive: configs/perceive_vision.yaml (no synthetic locate bias; no scripted relocation by default)
set -e
source ~/miniconda3/etc/profile.d/conda.sh
conda activate RoboTwin
cd /home/agilex/robotwin_act_until
export DISPLAY=:0 ROBOTWIN_VIEWER=0

ROUND="$1"
SEED="${2:-$1}"
EXP_ID="${3:-$(printf 'iter%02d_v%d_seed%d' "$ROUND" "$ROUND" "$SEED")}"
POLICY="agent_workspace/place_empty_cup/policy_v${ROUND}.py"

exec python -m harness.runner run --task place_empty_cup \
  --policy "$POLICY" \
  --monitor configs/monitor_human_iter.yaml \
  --perceive configs/perceive_vision.yaml \
  --seed "$SEED" --exp-id "$EXP_ID" --human-ready-gate
