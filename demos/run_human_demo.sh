#!/usr/bin/env bash
# Human-monitored pure-vision iteration launcher (round 1 by default).
# usage: bash demos/run_human_demo.sh [round] [seed] [exp_id]
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
exec bash "$HERE/run_iteration.sh" "${1:-1}" "${2:-${1:-1}}" "${3:-}"
