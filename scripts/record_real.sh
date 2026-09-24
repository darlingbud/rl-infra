#!/usr/bin/env bash
# Record one robot motion from rt/lowstate + rt/sportmodestate.
# Observes and asks for a built-in sport action; never publishes LowCmd.
# Offline by default: without --execute this only prints the plan.
set -euo pipefail
refactor_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -lt 1 || "$1" == --help || "$1" == -h ]]; then
  echo "Usage: $0 --iface ROBOT_INTERFACE [--action frontjump] [--trigger sdk|manual]"
  echo "          [--stand-first] [--preroll 4] [--duration 16] [--check-only] [--execute] [--yes]"
  echo
  echo "  --check-only   verify the telemetry streams only (no motion, no --execute needed)"
  echo "  --stand-first  ask the robot for its own stand and wait for the gate before the action"
  echo "  --trigger manual  record while the operator uses the remote/app"
  exit 0
fi
conda_root="${SIM2REAL_CONDA_ROOT:-$HOME/miniconda3}"
export PYTHONPATH="${refactor_root}/src${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p "${refactor_root}/outputs/real"
exec "${SIM2REAL_SDK_PYTHON:-$conda_root/envs/deploy/bin/python}" -B \
  -m sim2real.cli.record_real "$@"
