#!/usr/bin/env bash
# Direct MuJoCo closed-loop verification of a native ONNX export.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -eq 0 || "$1" == --help || "$1" == -h ]]; then
    echo "Usage: bash scripts/sim2sim.sh ONNX_EXPORT [--headless] [--video] [--duration 10] [--show-reference]"
    exit 0
fi
model_dir="$(cd -- "$1" && pwd)"
shift
conda_root="${SIM2REAL_CONDA_ROOT:-$HOME/miniconda3}"
mujoco_python="${SIM2REAL_MUJOCO_PYTHON:-$conda_root/envs/m2kdr/bin/python}"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
exec "$mujoco_python" -B -m rl_infra.cli.sim2sim "$model_dir" --project-root "$root" "$@"
