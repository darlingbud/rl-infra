#!/usr/bin/env bash
# MuJoCo + ONNX Runtime in m2kdr; export-only work in env_isaaclab.
set -euo pipefail
refactor_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -eq 0 || "$1" == --help || "$1" == -h ]]; then
  echo "Usage: $0 EXPORT_DIRECTORY [--dynamics-model native|training] [--headless --duration 30 --start-frame 0 --speed 1]"
  exit 0
fi
model_dir="$(cd -- "$1" && pwd)"
shift
conda_root="${SIM2REAL_CONDA_ROOT:-$HOME/miniconda3}"
export_python="${SIM2REAL_EXPORT_PYTHON:-$conda_root/envs/env_isaaclab/bin/python}"
mujoco_python="${SIM2REAL_MUJOCO_PYTHON:-$conda_root/envs/m2kdr/bin/python}"
export PYTHONPATH="${refactor_root}/src${PYTHONPATH:+:${PYTHONPATH}}"
if [[ ! -f "$model_dir/policy.onnx" ]]; then
  "$export_python" -B -m sim2real.cli.export_onnx "$model_dir" --output "${model_dir}_onnx"
  model_dir="${model_dir}_onnx"
fi
exec "$mujoco_python" -B -m sim2real.cli.sim2sim "$model_dir" --project-root "$refactor_root" "$@"
