#!/usr/bin/env bash
# Separate physical commissioning entry; no motion without --execute and MOVE.
set -euo pipefail
refactor_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -lt 2 || "$1" == --help || "$1" == -h ]]; then
  echo "Usage: $0 EXPORT_DIRECTORY ROBOT_INTERFACE [--dry-run | --execute] [--stand-only] [--duration 5]"
  exit 0
fi
model_dir="$(cd -- "$1" && pwd)"
robot_iface="$2"
shift 2
conda_root="${SIM2REAL_CONDA_ROOT:-$HOME/miniconda3}"
export PYTHONPATH="${refactor_root}/src${PYTHONPATH:+:${PYTHONPATH}}"
if [[ ! -f "$model_dir/policy.onnx" ]]; then
  "${SIM2REAL_EXPORT_PYTHON:-$conda_root/envs/env_isaaclab/bin/python}" -B -m sim2real.cli.export_onnx \
    "$model_dir" --output "${model_dir}_onnx"
  model_dir="${model_dir}_onnx"
fi
mkdir -p "$refactor_root/outputs/real"
run_dir="$(mktemp -d "$refactor_root/outputs/real/onnxreal_XXXXXXXX")"
"${SIM2REAL_MUJOCO_PYTHON:-$conda_root/envs/m2kdr/bin/python}" -B -m sim2real.cli.sdk_validate \
  prepare "$model_dir" --project-root "$refactor_root" --output "$run_dir/runtime.json"
echo "Real commissioning record directory: $run_dir"
exec "${SIM2REAL_SDK_PYTHON:-$conda_root/envs/deploy/bin/python}" -B -m sim2real.cli.onnx_real \
  "$run_dir/runtime.json" --iface "$robot_iface" "$@"
