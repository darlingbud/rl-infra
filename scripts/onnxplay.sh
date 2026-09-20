#!/usr/bin/env bash
# ONNX policy -> Unitree SDK -> local Unitree MuJoCo (not physical hardware).
set -euo pipefail
refactor_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -eq 0 || "$1" == --help || "$1" == -h ]]; then
  echo "Usage: bash $0 EXPORT_DIRECTORY [--dry-run] [--duration 60] [--stand-time 8] [--stand-kp 60] [--stand-kd 5]"
  echo "Starts local Unitree MuJoCo on lo/domain 77; never targets a real robot."
  exit 0
fi
model_dir="$(cd -- "$1" && pwd)"
shift
conda_root="${SIM2REAL_CONDA_ROOT:-$HOME/miniconda3}"
export_python="${SIM2REAL_EXPORT_PYTHON:-$conda_root/envs/env_isaaclab/bin/python}"
prepare_python="${SIM2REAL_MUJOCO_PYTHON:-$conda_root/envs/m2kdr/bin/python}"
sdk_python="${SIM2REAL_SDK_PYTHON:-$conda_root/envs/deploy/bin/python}"
simulator="${SIM2REAL_UNITREE_MUJOCO:-$HOME/work/unitree_mujoco/simulate/build/unitree_mujoco}"
export PYTHONPATH="${refactor_root}/src${PYTHONPATH:+:${PYTHONPATH}}"
if [[ ! -f "$model_dir/policy.onnx" ]]; then
  "$export_python" -B -m sim2real.cli.export_onnx "$model_dir" --output "${model_dir}_onnx"
  model_dir="${model_dir}_onnx"
fi
mkdir -p "$refactor_root/outputs/sdk"
run_dir="$(mktemp -d "$refactor_root/outputs/sdk/onnxplay_XXXXXXXX")"
"$prepare_python" -B -m sim2real.cli.sdk_validate prepare "$model_dir" \
  --project-root "$refactor_root" --output "$run_dir/runtime.json"
echo "SDK record directory: $run_dir"
exec "$sdk_python" -B -m sim2real.cli.sdk_validate run "$run_dir/runtime.json" \
  --simulator "$simulator" "$@"
