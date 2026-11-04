#!/usr/bin/env bash
# Local SDK -> Unitree MuJoCo; never a physical robot interface.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# == 0 || "$1" == --help || "$1" == -h ]]; then
  echo 'Usage: bash scripts/onnxplay.sh ONNX_EXPORT [--duration SECONDS] [--stand-time 6]'
  echo '       [--stand-hold 0.5] [--rl-ramp 0.5] [--handoff-time 0.5] [--headless] [--dry-run]'
  echo 'Default duration: complete trained reference. Fixed DDS: lo/domain 77.'
  exit 0
fi
model="$(cd -- "$1" && pwd)"; shift
conda_root="${SIM2REAL_CONDA_ROOT:-$HOME/miniconda3}"
prepare_python="${SIM2REAL_MUJOCO_PYTHON:-$conda_root/envs/m2kdr/bin/python}"
sdk_python="${SIM2REAL_SDK_PYTHON:-$conda_root/envs/deploy/bin/python}"
simulator="${SIM2REAL_UNITREE_MUJOCO:-$HOME/work/unitree_mujoco/simulate/build/unitree_mujoco}"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
prepare_args=(); run_args=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --loop-mode|--loop-stationary-s|--motion)
      [[ $# -ge 2 ]] || { echo "$1 requires a value" >&2; exit 2; }
      prepare_args+=("$1" "$2"); shift 2 ;;
    --show-reference)
      echo '[onnxplay] Shadow window removed; ignoring legacy --show-reference.' >&2
      shift ;;
    *) run_args+=("$1"); shift ;;
  esac
done
if [[ ! -f "$model/policy.onnx" ]]; then
  "${SIM2REAL_EXPORT_PYTHON:-$conda_root/envs/env_isaaclab/bin/python}" -B -m rl_infra.cli.export_onnx \
    "$model" --output "${model}_onnx"
  model="${model}_onnx"
fi
mkdir -p "$root/outputs/sdk"
run_dir="$(mktemp -d "$root/outputs/sdk/onnxplay_XXXXXXXX")"
"$prepare_python" -B -m rl_infra.validation.evaluation.sdk prepare "$model" --project-root "$root" \
  --output "$run_dir/runtime.json" "${prepare_args[@]}"
echo "SDK record directory: $run_dir"
exec "$sdk_python" -B -m rl_infra.validation.evaluation.sdk run "$run_dir/runtime.json" \
  --simulator "$simulator" "${run_args[@]}"
