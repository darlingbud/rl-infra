#!/usr/bin/env bash
set -euo pipefail
refactor_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# == 0 || "$1" == --help || "$1" == -h ]]; then
  echo "Usage: bash $0 MODEL [--output NEW_DIRECTORY] [--duration 60] [--dry-run] [--stand-time 3]"
  echo "Only local MuJoCo on lo/domain 77; no physical robot connection."
  exit 0
fi
collection_model="$(cd -- "$1" && pwd)"
shift
collection_output="$refactor_root/outputs/collection/sdk_$(date +%Y%m%dT%H%M%S)_$$"
collection_duration=60
collection_args=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --output) collection_output="$2"; shift 2 ;;
    --duration) collection_duration="$2"; shift 2 ;;
    *) collection_args+=("$1"); shift ;;
  esac
done
conda_root="${SIM2REAL_CONDA_ROOT:-$HOME/miniconda3}"
collection_simulator="${SIM2REAL_UNITREE_MUJOCO:-$HOME/work/unitree_mujoco/simulate/build/unitree_mujoco}"
export PYTHONPATH="$refactor_root/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ ! -f "$collection_model/policy.onnx" ]]; then
  "${SIM2REAL_EXPORT_PYTHON:-$conda_root/envs/env_isaaclab/bin/python}" -m sim2real.cli.export_onnx \
    "$collection_model" --output "${collection_model}_onnx"
  collection_model="${collection_model}_onnx"
fi
"${SIM2REAL_MUJOCO_PYTHON:-$conda_root/envs/m2kdr/bin/python}" -m sim2real.cli.collect_sdk prepare \
  "$collection_model" --project-root "$refactor_root" --output "$collection_output" --duration "$collection_duration" \
  --simulator "$collection_simulator"
exec "${SIM2REAL_SDK_PYTHON:-$conda_root/envs/deploy/bin/python}" -m sim2real.cli.collect_sdk run \
  "$collection_output/runtime.json" \
  --simulator "$collection_simulator" "${collection_args[@]}"
