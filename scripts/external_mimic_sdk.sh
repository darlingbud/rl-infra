#!/usr/bin/env bash
# External 165-D package; local loopback SDK simulator only, never real hardware.
set -euo pipefail
if [[ $# -lt 1 || "$1" == --help || "$1" == -h ]]; then
  echo "Usage: bash $0 PACKAGE_DIRECTORY [--simulate] [--duration 30]"
  exit 0
fi
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
package="$(cd -- "$1" && pwd)"
shift
export PYTHONPATH="${project_root}/src${PYTHONPATH:+:${PYTHONPATH}}"
conda_root="${SIM2REAL_CONDA_ROOT:-$HOME/miniconda3}"
mkdir -p "$project_root/outputs/sdk"
run_dir="$(mktemp -d "$project_root/outputs/sdk/external_mimic_XXXXXXXX")"
"${SIM2REAL_MUJOCO_PYTHON:-$conda_root/envs/m2kdr/bin/python}" -B \
  "$project_root/tools/diagnostics/external_mimic_sdk.py" \
  --package "$package" --runtime "$run_dir/runtime.json"
exec "${SIM2REAL_SDK_PYTHON:-$conda_root/envs/deploy/bin/python}" -B \
  "$project_root/tools/diagnostics/external_mimic_sdk.py" --runtime "$run_dir/runtime.json" "$@"
