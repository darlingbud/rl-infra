#!/usr/bin/env bash
# External 165-D package only. Requires --execute plus interactive MOVE to move.
set -euo pipefail
if [[ $# -lt 2 || "$1" == --help || "$1" == -h ]]; then
  echo "Usage: bash $0 PACKAGE_DIRECTORY ROBOT_INTERFACE [--dry-run | --execute] [--duration 5]"
  exit 0
fi
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
package="$(cd -- "$1" && pwd)"
iface="$2"
shift 2
export PYTHONPATH="${project_root}/src${PYTHONPATH:+:${PYTHONPATH}}"
conda_root="${SIM2REAL_CONDA_ROOT:-$HOME/miniconda3}"
mkdir -p "$project_root/outputs/real"
run_dir="$(mktemp -d "$project_root/outputs/real/external_kaihe_XXXXXXXX")"
"${SIM2REAL_MUJOCO_PYTHON:-$conda_root/envs/m2kdr/bin/python}" -B \
  "$project_root/tools/diagnostics/external_mimic_sdk.py" \
  --package "$package" --runtime "$run_dir/runtime.json"
echo "External policy real record directory: $run_dir"
exec "${SIM2REAL_SDK_PYTHON:-$conda_root/envs/deploy/bin/python}" -B \
  "$project_root/tools/diagnostics/external_mimic_real.py" \
  "$run_dir/runtime.json" --iface "$iface" "$@"
