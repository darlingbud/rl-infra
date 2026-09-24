#!/usr/bin/env bash
# Real-robot motor modes: damping for N seconds, then zero torque (limp).
# Same interface as onnxreal.sh: EXPORT_DIRECTORY ROBOT_INTERFACE [flags]
# It releases the sport service and takes over LowCmd, so it asks the operator to
# type MOVE first. Use --dry-run to print the plan without touching the robot.
set -euo pipefail
refactor_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -lt 2 || "$1" == --help || "$1" == -h ]]; then
  echo "Usage: $0 EXPORT_DIRECTORY ROBOT_INTERFACE [--dry-run | --execute]"
  echo "          [--damp-seconds 5] [--damp-kd 5] [--limp-seconds 0]"
  echo
  echo "  --dry-run        离线：只打印计划，不初始化 DDS、不下发 LowCmd"
  echo "  --execute        真的接管（需要交互输入 MOVE 确认）"
  echo "  --damp-seconds   阻尼时长，默认 5s（Kp=0, Kd=--damp-kd）"
  echo "  --damp-kd        阻尼系数，默认 5"
  echo "  --limp-seconds   无力时长，默认 0 = 一直保持到 Ctrl+C（Kp=0, Kd=0）"
  echo
  echo "  注意：两个模式都不支撑机身，机器人会落到地面上；退出时先做一次阻尼再停止下发。"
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
mkdir -p "${refactor_root}/outputs/real"
run_dir="$(mktemp -d "${refactor_root}/outputs/real/motor_modes_XXXXXXXX")"
"${SIM2REAL_MUJOCO_PYTHON:-$conda_root/envs/m2kdr/bin/python}" -B -m sim2real.cli.sdk_validate \
  prepare "$model_dir" --project-root "$refactor_root" --output "$run_dir/runtime.json"
echo "Motor-mode record directory: $run_dir"
exec "${SIM2REAL_SDK_PYTHON:-$conda_root/envs/deploy/bin/python}" -B -u -m sim2real.cli.motor_modes \
  "$run_dir/runtime.json" --iface "$robot_iface" "$@"
