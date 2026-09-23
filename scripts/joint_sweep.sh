#!/usr/bin/env bash
# Real-robot joint friction sweep: constant-velocity segments, +/- symmetric,
# optional Kd-variant segments for Kp calibration.
# Same interface as onnxreal.sh: EXPORT_OR_RUNTIME ROBOT_INTERFACE [flags]
# It releases the sport service and takes over LowCmd, so it asks the operator to
# type MOVE first. The robot must be hanging with all four feet off the ground:
# the entry checks foot_force and aborts if the legs are still standing.
# Use --dry-run to print the plan without touching the robot.
set -euo pipefail
refactor_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ "${1:-}" == --analyze || "${1:-}" == --help || "${1:-}" == -h ]]; then
  echo "Usage: $0 EXPORT_OR_RUNTIME ROBOT_INTERFACE [--dry-run | --execute] [flags]"
  echo
  echo "  --dry-run                    离线：只打印计划，不初始化 DDS、不下发 LowCmd"
  echo "  --execute                    真的接管（需要交互输入 MOVE 确认）"
  echo "  --sweep-joints FR_calf_joint,FR_thigh_joint   要扫的关节（SDK 名）"
  echo "  --speeds 0.2 0.5 1.0 2.0     恒速段速度 rad/s（≥0.2）"
  echo "  --rounds 2                   重复轮数（≥2 才给可重复性）"
  echo "  --travel 0.6                 往返总弧度（两侧对称）"
  echo "  --kd-scale 3                 同速度下额外跑一遍放大 Kd（标定 Kp；1 = 不跑）"
  echo "  --max-foot-force-n 30        四足总压力上限，超过说明没吊起来；0 = 关闭检查"
  echo
  echo "  注意：运行时机器人不自带站立控制，必须吊带吊起、四足离地。"
  echo "  离线拟合（不需要机器人）：$0 --analyze outputs/real/joint_sweep_xxx/joint_sweep.csv"
  exit 0
fi
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 EXPORT_OR_RUNTIME ROBOT_INTERFACE [--dry-run | --execute] [flags]" >&2
  exit 2
fi
conda_root="${SIM2REAL_CONDA_ROOT:-$HOME/miniconda3}"
export PYTHONPATH="${refactor_root}/src${PYTHONPATH:+:${PYTHONPATH}}"
if [[ "$1" == --analyze ]]; then
  exec "${SIM2REAL_SDK_PYTHON:-$conda_root/envs/deploy/bin/python}" -B -u \
    -m sim2real.cli.joint_sweep "$@"
fi
if [[ $# -lt 2 ]]; then
  echo "Usage: $0 EXPORT_OR_RUNTIME ROBOT_INTERFACE [--dry-run | --execute] [flags]" >&2
  exit 2
fi
model_dir="$(cd -- "$1" && pwd)"
robot_iface="$2"
shift 2
if [[ -d "$model_dir" && ! -f "$model_dir/policy.onnx" ]]; then
  "${SIM2REAL_EXPORT_PYTHON:-$conda_root/envs/env_isaaclab/bin/python}" -B -m sim2real.cli.export_onnx \
    "$model_dir" --output "${model_dir}_onnx"
  model_dir="${model_dir}_onnx"
fi
mkdir -p "${refactor_root}/outputs/real"
run_dir="$(mktemp -d "${refactor_root}/outputs/real/joint_sweep_XXXXXXXX")"
if [[ -f "$model_dir/policy.onnx" ]]; then
  "${SIM2REAL_MUJOCO_PYTHON:-$conda_root/envs/m2kdr/bin/python}" -B -m sim2real.cli.sdk_validate \
    prepare "$model_dir" --project-root "$refactor_root" --output "$run_dir/runtime.json"
  runtime="$run_dir/runtime.json"
else
  runtime="$model_dir"
fi
echo "Joint-sweep record directory: $run_dir"
exec "${SIM2REAL_SDK_PYTHON:-$conda_root/envs/deploy/bin/python}" -B -u -m sim2real.cli.joint_sweep \
  "$runtime" --iface "$robot_iface" "$@"
