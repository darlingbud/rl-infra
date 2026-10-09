#!/usr/bin/env bash
# 部署包（deploy.yaml 协议）-> 本地 Unitree MuJoCo SDK 仿真。
# 只建 lo / domain 77 的本地回环，永远不会连真机；指令在 world 系给定，由实测 heading 换算。
set -euo pipefail
if [[ $# -lt 1 || "$1" == --help || "$1" == -h ]]; then
  cat <<'USAGE'
Usage: bash sdk_deploy.sh PACKAGE_DIRECTORY [--simulate] [--plan "speed:seconds[:dir_deg],..."] [extra run flags]

  PACKAGE_DIRECTORY  deploy.yaml 协议包（deploy.yaml + policy.onnx）
  --simulate         真正起 MuJoCo；缺省只做离线预检（dry-run）
  --plan             指令计划，默认 "0.0:4,0.1:8,0.2:8,0.3:8"（键盘接管后作为初始值）
                     例："0.1:10,0.3:10:30" = 0.1 m/s 直行 10 s，再 0.3 m/s 边 30° 方向 10 s
  --keyboard/--no-keyboard
                     仿真时用键盘改速度矢量（默认开）：w/s 调速 ±0.05、a/d 转向 ±10°、
                     空格停车、r 方向归零、q 提前结束；非 TTY 自动降级为 --plan 脚本指令
  --arrow/--no-arrow 仿真时弹速度箭头窗口（默认开）：蓝=命令矢量、绿=实测矢量；--arrow-scale 调长度
  --kp/--kd          覆盖关节增益（对照实验用，另存 runtime_pd_override.json）

注意：不给 --duration 时，RL 相位只跑 plan 的总时长（例：plan "0.0:4,0.1:8" 就跑 12 s），
      跑满即正常收尾并关闭看板窗口 —— 想一直跑就给个大 --duration，再用 q / Ctrl+C 结束。
  extra run flags    其余透传给 sdk_validate run（--stand-time / --stand-hold / --duration / --joint-speed-mode ...）

输出：outputs/sdk/deploy_sdk_XXXXXXXX/{runtime.json,sdk_metrics.csv,command_metrics.csv,command_summary.json}

本入口面向"推理时没有参考轨迹"的指令驱动策略（起步：MimicKit amp_go2_steering_slow）。
残差 + 参考轨迹的动作类包继续用 scripts/onnxplay.sh。
USAGE
  exit 0
fi
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
package="$(cd -- "$1" && pwd)"
shift
export PYTHONPATH="${project_root}${PYTHONPATH:+:${PYTHONPATH}}"
conda_root="${SIM2REAL_CONDA_ROOT:-$HOME/miniconda3}"
prepare_python="${SIM2REAL_MUJOCO_PYTHON:-$conda_root/envs/m2kdr/bin/python}"
sdk_python="${SIM2REAL_SDK_PYTHON:-$conda_root/envs/deploy/bin/python}"
simulator="${SIM2REAL_UNITREE_MUJOCO:?请设置 SIM2REAL_UNITREE_MUJOCO=<unitree_mujoco 可执行文件路径>}"
mkdir -p "$project_root/outputs/sdk"
run_dir="$(mktemp -d "$project_root/outputs/sdk/deploy_sdk_XXXXXXXX")"
"$prepare_python" -B -m rl_infra.cli.sdk_deploy prepare "$package" --runtime "$run_dir/runtime.json"
echo "SDK record directory: $run_dir"
exec "$sdk_python" -B -m rl_infra.cli.sdk_deploy run "$run_dir/runtime.json" \
  --simulator "$simulator" "$@"
