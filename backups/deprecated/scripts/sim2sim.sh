#!/usr/bin/env bash
# 已归档（2026-09-23）：MuJoCo 直连闭环验证，标记为不可用。
#
# 归档原因：这套 MuJoCo 物理栈与训练（Isaac Lab）和实机（Unitree SDK + 官方 unitree_mujoco）
# 都不等价，无法用来判断策略是否可上真机。已核实的问题：
#   1) 加载的 MJCF 被动参数不同：native 关节阻尼 2.0 / frictionloss 0.2，训练同源模型为 0；
#      地面摩擦 native 1.0、同源 0.8、训练 sim.friction 0.8，官方仿真器 1.0。
#   2) 物理步长曾直接从训练 dt 取值（0.004 s），接触求解欠采样；改成 0.002 s 后同源模型不再失稳，
#      但 native 仍在约 6.3 s 摔倒。同一策略在同一时间窗内：SDK 链路 joint_rms≈0.03–0.05 rad，
#      此处 0.10–0.27 rad。
#   3) 该入口的记录不能作为验收结论：runs/<实验>/sim2sim-<UTC>/result.json 的 status 只表示
#      “跑满时长/窗口被关”，不代表策略合格。
#
# 替代入口：
#   scripts/onnxplay.sh  EXPORT_DIRECTORY   # SDK 仿真实机同链路（DDS LowCmd + unitree_mujoco）
#   scripts/onnxreal.sh  EXPORT_DIRECTORY   # 真机验证
#   scripts/play_motion.sh MOTION_NAME      # 参考轨迹纯运动学播放
#
# 保留原因：仅作历史对照与考古。默认拒绝运行；确需复现时显式设 SIM2REAL_ALLOW_DEPRECATED_SIM2SIM=1。
#
# 注意：`sim2real.cli.sim2sim.prepare` 仍被 scripts/onnxplay.sh 与 onnxreal.sh 的 prepare 阶段
# 复用（导出哈希/接口/轨迹一致性检查），因此 `src/sim2real/cli/sim2sim.py` 模块本身没有一起归档。
set -euo pipefail
if [[ "${SIM2REAL_ALLOW_DEPRECATED_SIM2SIM:-0}" != "1" ]]; then
  cat >&2 <<'EOF'
[已归档-不可用] sim2sim.sh 已于 2026-09-23 归档：MuJoCo 直连验证与训练/实机链路不等价，
                不能用于判断策略是否可用。详见 backups/deprecated/README.md。

替代入口：
  ./scripts/onnxplay.sh  EXPORT_DIRECTORY   # SDK 仿真（与实机同链路）
  ./scripts/onnxreal.sh  EXPORT_DIRECTORY   # 真机验证
  ./scripts/play_motion.sh MOTION_NAME      # 参考轨迹运动学播放

如确需复现历史结果，设置 SIM2REAL_ALLOW_DEPRECATED_SIM2SIM=1 后重试。
EOF
  exit 2
fi
# 归档位置：backups/deprecated/scripts/ -> 仓库根目录在上三级。
refactor_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
if [[ $# -eq 0 || "$1" == --help || "$1" == -h ]]; then
  echo "Usage: $0 EXPORT_DIRECTORY [--dynamics-model native|training] [--show-reference] [--loop-mode manifest|none|repeat] [--loop-stationary-s SECONDS]"
  echo "                      [--headless --duration 30 --start-frame 0 --speed 1]"
  echo "--show-reference draws the reference as a non-colliding ghost in the same scene;"
  echo "--loop-mode/--loop-stationary-s only change the replayed reference (recorded as viewing_override)."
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
