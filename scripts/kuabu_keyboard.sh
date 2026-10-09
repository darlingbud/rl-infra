#!/usr/bin/env bash
# 键盘触发的「左右胯部」分段播放（unitree_rl_lab / boss_model 导出的策略包）。
# 真机必须先 --dry-run 自检，再 --iface <网口> --execute，并在终端输入 MOVE 才接管。
set -euo pipefail
refactor_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -lt 1 || "$1" == --help || "$1" == -h ]]; then
  cat <<'USAGE'
Usage: kuabu_keyboard.sh PACKAGE_DIR [选项]

  PACKAGE_DIR  unitree_rl_lab 策略包目录（含 exported/policy.onnx 与 params/deploy.yaml）

① 离线自检（不初始化 DDS、不下发命令）：
  bash scripts/kuabu_keyboard.sh imports/boss_model/<包名> --dry-run

② 真机（终端按键：a=左胯  d=右胯  s/空格=回站姿  q=退出）：
  bash scripts/kuabu_keyboard.sh imports/boss_model/<包名> --iface enp12s0 --execute

常用可选参数：
  --left-start/--left-end      左胯段帧区间（默认 0 65）
  --right-start/--right-end    右胯段帧区间（默认 65 131）
  --idle-frame                 站姿冻结帧（默认 131：位置在站姿且参考速度为零）
  --clip-ramp                  切换后残差加载秒数（默认 0.5，0 关闭）
  --run-time                   最长运行秒数（默认 0 = 按 q 才退出）
  --motion-csv                 覆盖包内 params/*_deploy_50hz.csv
  --out                        桥接 runtime 与日志目录（默认 outputs/kuabu/<包名>）
USAGE
  exit 0
fi
package_dir="$(cd -- "$1" && pwd)"
shift 1
conda_root="${SIM2REAL_CONDA_ROOT:-$HOME/miniconda3}"
export PYTHONPATH="${refactor_root}${PYTHONPATH:+:${PYTHONPATH}}"
cd "$refactor_root"
exec "${SIM2REAL_SDK_PYTHON:-$conda_root/envs/deploy/bin/python}" -B -m rl_infra.cli.kuabu_keyboard \
  "$package_dir" "$@"
