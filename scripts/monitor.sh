#!/usr/bin/env bash
# Read-only live joint monitor: rt/lowstate -> an auto-refreshing web page.
# Never publishes LowCmd and never requests a sport action, so it is safe to run
# beside another controller (including the isolated MuJoCo simulation on lo/77).
set -euo pipefail
refactor_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -lt 1 || "$1" == --help || "$1" == -h ]]; then
  echo "Usage: $0 --iface ROBOT_INTERFACE [--domain-id 0] [--port 8848] [--hz 5]"
  echo "          [--window 5] [--host 127.0.0.1] [--dry-run]"
  echo
  echo "  --iface     实机网卡（如 enp12s0），仿真用 lo 并配 --domain-id 77"
  echo "  --hz        页面刷新率，默认 5（最小 50ms 间隔）"
  echo "  --window    中位数统计窗口（秒），默认 5"
  echo "  --dry-run   不碰 DDS，只把页面起来（页面显示“等待数据”）"
  echo
  echo "  read-only: 只订阅 rt/lowstate + rt/sportmodestate，不发布 LowCmd"
  exit 0
fi
conda_root="${SIM2REAL_CONDA_ROOT:-$HOME/miniconda3}"
export PYTHONPATH="${refactor_root}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec "${SIM2REAL_SDK_PYTHON:-$conda_root/envs/deploy/bin/python}" -B -u \
  -m sim2real.cli.monitor_joints "$@"
