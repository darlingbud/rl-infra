#!/usr/bin/env bash
# Usage: ./scripts/play_motion.sh MOTION_NAME [player options]
# Set SIM2REAL_PYTHON to an interpreter with MuJoCo, NumPy, Hydra and OmegaConf.
set -euo pipefail

refactor_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
player_python="${SIM2REAL_PYTHON:-python}"
if [[ $# -eq 0 || "$1" == "--help" || "$1" == "-h" ]]; then
    echo "Usage: $0 MOTION_NAME [--speed 0.5] [--hold 0.2] [--paused] [--headless-check]"
    echo "MOTION_NAME is a directory under assets/motions: NAME or SUBDIR/NAME (one level at most)."
    if [[ $# -eq 0 ]]; then exit 2; fi
    exit 0
fi
motion_name="$1"
shift
# 允许一层子目录（dance/<名>、step/<名>）：拒绝绝对路径、反斜杠、空段、上跳段与隐藏目录；
# 其余非法形式由下面的存在性检查兜住。
if [[ "$motion_name" == /* || "$motion_name" == -* || "$motion_name" == .* || "$motion_name" == *\\* \
      || "$motion_name" == *//* || "$motion_name" == */ || "$motion_name" == *..* ]]; then
    echo "Invalid motion name: $motion_name (use NAME or SUBDIR/NAME under assets/motions)" >&2
    exit 2
fi
motion_package="${refactor_root}/assets/motions/${motion_name}"
if [[ ! -f "${motion_package}/motion.npz" || ! -f "${motion_package}/motion_manifest.json" ]]; then
    echo "Motion package missing: ${motion_package} (requires motion.npz and motion_manifest.json)" >&2
    exit 2
fi

export PYTHONPATH="${refactor_root}${PYTHONPATH:+:${PYTHONPATH}}"
exec "$player_python" -B -m rl_infra.cli.play_motion \
    --project-root "$refactor_root" \
    --motion "$motion_package" \
    "$@"
