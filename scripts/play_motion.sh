#!/usr/bin/env bash
# Usage: ./scripts/play_motion.sh MOTION_NAME [player options]
# Set SIM2REAL_PYTHON to an interpreter with MuJoCo, NumPy, Hydra and OmegaConf.
set -euo pipefail

refactor_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
player_python="${SIM2REAL_PYTHON:-python}"
if [[ $# -eq 0 || "$1" == "--help" || "$1" == "-h" ]]; then
    echo "Usage: $0 MOTION_NAME [--speed 0.5] [--hold 0.2] [--paused] [--headless-check]"
    echo "MOTION_NAME is a directory directly under assets/motions."
    if [[ $# -eq 0 ]]; then exit 2; fi
    exit 0
fi
motion_name="$1"
shift
if [[ "$motion_name" == .* || "$motion_name" == -* || "$motion_name" == */* || "$motion_name" == *\\* ]]; then
    echo "Invalid motion name: $motion_name (use a directory name, not a path)" >&2
    exit 2
fi
motion_package="${refactor_root}/assets/motions/${motion_name}"
if [[ ! -f "${motion_package}/motion.npz" || ! -f "${motion_package}/motion_manifest.json" ]]; then
    echo "Motion package missing: ${motion_package} (requires motion.npz and motion_manifest.json)" >&2
    exit 2
fi

export PYTHONPATH="${refactor_root}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec "$player_python" -B -m sim2real.cli.play_motion \
    --project-root "$refactor_root" \
    --motion "$motion_package" \
    robot=go2_dual "$@"
