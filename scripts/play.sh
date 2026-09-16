#!/usr/bin/env bash
# Usage: ./scripts/play.sh EXPORT_DIRECTORY_OR_POLICY_PT [--headless --duration 5]
set -euo pipefail
refactor_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
play_python="${SIM2REAL_PYTHON:-python}"
export PYTHONPATH="${refactor_root}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec "$play_python" -B -m sim2real.cli.play --project-root "$refactor_root" "$@"
