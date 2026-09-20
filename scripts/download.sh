#!/usr/bin/env bash
# Usage: ./scripts/download.sh 1|2|9|15 EXPERIMENT [RUN_NAME]
set -euo pipefail
refactor_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${refactor_root}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec "${SIM2REAL_PYTHON:-python3}" -B -m sim2real.cli.download --project-root "$refactor_root" "$@"
