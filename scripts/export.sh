#!/usr/bin/env bash
# Usage: ./scripts/export.sh CHECKPOINT.pt [--output DIRECTORY]
set -euo pipefail
refactor_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export_python="${SIM2REAL_PYTHON:-python}"
export PYTHONPATH="${refactor_root}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec "$export_python" -B -m sim2real.cli.export --project-root "$refactor_root" "$@"
