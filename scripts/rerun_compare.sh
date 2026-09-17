#!/usr/bin/env bash
# One browser window, two independent live Rerun views. No training restart.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${SIM2REAL_PYTHON:-python3}" "$project_root/tools/diagnostics/rerun_compare.py" "$@"
