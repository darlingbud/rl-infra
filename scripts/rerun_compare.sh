#!/usr/bin/env bash
# One browser window, two independent live Rerun views. No training restart.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# 该工具要读 sim2real.infra.servers，显式带上 src，避免依赖某个环境里恰好装过本包。
export PYTHONPATH="$project_root/src${PYTHONPATH:+:$PYTHONPATH}"
exec "${SIM2REAL_PYTHON:-python3}" "$project_root/tools/diagnostics/rerun_compare.py" "$@"
