#!/usr/bin/env bash
# One browser window, two independent live Rerun views. No training restart.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# 该工具要读 sim2real.infra.servers（需要 PyYAML）：显式带上 src 并挑一个装过 yaml 的解释器。
source "$(dirname -- "${BASH_SOURCE[0]}")/select_python.sh"
if [[ -z "$selected_python" ]]; then
    echo "rerun_compare.sh: 找不到带 PyYAML 的解释器；用 SIM2REAL_SERVERS_PYTHON 指定一个" >&2
    exit 3
fi
export PYTHONPATH="$project_root/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$selected_python" "$project_root/tools/diagnostics/rerun_compare.py" "$@"
