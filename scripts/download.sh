#!/usr/bin/env bash
# Usage: ./scripts/download.sh <服务器> EXPERIMENT [RUN_NAME] [--checkpoint model_N.pt]
# 服务器取值来自 configs/infrastructure/servers.yaml（1|2|3，别名 server3 等亦可）。
set -euo pipefail
refactor_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# download.py 经 rl_infra.infrastructure.servers 读服务器清单，需要 PyYAML：
# 这里按 scripts/select_python.sh 的规则挑解释器，避免 PATH 上的 conda base 缺 yaml。
source "$(dirname -- "${BASH_SOURCE[0]}")/select_python.sh"
if [[ -z "$selected_python" ]]; then
    echo "download.sh: 找不到带 PyYAML 的解释器；用 SIM2REAL_SERVERS_PYTHON 指定一个" >&2
    exit 3
fi
export PYTHONPATH="${refactor_root}${PYTHONPATH:+:${PYTHONPATH}}"
exec "$selected_python" -B -m rl_infra.cli.download --project-root "$refactor_root" "$@"
