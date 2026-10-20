#!/usr/bin/env bash
# 选一个能 import yaml 的解释器供其它脚本使用（source 之后可用 $selected_python）。
#
# 需要它的原因：rl_infra.infrastructure.servers 要读 configs/infrastructure/servers.yaml，
# 而 PATH 上的 python3 常常是没装 PyYAML 的 conda base。顺序：
#   SIM2REAL_SERVERS_PYTHON -> SIM2REAL_PYTHON -> /usr/bin/python3 -> python3
#
# 用法：
#   source "$(dirname "$0")/select_python.sh"
#   [[ -n "$selected_python" ]] || { echo "找不到带 PyYAML 的解释器" >&2; exit 3; }
selected_python=""
for candidate in "${SIM2REAL_SERVERS_PYTHON:-}" "${SIM2REAL_PYTHON:-}" /usr/bin/python3 python3; do
    [[ -n "$candidate" ]] || continue
    if "$candidate" -c 'import yaml' >/dev/null 2>&1; then selected_python="$candidate"; break; fi
done
