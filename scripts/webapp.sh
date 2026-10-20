#!/usr/bin/env bash
# 网页工作台：一个页面看多个功能（训练看板、轨迹浏览器…），以后继续加模块。
#
#   ./scripts/webapp.sh serve                 # http://127.0.0.1:8360/
#   ./scripts/webapp.sh serve --page motions  # 直接打开轨迹页
#   ./scripts/webapp.sh serve --port 8321     # 换端口（原轨迹浏览器端口）
#   ./scripts/webapp.sh pages                 # 有哪些模块、哪些放行
#
# 模块开关与顺序在 configs/infrastructure/webapp.yaml；训练看哪些机器在
# configs/infrastructure/dashboard.yaml；服务器清单在 configs/infrastructure/servers.yaml。
# 只依赖 PyYAML；页面纯标准库，不需要端口转发，也不在服务器上装东西。
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$(dirname -- "${BASH_SOURCE[0]}")/select_python.sh"
if [[ -z "${selected_python:-}" ]]; then
    echo "webapp.sh: 找不到带 PyYAML 的解释器；用 SIM2REAL_SERVERS_PYTHON 指定一个" >&2
    exit 3
fi

export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
exec "$selected_python" -B -m rl_infra.cli.webapp "$@"
