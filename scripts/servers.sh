#!/usr/bin/env bash
# 读取服务器清单 configs/infrastructure/servers.yaml 的 shell 入口。
#
# 与 Python 侧 (rl_infra.infrastructure.servers) 共用同一个解析器，别名规则只有一套。
# 用法：
#   ./scripts/servers.sh --ids                    全部 id
#   ./scripts/servers.sh --usage                  用法串 1|2|3
#   ./scripts/servers.sh --get 3 ssh             取字段
#   ./scripts/servers.sh --resolve server3       别名 -> id
#   eval "$(./scripts/servers.sh --shell 3)"     导出 server/local_port/logdir/remote_python
#
# 解释器选择见 scripts/select_python.sh（只依赖 PyYAML，不依赖训练环境）。
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source "$(dirname -- "${BASH_SOURCE[0]}")/select_python.sh"
if [[ -z "$selected_python" ]]; then
    echo "servers.sh: 找不到带 PyYAML 的解释器；用 SIM2REAL_SERVERS_PYTHON 指定一个" >&2
    exit 3
fi

export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
exec "$selected_python" -B -m rl_infra.infrastructure.servers --root "$root" "$@"
