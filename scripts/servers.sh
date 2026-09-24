#!/usr/bin/env bash
# 读取服务器清单 configs/infrastructure/servers.yaml 的 shell 入口。
#
# 与 Python 侧 (sim2real.infra.servers) 共用同一个解析器，别名规则只有一套。
# 用法：
#   ./scripts/servers.sh --ids                    全部 id
#   ./scripts/servers.sh --usage                  用法串 1|2|3
#   ./scripts/servers.sh --get 3 ssh             取字段
#   ./scripts/servers.sh --resolve server3       别名 -> id
#   eval "$(./scripts/servers.sh --shell 3)"     导出 server/local_port/logdir/remote_python
#
# 解释器：依次尝试 SIM2REAL_SERVERS_PYTHON、SIM2REAL_PYTHON、/usr/bin/python3、python3，
# 取第一个能 import yaml 的（只要 PyYAML，不依赖训练环境，PATH 上的 conda python 常常没有）。
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"

py=""
for candidate in "${SIM2REAL_SERVERS_PYTHON:-}" "${SIM2REAL_PYTHON:-}" /usr/bin/python3 python3; do
    [[ -n "$candidate" ]] || continue
    if "$candidate" -c 'import yaml' >/dev/null 2>&1; then py="$candidate"; break; fi
done
if [[ -z "$py" ]]; then
    echo "servers.sh: 找不到带 PyYAML 的解释器；用 SIM2REAL_SERVERS_PYTHON 指定一个" >&2
    exit 3
fi

export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
exec "$py" -B -m sim2real.infra.servers --root "$root" "$@"
