#!/usr/bin/env bash
# Usage: ./scripts/latest_run.sh <服务器> [N]
# List recent training runs by resolved_config.yaml mtime (newest first).
# 服务器取值来自 configs/infrastructure/servers.yaml（1|2|3，别名亦可）。
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if ! info="$(bash "$script_dir/servers.sh" --shell "${1:-}")"; then
    echo "Usage: $0 $(bash "$script_dir/servers.sh" --usage) [N]" >&2
    exit 2
fi
eval "$info"
root="$runs_root"
count="${2:-10}"
case "$count" in ''|*[!0-9]*) echo 'N must be a positive integer' >&2; exit 2 ;; esac
if [ "$count" -lt 1 ]; then echo 'N must be a positive integer' >&2; exit 2; fi
# 自动识别实验档目录（runs/<实验档>/<run>；改名后不再是 runs/default）。
ssh -o ConnectTimeout=10 -o ConnectionAttempts=2 "$server" \
    "ls -1t ${root}/*/*/resolved_config.yaml ${root}/*/*/metrics.jsonl 2>/dev/null | head -${count} \
     | xargs -r -n1 dirname | awk '!seen[\$0]++'"
