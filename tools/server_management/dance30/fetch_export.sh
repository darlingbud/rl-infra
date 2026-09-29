#!/usr/bin/env bash
# 把服务器上已跑完的 batch run 取回本地并导出（TorchScript + ONNX）。
# 每一步都已存在则跳过，因此可重复执行、可随时补跑新完成的 run。
#
# 用法: bash tools/server_management/dance30/fetch_export.sh <1|2> [--max N]
#
# 产物：
#   imports/server<N>/default/<run>/<ckpt>/          下载的检查点与配置
#   imports/.../<ckpt>/export_<ckpt>/                TorchScript 导出
#   imports/.../<ckpt>/export_<ckpt>_onnx/           ONNX 导出（SDK/实机链路的输入）
set -uo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$script_dir/../../.." && pwd)"
# 服务器来自 configs/infrastructure/servers.yaml：id 决定本地 imports/server<N>/ 与 ssh 目标。
if ! info="$(bash "$root/scripts/servers.sh" --shell "${1:?用法: fetch_export.sh <服务器> [--max N]}")"; then
    echo "可用服务器: $(bash "$root/scripts/servers.sh" --usage)" >&2
    exit 2
fi
eval "$info"
host="$server"   # ssh 别名（清单里的 ssh 字段）
server="$id"     # 本地 imports/server<N>/ 与 <编号>.list 用编号，别拿它当主机名
shift
max=0
if [[ "${1:-}" == "--max" ]]; then max="${2:?--max 需要数字}"; fi

list="$root/tools/server_management/dance30/server${server}.list"
py="${SIM2REAL_EXPORT_PYTHON:-$HOME/miniconda3/envs/env_isaaclab/bin/python}"
log_dir="$root/log_archive"
mkdir -p "$log_dir"
cd "$root"

echo "=== 取回并导出（$host，清单 $list）==="
# 一次 ssh 取回所有 run 的完成状态与最终检查点名
status_dump=$(ssh -o BatchMode=yes "$host" 'cd ~/work/rl-infra && for d in runs/default/*zest-dwell-wrench-env4096-3000/; do n=$(basename "$d"); printf "%s|%s\n" "$n" "$(cat "$d/training_result.json" 2>/dev/null | tr -d "\n")"; done' 2>/dev/null)

index=0; exported=0; skipped=0; pending=0
mapfile -t entries < <(grep -v '^[[:space:]]*#' "$list")
for entry in "${entries[@]}"; do
    # 先读进数组再循环：循环体内的 ssh/download.sh 会读取 stdin，直接 while read < 清单会被吃掉。
    IFS='|' read -r run bundle ep <<< "$entry"
    [[ -z "${run//[[:space:]]/}" ]] && continue
    index=$((index + 1))
    [[ "$max" -gt 0 && "$index" -gt "$max" ]] && break
    motion="$(basename -- "$bundle")"
    line=$(printf '%s\n' "$status_dump" | grep -F "$run|" | head -1)
    payload="${line#*|}"
    if [[ -z "$line" || "$payload" != *'"status"'* ]]; then
        echo "[$index] $motion → 未跑完，跳过"; pending=$((pending + 1)); continue
    fi
    ckpt=$(printf '%s' "$payload" | sed -n 's/.*"checkpoint"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p')
    state=$(printf '%s' "$payload" | sed -n 's/.*"status"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p')
    if [[ "$state" != "completed" || -z "$ckpt" ]]; then
        echo "[$index] $motion → 状态 $state，跳过"; pending=$((pending + 1)); continue
    fi
    stem="${ckpt%.pt}"
    run_dir="$root/imports/server${server}/default/${run}/${stem}"
    export_dir="$run_dir/export_${stem}"
    onnx_dir="${export_dir}_onnx"

    if [[ ! -f "$run_dir/$ckpt" ]]; then
        echo "[$index] $motion → 下载 $ckpt"
        # 下载失败时保留日志：以前把 stderr 丢进 /dev/null，失败原因完全看不见。
        if ! ./scripts/download.sh "$server" default "$run" --checkpoint "$ckpt" \
                > "$log_dir/fetch_${run}.log" 2>&1; then
            echo "    下载失败，见 $log_dir/fetch_${run}.log"
            pending=$((pending + 1)); continue
        fi
    else
        echo "[$index] $motion → 检查点已在本地"
    fi
    if [[ ! -f "$export_dir/export_manifest.json" ]]; then
        echo "    导出 TorchScript"
        SIM2REAL_PYTHON="$py" ./scripts/export.sh "$run_dir/$ckpt" >/dev/null 2>&1 \
            || { echo "    导出失败，跳过"; pending=$((pending + 1)); continue; }
    fi
    if [[ ! -f "$onnx_dir/policy.onnx" ]]; then
        echo "    导出 ONNX"
        PYTHONPATH="$root/src" "$py" -B -m sim2real.cli.export_onnx "$export_dir" --output "$onnx_dir" >/dev/null 2>&1 \
            || { echo "    ONNX 导出失败，跳过"; pending=$((pending + 1)); continue; }
    fi
    echo "    ✓ $onnx_dir"
    exported=$((exported + 1))
done

echo
echo "=== 完成：可检查 $exported 条 | 未跑完或失败 $pending 条 ==="
