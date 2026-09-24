#!/usr/bin/env bash
# 对已导出的 batch 包依次跑 SDK 链路仿真检查（本地 unitree_mujoco + DDS lo/domain 77），
# 记录 joint_rms_rad（= sqrt(mean((measured_q - ref_q)^2))，与训练侧 Tracking/joint_position_rms_rad 同定义）。
#
# 用法: bash tools/server_management/dance30/sdk_check.sh <1|2> [--duration 8] [--max N] [--force]
#
#   --duration   RL 阶段秒数（默认 8；每条相同，保证可比）
#   --force      已有记录也重跑
#
# 结果追加到 outputs/batch/sdk_checks.csv，并打印每条一行。
set -uo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$script_dir/../../.." && pwd)"
# 服务器来自 configs/infrastructure/servers.yaml：id 决定用哪个 .list 与本地 imports/ 路径。
if ! info="$(bash "$root/scripts/servers.sh" --shell "${1:?用法: sdk_check.sh <服务器> [--duration 8] [--max N] [--force]}")"; then
    echo "可用服务器: $(bash "$root/scripts/servers.sh" --usage)" >&2
    exit 2
fi
eval "$info"
server="$id"
shift
duration=8; max=0; force=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --duration) duration="${2:?}"; shift ;;
        --max) max="${2:?}"; shift ;;
        --force) force=1 ;;
        *) echo "未知参数: $1" >&2; exit 2 ;;
    esac
    shift
done

list="$root/tools/server_management/dance30/server${server}.list"
csv="$root/outputs/batch/sdk_checks.csv"
mkdir -p "$(dirname -- "$csv")"
[[ -f "$csv" ]] || echo "run_name,motion,onnx_dir,sdk_dir,frames,mean_joint_rms_rad,median_joint_rms_rad,duration_s" > "$csv"
cd "$root"

echo "=== SDK 链路检查（server$server，RL 阶段 ${duration}s，每条相同窗口）==="
index=0; checked=0; missing=0
mapfile -t entries < <(grep -v '^[[:space:]]*#' "$list")
for entry in "${entries[@]}"; do
    # 先读进数组再循环：循环体内的 onnxplay.sh（内含 ssh/DDS）会读取 stdin。
    IFS='|' read -r run bundle ep <<< "$entry"
    [[ -z "${run//[[:space:]]/}" ]] && continue
    index=$((index + 1))
    [[ "$max" -gt 0 && "$index" -gt "$max" ]] && break
    motion="$(basename -- "$bundle")"
    onnx_dir=$(ls -d "$root"/imports/server${server}/default/${run}/model_*/export_model_*_onnx 2>/dev/null | head -1)
    if [[ -z "$onnx_dir" || ! -f "$onnx_dir/policy.onnx" ]]; then
        echo "[$index] $motion → 尚未导出，跳过"; missing=$((missing + 1)); continue
    fi
    if [[ "$force" -eq 0 ]] && grep -qF ",$onnx_dir," "$csv" 2>/dev/null; then
        echo "[$index] $motion → 已有记录，跳过（--force 可重跑）"; continue
    fi
    echo "[$index] $motion → 跑 SDK 检查（$(basename -- "$onnx_dir")）"
    log=$(mktemp)
    timeout $((duration + 240)) ./scripts/onnxplay.sh "$onnx_dir" --duration "$duration" >"$log" 2>&1
    rc=$?
    sdk_dir=$(sed -n 's/^SDK record directory: //p' "$log" | tail -1)
    if [[ -z "$sdk_dir" || ! -f "$sdk_dir/sdk_metrics.csv" ]]; then
        echo "    ✗ 未产生记录（rc=$rc）；日志尾部："; tail -3 "$log" | sed 's/^/      /'
        rm -f "$log"; missing=$((missing + 1)); continue
    fi
    python3 - "$run" "$motion" "$onnx_dir" "$sdk_dir" "$duration" "$csv" <<'PY'
import csv, statistics, sys
run, motion, onnx_dir, sdk_dir, duration, csv_path = sys.argv[1:7]
rows = list(csv.DictReader(open(sdk_dir + '/sdk_metrics.csv')))
vals = [float(r['joint_rms_rad']) for r in rows]
line = [run, motion, onnx_dir, sdk_dir, len(vals), f'{statistics.mean(vals):.6f}',
        f'{statistics.median(vals):.6f}', duration]
with open(csv_path, 'a', newline='') as fh:
    csv.writer(fh).writerow(line)
print(f"    ✓ 帧数 {len(vals)} | 均值 {line[5]} rad | 中位 {line[6]} rad")
PY
    rm -f "$log"; checked=$((checked + 1))
done

echo
echo "=== 本次完成 $checked 条 | 跳过或失败 $missing 条 | 汇总 $csv ==="
