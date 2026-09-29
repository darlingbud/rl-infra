#!/usr/bin/env bash
# 对已导出的 batch 包依次跑 SDK 链路仿真检查（本地 unitree_mujoco + DDS lo/domain 77），
# 记录 joint_rms_rad（= sqrt(mean((measured_q - ref_q)^2))，与训练侧 Tracking/joint_position_rms_rad 同定义）。
#
# 用法: bash tools/server_management/dance30/sdk_check.sh <服务器> [选项]
#
#   --duration N  RL 阶段秒数（默认 8；每条相同，保证可比）
#   --repeat N    每条重复 N 次（默认 1）。**单次测量不可信**：实测同一模型同设置会给出
#                 0.019 与 0.499 两种结果（策略在 SDK 链路的稳定边缘跳变）。所以判据是
#                 "N 次里最好的一次"+"是否稳定"，两者都写进 CSV，别只看一个数。
#   --only P...   只跑名字含这些子串的 run（可给多个），用于定向重测
#   --max N       只处理清单前 N 条
#   --force       已有记录也重跑
#
# 结果写回 outputs/batch/sdk_checks.csv：同一 run 的旧行会被**替换**（不是堆积），
# 因此表格读数始终是该 run 最近一次测量的结论。
# 列：run_name,motion,onnx_dir,sdk_dir,frames,mean_joint_rms_rad,median_joint_rms_rad,duration_s,
#     repeat,all_means,worst_mean,stable
set -uo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$script_dir/../../.." && pwd)"
# 服务器来自 configs/infrastructure/servers.yaml：id 决定用哪个 .list 与本地 imports/ 路径。
if ! info="$(bash "$root/scripts/servers.sh" --shell "${1:?用法: sdk_check.sh <服务器> [--duration 8] [--repeat N] [--only 轨迹名...] [--max N] [--force]}")"; then
    echo "可用服务器: $(bash "$root/scripts/servers.sh" --usage)" >&2
    exit 2
fi
eval "$info"
server="$id"
shift
duration=8; max=0; force=0; repeat=1
only=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --duration) duration="${2:?}"; shift ;;
        --repeat) repeat="${2:?}"; shift ;;
        --max) max="${2:?}"; shift ;;
        --only) shift; while [[ $# -gt 0 && "$1" != --* ]]; do only+=("$1"); shift; done; continue ;;
        --force) force=1 ;;
        *) echo "未知参数: $1" >&2; exit 2 ;;
    esac
    shift
done
if ! [[ "$repeat" =~ ^[0-9]+$ ]] || [[ "$repeat" -lt 1 ]]; then
    echo "--repeat 需要正整数" >&2; exit 2
fi

list="$root/tools/server_management/dance30/server${server}.list"
csv="$root/outputs/batch/sdk_checks.csv"
mkdir -p "$(dirname -- "$csv")"
if [[ ! -f "$csv" ]]; then
    echo "run_name,motion,onnx_dir,sdk_dir,frames,mean_joint_rms_rad,median_joint_rms_rad,duration_s,repeat,all_means,worst_mean,stable" > "$csv"
fi
cd "$root"

echo "=== SDK 链路检查（server$server，RL 阶段 ${duration}s，每条 ${repeat} 次抽样）==="
index=0; checked=0; missing=0
mapfile -t entries < <(grep -v '^[[:space:]]*#' "$list")
for entry in "${entries[@]}"; do
    # 先读进数组再循环：循环体内的 onnxplay.sh（内含 ssh/DDS）会读取 stdin。
    IFS='|' read -r run bundle ep <<< "$entry"
    [[ -z "${run//[[:space:]]/}" ]] && continue
    if [[ ${#only[@]} -gt 0 ]]; then
        keep=0
        for pattern in "${only[@]}"; do [[ "$run" == *"$pattern"* ]] && keep=1; done
        [[ "$keep" -eq 1 ]] || continue
    fi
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
    echo "[$index] $motion → 跑 SDK 检查 ${repeat} 次（$(basename -- "$onnx_dir")）"
    sdk_dirs=()
    for attempt in $(seq 1 "$repeat"); do
        log=$(mktemp)
        timeout $((duration + 240)) ./scripts/onnxplay.sh "$onnx_dir" --duration "$duration" >"$log" 2>&1
        rc=$?
        sdk_dir=$(sed -n 's/^SDK record directory: //p' "$log" | tail -1)
        if [[ -z "$sdk_dir" || ! -f "$sdk_dir/sdk_metrics.csv" ]]; then
            # 被中断（例如后台任务随终端回收）不是模型结论，保留现场便于区分。
            echo "    ✗ 第 $attempt 次未产生记录（rc=$rc）；日志尾部:"
            tail -3 "$log" | sed 's/^/      /'
        else
            sdk_dirs+=("$sdk_dir")
        fi
        rm -f "$log"
    done
    if [[ ${#sdk_dirs[@]} -eq 0 ]]; then
        echo "    ✗ 全部尝试都没记录，跳过"; missing=$((missing + 1)); continue
    fi
    python3 - "$run" "$motion" "$onnx_dir" "$duration" "$csv" "${sdk_dirs[@]}" <<'PY'
import csv, os, statistics, sys

run, motion, onnx_dir, duration, csv_path = sys.argv[1:6]
sdk_dirs = sys.argv[6:]
runs = []
for d in sdk_dirs:
    vals = [float(r['joint_rms_rad']) for r in csv.DictReader(open(os.path.join(d, 'sdk_metrics.csv')))]
    if vals:
        runs.append((statistics.mean(vals), statistics.median(vals), len(vals), d))
if not runs:
    raise SystemExit('    ✗ 没有可用帧')
means = [r[0] for r in runs]
best = min(runs, key=lambda r: r[0])          # 判据一：N 次里最好的一次（策略能不能做到）
# 判据二：是否稳定。单次抽样没有可比对象，写 '-' 而不是 'yes'，否则一行侥幸值会被读成稳定水平。
stable = '-' if len(means) < 2 else ('yes' if (max(means) - min(means)) <= 0.25 * best[0] else 'no')
header = ['run_name', 'motion', 'onnx_dir', 'sdk_dir', 'frames', 'mean_joint_rms_rad',
          'median_joint_rms_rad', 'duration_s', 'repeat', 'all_means', 'worst_mean', 'stable']
line = dict(zip(header, [run, motion, onnx_dir, best[3], best[2], f'{best[0]:.6f}',
                         f'{best[1]:.6f}', duration, len(runs),
                         ';'.join(f'{m:.6f}' for m in means), f'{max(means):.6f}', stable]))
# 替换旧行：同一 run 只保留最近一次结论，避免表里出现互相矛盾的重复行。
try:
    old = list(csv.DictReader(open(csv_path, newline='')))
except FileNotFoundError:
    old = []
with open(csv_path, 'w', newline='') as fh:
    writer = csv.DictWriter(fh, fieldnames=header)
    writer.writeheader()
    for row in old:
        if row.get('run_name') != run:
            writer.writerow({k: row.get(k, '') for k in header})
    writer.writerow(line)
flag = '' if stable == 'yes' else ('  ← 单次抽样，无法判定稳定性' if stable == '-' else '  ← 不稳定，别看单次数值')
print(f"    ✓ {len(runs)}/{len(sdk_dirs)} 次有效 | 最好 均值 {best[0]:.4f} 中位 {best[1]:.4f}"
      f" | 最差 {max(means):.4f} | 稳定 {stable}{flag}")
PY
    checked=$((checked + 1))
done

echo
echo "=== 本次完成 $checked 条 | 跳过或失败 $missing 条 | 汇总 $csv ==="
