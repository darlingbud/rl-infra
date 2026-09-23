#!/usr/bin/env bash
# 服务器端串行训练队列：按清单逐条训练，跑完一条自动起下一条。
#
# 用法（在服务器上执行，由 launch.sh 远程拉起）：
#   bash tools/server_management/dance30/run_queue.sh <LIST_FILE> [--dry-run] [--wait-idle] [--max-runs N]
#
# 清单格式（每行一条，'#' 开头为注释）：
#   RUN_NAME|MOTION_BUNDLE|EPISODE_LENGTH_S
#
# 固定配方（30 条一致，保证横向可比）：
#   motion.loop_mode=manifest motion.loop_stationary_s=0.2
#   task.terminate_at_motion_end=true assistive_wrench.enabled=true
#   train.num_envs=4096 train.iterations=3000
#
# 行为：
#   1) 每条先跑 --preflight（不启仿真），失败记 preflight_failed 并跳过；
#   2) runs/default/<RUN_NAME>/training_result.json 已存在 → done 跳过；目录存在但无结果 → incomplete 跳过（不删不覆盖），支持断点续跑；
#   3) 串行训练，单条日志 log_archive/train_<RUN_NAME>.log，超时（RUN_TIMEOUT）中断后继续下一条；
#   4) 状态追加到 outputs/batch/<清单名>_status.csv。
#
# 环境变量：
#   SIM2REAL_TRAIN_PYTHON  训练解释器（默认 $HOME/miniconda3/envs/env_isaaclab/bin/python）
#   RUN_TIMEOUT            单条超时秒数（默认 14400）
#   IDLE_POLL_S            等待其它训练结束的轮询间隔秒（默认 60）
set -uo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$script_dir/../../.." && pwd)"

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
    sed -n '2,26p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
    exit 2
fi
list="$1"; shift
dry_run=0; wait_idle=0; max_runs=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) dry_run=1 ;;
        --wait-idle) wait_idle=1 ;;
        --max-runs) max_runs="${2:?--max-runs 需要数字}"; shift ;;
        *) echo "未知参数: $1" >&2; exit 2 ;;
    esac
    shift
done

[[ -f "$list" ]] || { echo "清单不存在: $list" >&2; exit 2; }
list="$(cd -- "$(dirname -- "$list")" && pwd)/$(basename -- "$list")"   # 转绝对路径，脚本内部会 cd 到仓库根
train_python="${SIM2REAL_TRAIN_PYTHON:-$HOME/miniconda3/envs/env_isaaclab/bin/python}"
run_timeout="${RUN_TIMEOUT:-14400}"
idle_poll="${IDLE_POLL_S:-60}"
runs_dir="$root/runs/default"
log_dir="$root/log_archive"
status_csv="$root/outputs/batch/$(basename "${list%.list}")_status.csv"
mkdir -p "$log_dir" "$(dirname -- "$status_csv")"
[[ -f "$status_csv" ]] || echo "utc_time,run_name,episode_length_s,status,seconds,last_checkpoint" > "$status_csv"

cd "$root"
export PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}"
read -r -a common <<< "motion.loop_mode=manifest motion.loop_stationary_s=0.2 task.terminate_at_motion_end=true assistive_wrench.enabled=true train.num_envs=4096 train.iterations=3000"

echo "=== 串行训练队列 ==="
echo "仓库       : $root"
echo "清单       : $list"
echo "解释器     : $train_python"
echo "固定覆盖   : ${common[*]}"
echo "单条超时   : ${run_timeout}s | 等待空闲: $wait_idle | dry-run: $dry_run"
echo "状态文件   : $status_csv"
echo "启动时间   : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo

record() { printf '%s,%s,%s,%s,%s,%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$1" "$2" "$3" "$4" "$5" >> "$status_csv"; }
last_checkpoint() {
    ls "$runs_dir/$1" 2>/dev/null | grep -E '^model_[0-9]+\.pt$' | sed 's/model_//;s/\.pt//' | sort -n | tail -1
}
wait_for_idle() {
    # 按 GPU 上的计算进程判断，而不是按进程名：外层 `bash -c "...sim2real.cli.train..."`
    # 的启动壳会长期存活，用 pgrep 匹配 cmdline 会永远以为"仍在训练"。
    local n
    while :; do
        n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c '[0-9]')
        [[ "$n" -eq 0 ]] && return 0
        echo "[$(date -u +%H:%M:%SZ)] GPU 上仍有 $n 个计算进程，${idle_poll}s 后重试"
        sleep "$idle_poll"
    done
}

total=0; done_n=0; skipped=0; failed=0; index=0
while IFS= read -r line || [[ -n "$line" ]]; do
    line="${line%$'\r'}"
    [[ -z "${line//[[:space:]]/}" || "${line:0:1}" == '#' ]] && continue
    IFS='|' read -r run bundle ep <<< "$line"
    if [[ -z "${run:-}" || -z "${bundle:-}" || -z "${ep:-}" ]]; then
        echo "跳过格式错误的行: $line" >&2; continue
    fi
    index=$((index + 1))
    [[ "$max_runs" -gt 0 && "$index" -gt "$max_runs" ]] && { echo "达到 --max-runs $max_runs，停止"; break; }
    total=$((total + 1))
    echo "--- [$index] $run (bundle=$bundle, episode=${ep}s) ---"

    if [[ -f "$runs_dir/$run/training_result.json" ]]; then
        echo "    已存在 training_result.json → done，跳过"
        record "$run" "$ep" done 0 "$(last_checkpoint "$run")"; skipped=$((skipped + 1)); continue
    fi
    if [[ -d "$runs_dir/$run" ]]; then
        echo "    运行目录已存在但无 training_result.json → incomplete，跳过（不覆盖）"
        record "$run" "$ep" incomplete 0 "$(last_checkpoint "$run")"; skipped=$((skipped + 1)); continue
    fi

    preflight=("$train_python" -B -m sim2real.cli.train --preflight "motion.bundle=$bundle" "task.episode_length_s=$ep" "${common[@]}")
    train=("$train_python" -u -B -m sim2real.cli.train --run-name "$run" "motion.bundle=$bundle" "task.episode_length_s=$ep" "${common[@]}")
    if [[ "$dry_run" -eq 1 ]]; then
        echo "    + ${preflight[*]}"
        echo "    + timeout $run_timeout ${train[*]} > $log_dir/train_$run.log 2>&1"
        continue
    fi

    if ! timeout 1800 "${preflight[@]}" > "$log_dir/preflight_$run.log" 2>&1; then
        echo "    预检失败（见 $log_dir/preflight_$run.log）→ preflight_failed"
        record "$run" "$ep" preflight_failed 0 -
        failed=$((failed + 1)); continue
    fi
    echo "    预检通过"

    [[ "$wait_idle" -eq 1 ]] && wait_for_idle
    start=$(date +%s)
    timeout "$run_timeout" "${train[@]}" > "$log_dir/train_$run.log" 2>&1
    rc=$?
    seconds=$(( $(date +%s) - start ))
    checkpoint=$(last_checkpoint "$run")
    case "$rc" in
        0) status=done; done_n=$((done_n + 1)) ;;
        124) status=timeout; failed=$((failed + 1)) ;;
        *) status="failed_rc$rc"; failed=$((failed + 1)) ;;
    esac
    echo "    → $status | 耗时 $((seconds / 60)) 分 $((seconds % 60)) 秒 | 最后检查点 model_${checkpoint:--}"
    record "$run" "$ep" "$status" "$seconds" "${checkpoint:--}"
done < "$list"

echo
echo "=== 汇总（本清单 $total 条）：成功 $done_n | 跳过 $skipped | 失败 $failed | 结束 $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
echo "状态明细: $status_csv"
tail -n +1 "$status_csv"
