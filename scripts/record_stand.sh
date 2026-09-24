#!/usr/bin/env bash
# Record several static standing holds and turn them into a joint-zero table.
#
# The recorder behind this script only subscribes to rt/lowstate and
# rt/sportmodestate: it never publishes LowCmd and never requests a sport action, so the
# operator keeps the robot standing with the remote/app while the segments are captured.
# Offline by default: without --execute nothing is recorded and the plan is printed.
#
# Usage: $0 --iface ROBOT_INTERFACE [--count 10] [--duration 6] [--pause 10]
#           [--output DIR] [--motion BUNDLE] [--holding-kp ...]
#           [--check] [--execute] [--yes]
#
#   --count N        number of standing holds (default 10)
#   --duration S     seconds captured per hold (default 6)
#   --pause S        seconds to wait after the prompt between holds (default 10)
#   --check          verify the telemetry streams once, then stop (no --execute needed)
#   --motion BUNDLE  training package whose stationary frames define the reference stance;
#                    when given, the zero table is identified right after the last hold
#   --holding-kp     Kp actually active during the holds (1 or 12 values); lets the tool
#                    subtract the PD droop from the offset, see tools/sim2real.cli.joint_zero
set -euo pipefail

refactor_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
iface="" count=10 duration=6 pause_s=10 output="" motion="" holding_kp="" check=0 execute=0 yes=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --iface) iface="${2:?--iface needs a value}"; shift 2 ;;
    --count) count="${2:?}"; shift 2 ;;
    --duration) duration="${2:?}"; shift 2 ;;
    --pause) pause_s="${2:?}"; shift 2 ;;
    --output) output="${2:?}"; shift 2 ;;
    --motion) motion="${2:?}"; shift 2 ;;
    --holding-kp) holding_kp="${2:?}"; shift 2 ;;
    --check) check=1; shift ;;
    --execute) execute=1; shift ;;
    --yes) yes=1; shift ;;
    -h|--help) sed -n '2,25p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown argument: $1 (see --help)" >&2; exit 2 ;;
  esac
done
if [[ -z "$iface" ]]; then
  echo "--iface is required (the host NIC wired to the robot, e.g. enp12s0)" >&2
  exit 2
fi
for value in "$count" "$duration" "$pause_s"; do
  case "$value" in ''|*[!0-9.]*) echo "count/duration/pause must be numbers" >&2; exit 2 ;; esac
done

stamp="$(date -u +%Y%m%dT%H%M%SZ)"
output="${output:-$refactor_root/outputs/calibration/stand_$stamp}"
if [[ -e "$output" ]]; then
  echo "output exists, refusing to overwrite: $output" >&2
  exit 2
fi

record() {   # OUTDIR [extra record_real flags]
  local outdir="$1"; shift
  echo "+ record_real.sh --iface $iface --action none --preroll 2 --duration $duration ${*:-} --output $outdir ${execute:+--execute}" >&2
  "$refactor_root/scripts/record_real.sh" \
    --iface "$iface" --action none --preroll 2 --duration "$duration" "$@" \
    --output "$outdir" ${execute:+--execute} ${yes:+--yes}
}

if [[ "$check" == 1 ]]; then
  echo "[check] verifying rt/lowstate and rt/sportmodestate on $iface (no recording, no commands)"
  record "$output/check" --check-only
  echo "[check] streams ok; re-run without --check and with --execute to record $count holds"
  exit 0
fi

width=$(( ${#count} > 1 ? ${#count} : 1 ))
echo "== 静站录制计划 =="
echo "  网卡 $iface | $count 段 | 每段 ${duration}s（前面还有 2s 等流）| 段间等待 ${pause_s}s"
echo "  输出 $output/stand_XX/（每段一个目录，含 joint_positions / joint_names / joint_torques）"
if [[ "$execute" != 1 ]]; then
  echo "  当前是离线模式：加上 --execute 才会真的录制（录制过程不下发任何指令）"
  echo "  例: $0 --iface $iface --count $count --duration $duration --motion assets/motions/cexiang_shentui_keyframe --execute"
  exit 0
fi
if [[ ! -t 0 ]]; then
  echo "录制需要交互终端（每段之间要按回车）；请在终端里直接运行本脚本。" >&2
  exit 2
fi

mkdir -p "$output"
segments=()
for ((index = 0; index < count; index++)); do
  name="$(printf 'stand_%0*d' "$width" "$index")"
  printf '\n[%*d/%d] 把机器人站好、保持不动（用遥控器/App 控制），按回车开始录制 %ss ... ' \
    "$width" "$((index + 1))" "$count" "$duration"
  read -r _
  record "$output/$name"
  segments+=("$output/$name")
  if ((index + 1 < count)); then
    printf '[%*d/%d] 让机器人轻微改变姿势或重新站定，' "$width" "$((index + 1))" "$count"
    printf '再保持 %ss 后按回车继续（段间姿势差异是区分零位与装配间隙的关键）... ' "$pause_s"
    read -r _
  fi
done

echo
echo "== 录制完成: ${#segments[@]} 段 -> $output =="
ls -1d "$output"/stand_* 2>/dev/null | sed 's/^/  /'

if [[ -n "$motion" ]]; then
  echo
  echo "== 识别零位（reference stance 取 $motion 的静止帧） =="
  # shellcheck disable=SC2086
  PYTHONPATH="$refactor_root/src${PYTHONPATH:+:$PYTHONPATH}" \
    "${SIM2REAL_PYTHON:-$HOME/miniconda3/envs/env_isaaclab/bin/python}" -B -m sim2real.cli.joint_zero \
    "$output"/stand_*/recording.npz \
    --motion "$motion" --output "$output/report" \
    ${holding_kp:+--holding-kp $holding_kp}
else
  echo
  echo "识别命令（--motion 指向该动作的训练包）:"
  echo "  PYTHONPATH=src \$SIM2REAL_PYTHON -B -m sim2real.cli.joint_zero \\"
  echo "    $output/stand_*/recording.npz --motion assets/motions/<bundle> --output $output/report"
fi
