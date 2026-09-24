#!/usr/bin/env bash
# ONNX policy -> Unitree SDK -> local Unitree MuJoCo (not physical hardware).
set -euo pipefail
refactor_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -eq 0 || "$1" == --help || "$1" == -h ]]; then
  echo "Usage: bash $0 EXPORT_DIRECTORY [--loop-mode manifest|none|repeat] [--loop-stationary-s SECONDS]"
  echo "                                      [--show-reference] [--dry-run] [--duration 60] [--stand-time 8] [--stand-kp 60] [--stand-kd 5]"
  echo "Starts local Unitree MuJoCo on lo/domain 77; never targets a real robot."
  echo "--loop-mode/--loop-stationary-s only change the replayed reference for viewing;"
  echo "they are recorded in runtime.json as viewing_override and never edit the export."
  echo "--show-reference opens a second window that mirrors the policy robot from DDS and draws the"
  echo "  reference as a non-colliding ghost at the same control step (needs the display)."
  exit 0
fi
model_dir="$(cd -- "$1" && pwd)"
shift
# Loop choice belongs to the prepare step (it builds the runtime reference); everything
# else is forwarded to the run step unchanged. --show-reference only drives this wrapper.
prepare_args=()
forward=()
show_reference=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --loop-mode|--loop-stationary-s)
      [[ $# -ge 2 ]] || { echo "$1 needs a value" >&2; exit 2; }
      prepare_args+=("$1" "$2"); shift 2;;
    --show-reference) show_reference=1; shift;;
    *) forward+=("$1"); shift;;
  esac
done
conda_root="${SIM2REAL_CONDA_ROOT:-$HOME/miniconda3}"
export_python="${SIM2REAL_EXPORT_PYTHON:-$conda_root/envs/env_isaaclab/bin/python}"
prepare_python="${SIM2REAL_MUJOCO_PYTHON:-$conda_root/envs/m2kdr/bin/python}"
sdk_python="${SIM2REAL_SDK_PYTHON:-$conda_root/envs/deploy/bin/python}"
simulator="${SIM2REAL_UNITREE_MUJOCO:-$HOME/work/unitree_mujoco/simulate/build/unitree_mujoco}"
export PYTHONPATH="${refactor_root}/src${PYTHONPATH:+:${PYTHONPATH}}"
if [[ ! -f "$model_dir/policy.onnx" ]]; then
  "$export_python" -B -m sim2real.cli.export_onnx "$model_dir" --output "${model_dir}_onnx"
  model_dir="${model_dir}_onnx"
fi
mkdir -p "$refactor_root/outputs/sdk"
run_dir="$(mktemp -d "$refactor_root/outputs/sdk/onnxplay_XXXXXXXX")"
"$prepare_python" -B -m sim2real.cli.sdk_validate prepare "$model_dir" \
  --project-root "$refactor_root" --output "$run_dir/runtime.json" "${prepare_args[@]+"${prepare_args[@]}"}"
echo "SDK record directory: $run_dir"
run_args=("$run_dir/runtime.json" --simulator "$simulator")
shadow_pid=""
cleanup() {
  if [[ -n "$shadow_pid" ]]; then
    kill "$shadow_pid" 2>/dev/null || true
    wait "$shadow_pid" 2>/dev/null || true
  fi
}
if [[ $show_reference -eq 1 ]]; then
  if [[ " ${forward[*]-} " == *" --dry-run "* ]]; then
    echo "[shadow] --dry-run 不驱动仿真，跳过影子窗口" >&2
  else
    run_args+=(--shadow-state)
    # 影子只读运行记录：状态流停止（RL 结束）后它会自己退出，所以给一个够长的上限即可。
    # 输出留档，便于事后确认窗口是否真的起来过。
    "$prepare_python" -B -m sim2real.cli.shadow_view "$run_dir" \
      --project-root "$refactor_root" --duration 3600 \
      >"$run_dir/shadow_view.log" 2>&1 &
    shadow_pid=$!
    trap cleanup EXIT INT TERM
    echo "[shadow] 影子窗口已启动（策略镜像 + 参考幽灵），RL 阶段开始后显示；日志：$run_dir/shadow_view.log"
  fi
fi
"$sdk_python" -B -m sim2real.cli.sdk_validate run "${run_args[@]}" \
  "${forward[@]+"${forward[@]}"}"
status=$?
cleanup
exit $status
