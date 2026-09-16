#!/usr/bin/env bash
# Fixed model_7100, Kp=40, Kd=0.5, Actor dq EMA=0.5; default RL duration=5s.
# Default is offline; physical execution still requires --execute --iface and MOVE.
set -euo pipefail
refactor_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
conda_root="${SIM2REAL_CONDA_ROOT:-$HOME/miniconda3}"
collection_model="$refactor_root/imports/server15/kaihetiao_wbto_dr_grouped/kaihetiao-wbto-dr-grouped20-perframe-from4900-env10240-10000/model_7100/export_model_7100_onnx"
collection_output="$refactor_root/outputs/collection/real_dqfilter_$(date +%Y%m%dT%H%M%S)_$$"
collection_duration=5
collection_args=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --duration)
      if [[ $# -lt 2 ]]; then
        echo "--duration requires seconds" >&2
        exit 2
      fi
      collection_duration="$2"; shift 2 ;;
    --duration=*) collection_duration="${1#*=}"; shift ;;
    *) collection_args+=("$1"); shift ;;
  esac
done
export PYTHONPATH="$refactor_root/src${PYTHONPATH:+:$PYTHONPATH}"
"$conda_root/envs/m2kdr/bin/python" -m sim2real.cli.collect_sdk prepare \
  "$collection_model" --project-root "$refactor_root" --output "$collection_output" \
  --duration "$collection_duration" --backend real
echo "[TEMP experiment] RL duration=${collection_duration}s"
exec "$conda_root/envs/deploy/bin/python" "$refactor_root/tools/diagnostics/temporary_real_dq_filter.py" \
  "$collection_output/runtime.json" "${collection_args[@]}" --duration "$collection_duration" --rl-kd 0.5 --lowcmd-rate 500
