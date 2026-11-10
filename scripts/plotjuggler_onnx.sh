#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -lt 1 || "$1" == -h || "$1" == --help ]]; then
  echo "Usage: $0 REAL_METRICS.csv [SDK_METRICS.csv [OUTPUT_DIR]]"
  exit 0
fi
inputs=("$1")
default_output="$root/outputs/plotjuggler/onnx_real"
if [[ $# -ge 2 ]]; then
  inputs+=("$2")
  default_output="${default_output}_sdk"
fi
output_dir="${3:-$default_output}"
if [[ -e "$output_dir" ]]; then
  output_dir="${output_dir}_$(date +%Y%m%dT%H%M%S)"
fi
layout="$(PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}" \
  /home/donquiheto/miniconda3/envs/deploy/bin/python "$root/tools/plotjuggler/plotjuggler_onnx.py" \
  "${inputs[@]}" --output "$output_dir")"
exec plotjuggler --nosplash --layout "$layout"
