#!/usr/bin/env bash
set -euo pipefail
refactor_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# == 0 || "$1" == --help || "$1" == -h ]]; then
  echo "Usage: bash $0 MODEL --output NEW_DIRECTORY [--duration 60] [--headless]"
  exit 0
fi
collection_model="$1"
shift
collection_output=""
collection_args=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --output) collection_output="$2"; shift 2 ;;
    *) collection_args+=("$1"); shift ;;
  esac
done
if [[ -z "$collection_output" ]]; then
  collection_output="$refactor_root/outputs/collection/isaaclab_$(date +%Y%m%dT%H%M%S)_$$"
fi
export PYTHONPATH="$refactor_root/src${PYTHONPATH:+:$PYTHONPATH}"
conda_root="${SIM2REAL_CONDA_ROOT:-$HOME/miniconda3}"
exec "${SIM2REAL_ISAACLAB_PYTHON:-$conda_root/envs/env_isaaclab/bin/python}" \
  -m sim2real.cli.play "$collection_model" --record-csv "$collection_output" "${collection_args[@]}"
