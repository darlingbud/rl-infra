#!/usr/bin/env bash
# Play the latest locally exported checkpoint of a named validation task.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
case "${1:-}" in
  yuandi_diandi_chazhen) run="server9/default/yuandi-diandi-contactzero-std0015-pd50-2-jvel-env4096-7000-20260917" ;;
  kaihetiao_wbto) run="server1/default/kaihetiao-wbto-contactzero-std0015-pd50-2-jvel-env4096-7000-20260917" ;;
  bst_cross_leg_wbto) run="server9/default/bst-cross-leg-wbto-std0015-pd50-2-jvel-env4096-10000-20260917" ;;
  zuoyou_kuabu_16_11) run="server2/default/zuoyou-kuabu-16-11-pd50-2-jvel-env4096-10000-20260917" ;;
  kaihe0915) run="server1/default/kaihe0915-std0015-pd50-2-jvel-env4096-10000-20260917" ;;
  *) echo "Usage: $0 {yuandi_diandi_chazhen|kaihetiao_wbto|bst_cross_leg_wbto|zuoyou_kuabu_16_11|kaihe0915} [--backend isaaclab|sdk|real] [backend options]" >&2; exit 2 ;;
esac
shift
backend=isaaclab
if [[ "${1:-}" == "--backend" ]]; then
  backend="${2:-}"
  [[ $# -ge 2 ]] || { echo 'Missing --backend value' >&2; exit 2; }
  shift 2
fi
case "$backend" in
  isaaclab|sdk|real) ;;
  *) echo "Unknown backend: $backend" >&2; exit 2 ;;
esac
latest=-1
export_dir=""
for manifest in "$root/imports/$run"/model_*/export/export_manifest.json; do
  [[ -f "$manifest" ]] || continue
  candidate="${manifest%/export_manifest.json}"
  checkpoint="${candidate%/export}"
  number="${checkpoint##*/model_}"
  [[ "$number" =~ ^[0-9]+$ ]] || continue
  if (( 10#$number > latest )); then
    latest=$((10#$number))
    export_dir="$candidate"
  fi
done
[[ -n "$export_dir" ]] || { echo "No exported checkpoint found: $root/imports/$run" >&2; exit 1; }
echo "Playing: $export_dir"
if [[ "${1:-}" == "--print-path" ]]; then exit 0; fi
case "$backend" in
  isaaclab)
    export SIM2REAL_PYTHON="${SIM2REAL_PYTHON:-/home/donquiheto/miniconda3/envs/env_isaaclab/bin/python}"
    exec "$root/scripts/play.sh" "$export_dir" "$@" ;;
  sdk)
    exec "$root/scripts/onnxplay.sh" "$export_dir" "$@" ;;
  real)
    [[ -n "${1:-}" && "$1" != -* ]] || {
      echo 'Real backend requires ROBOT_INTERFACE, e.g. enp12s0 --execute --duration 50' >&2
      exit 2
    }
    # Never add --execute or bypass the underlying MOVE confirmation.
    exec "$root/scripts/onnxreal.sh" "$export_dir" "$@" ;;
esac
