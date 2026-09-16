#!/usr/bin/env bash
set -euo pipefail
refactor_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
layout="${1:-$refactor_root/outputs/plotjuggler/isaac_sdk_real_7100_01/isaac_sdk_real.xml}"
if [[ ! -f "$layout" ]]; then
  echo "Layout not found: $layout; run tools/plotjuggler/prepare_plotjuggler.py first." >&2
  exit 1
fi
exec plotjuggler --nosplash --layout "$layout"
