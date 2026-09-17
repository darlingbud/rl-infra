#!/usr/bin/env bash
# Native multi-server viewer; mesh/material data stays local.
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "${SIM2REAL_PYTHON:-/home/donquiheto/miniconda3/envs/env_isaaclab/bin/python}" \
  "$project_root/tools/diagnostics/rerun_live.py" "$@"
