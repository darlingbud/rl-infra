#!/usr/bin/env bash
# Usage: ./scripts/reward_visualize.sh [--port 8765] [--no-open] [Hydra overrides]
set -euo pipefail

refactor_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -n "${SIM2REAL_PYTHON:-}" ]]; then
    visualizer_python="$SIM2REAL_PYTHON"
elif python -c 'import omegaconf' >/dev/null 2>&1; then
    visualizer_python=python
elif [[ -x "${HOME}/miniconda3/envs/env_isaaclab/bin/python" ]]; then
    visualizer_python="${HOME}/miniconda3/envs/env_isaaclab/bin/python"
else
    echo "No Python with OmegaConf found; activate env_isaaclab or set SIM2REAL_PYTHON." >&2
    exit 2
fi
export PYTHONPATH="${refactor_root}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec "$visualizer_python" -B -m sim2real.cli.reward_visualize \
    --project-root "$refactor_root" "$@"
