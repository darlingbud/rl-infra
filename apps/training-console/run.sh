#!/usr/bin/env bash
# Run the isolated local prototype without installing it into a training environment.
set -euo pipefail
console_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$console_root/server/src${PYTHONPATH:+:$PYTHONPATH}"
exec "${TRAINING_CONSOLE_PYTHON:-python3}" -m training_console serve "$@"
