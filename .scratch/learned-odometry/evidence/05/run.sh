#!/usr/bin/env bash
set -euo pipefail
root=$(pwd)
artifacts=/home/donquiheto/work/rl-infra/runs/issue05
mkdir -p "$artifacts"
for arm in off on; do
 switch=false
 if [ "$arm" = on ]; then switch=true; fi
 args=(experiment=supermimic_go2_warp54_mimic_odometry_smoke train.iterations=20 train.steps_per_env=16 algorithm.model.warmup_steps=8 algorithm.model.world_window=2 algorithm.odometry.truth_steps=16 algorithm.odometry.ramp_steps=32 algorithm.odometry.policy_gradient="$switch")
 printf '%s\n' "${args[@]}" > "$artifacts/$arm-overrides.txt"
 PYTHONPATH=. /tmp/opencode/learned-odometry-validation-venv/bin/python -m rl_infra.cli.train --project-root "$root" --run-name issue05-$arm "${args[@]}" > "$artifacts/$arm.log" 2>&1
 cp -a runs/supermimic_go2_warp54_mimic_odometry_smoke/issue05-$arm "$artifacts/"
done
