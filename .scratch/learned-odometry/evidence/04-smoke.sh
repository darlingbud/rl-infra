set -e
cd /home/donquiheto/.t3/worktrees/rl-infra/t3-fe5abce0-da099ef106b65f6e
for arm in off on; do
switch=false
if [ "$arm" = on ]; then switch=true; fi
PYTHONPATH=. /tmp/opencode/learned-odometry-validation-venv/bin/python -m rl_infra.cli.train --project-root . --run-name issue04-$arm experiment=supermimic_go2_warp54_mimic_odometry_smoke train.iterations=2 train.steps_per_env=3 algorithm.model.warmup_steps=1 algorithm.model.world_window=1 algorithm.odometry.truth_steps=0 algorithm.odometry.ramp_steps=0 algorithm.odometry.policy_gradient=$switch algorithm.odometry.sequence_length=2 > /tmp/issue04-$arm.log 2>&1
PYTHONPATH=. /tmp/opencode/learned-odometry-validation-venv/bin/python -m rl_infra.cli.train --project-root . --run-name issue04-$arm-resume experiment=supermimic_go2_warp54_mimic_odometry_smoke train.iterations=3 train.steps_per_env=3 algorithm.model.warmup_steps=1 algorithm.model.world_window=1 algorithm.odometry.truth_steps=0 algorithm.odometry.ramp_steps=0 algorithm.odometry.policy_gradient=$switch algorithm.odometry.sequence_length=2 train.resume_mode=full train.checkpoint=runs/supermimic_go2_warp54_mimic_odometry_smoke/issue04-$arm/checkpoint_2.pt > /tmp/issue04-$arm-resume.log 2>&1
done
