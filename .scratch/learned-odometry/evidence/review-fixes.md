# Integration review fixes

Base: 05622db4bd7a3d08cca1ca66e093848b16f4ba78. Latest local integration branch merged before completion (already up to date).

Mixed imagined batches now use the current imagined physical XY for truth rows; predicted rows retain private integrated estimates. The real learner imagination boundary regression includes mixed replay rows, an explicit moving world transition, horizons one/two and both gradient switches. With the production fix temporarily removed, all four mixed cases failed with a 1 m truth-position discrepancy. With the fix applied, all 12 imagination cases pass, including estimator parameter updates only for the enabled predicted route and unchanged real history/integration.

Design changes: a typed detached OdometryContext owns history/origin/displacement snapshots and replay serialization; SupervisedOdometry owns simulator-local reset on restore. Shared estimator defaults and validation serve both configuration routes, while Go2 schedule/gradient options remain local. Shared differentiable heading_to_world rotates online integration, supervised sequence predictions and imagination identically. Existing public restore tests cover state clearing and schedule preservation.

Validation uses /tmp/opencode/learned-odometry-validation-venv/bin/python throughout. Focused learner/odometry suite: 55 passed; configuration suite: 83 passed; strengthened imagination cases: 12 passed. Final combined rerun recorded in /tmp/learned-odometry-review-tests.log. git diff --check passed.

Public GPU smoke command (two arms, names review-fixes-smoke and review-fixes-joint-on):

```sh
python -m rl_infra.cli.train --project-root "$PWD" --run-name NAME experiment=supermimic_go2_warp54_mimic_odometry_smoke train.iterations=2 train.steps_per_env=4 algorithm.model.warmup_steps=1 algorithm.model.world_window=1 algorithm.odometry.truth_steps=0 algorithm.odometry.ramp_steps=2
```

Second arm additionally sets algorithm.model.world_only_updates=0 algorithm.odometry.policy_gradient=true. NVIDIA GeForce RTX 4060 Laptop GPU. Both completed 8 real vector steps / 32 transitions, 8 world, actor and critic updates, saved checkpoints and exported actor. Durable independent artifact directories and logs: /home/donquiheto/work/rl-infra/runs/learned-odometry-review-fixes/. Existing main experimental runs were untouched.

Ticket05 remains claimed. No full-motion acceptance, convergence or odometry precision claim follows from these short mechanism checks. No PR created.
