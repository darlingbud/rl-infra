# Ticket 05 partial validation — not accepted

Base: 163d9ef80183e2f431dbe0514791af78d66344cb. Integration tip merged (already up to date). No long training or robot deployment.

Reproduction: run `bash .scratch/learned-odometry/evidence/05/run.sh`, then `bash .scratch/learned-odometry/evidence/05/resume.sh` from this checkout. Python: /tmp/opencode/learned-odometry-validation-venv/bin/python. Durable complete run artifacts and logs: /home/donquiheto/work/rl-infra/runs/issue05/. Committed resolved off.yaml/on.yaml differ only in algorithm.odometry.policy_gradient.

Both arms: supported Go2 go2_shared/mujoco_warp backend, go2_stand_10s motion, seed 42, adaptive initialization, fresh random policy (no checkpoint), 4 environments, control dt 0.02s. Small smoke networks and history 8 / MLP 128x128 / Adam 0.001 / equal velocity and displacement supervision weights reuse ticket01 defaults for compatibility. Budget increased to 20x16 vector steps; warmup 8, truth 16, ramp 32 are deliberately compressed mechanism settings, not recommended convergence settings. Full resolved snapshots contain all initialization/noise/backend defaults.

Each arm completed 320 vector steps / 1280 real transitions and 313 actor, critic and world updates. Final schedule progress 311; target and actual predicted fractions 1.0. Results are final-transition training metrics, NOT independent full-motion evaluation. Earlier ticket03/04 evidence establishes isolated gradient routing and actual saved-weight changes; it does not establish accuracy here.

Existing trajectory metric: for each ended episode, sqrt(sum over time and XY of squared displacement errors / (2 * episode steps)); mean across episodes ending in that transition. p50/p95 are torch.quantile linear interpolation across that same ending subset. Endpoint uses Euclidean XY norm, with mean and quantiles over that subset. Velocity RMSE is coordinate-pooled over the current vector transition. They are not pooled whole-run statistics; zero on transitions with no endings is not an accuracy measurement. Integration is origin-aligned without intermediate truth correction.

Critical failure/unfinished acceptance: no independent frozen-policy 100%-predicted full-motion evaluation was implemented or executed. Public Go2 evaluator currently targets PhysX, and no Warp learned-odometry evaluation evidence is supplied. Actual episode lengths, early termination counts, full-episode sample scope, pooled trajectory quantiles and supervised loss time series remain unmeasured. Final sequence_length=1 in both arms is consistent with tiny terminated episodes; small final displacement metrics cannot establish accuracy. No superiority to rule odometry, convergence, or centimeter-level claim is made. Ticket remains claimed/unresolved pending this work. This is missing implementation/evidence, not a device/dependency outage.

Verification: 59 focused tests passed (test_go2_shared, test_predicted_input_schedule, test_supervised_odometry); durable tests.log. No evaluation code changes or new tests.

Independent CLI restores completed for both arms to iteration 21 / 336 vector steps, with continued training; see committed *-resume-result.json and durable checkpoints. Full restore starts fresh physical episodes while retaining global schedule, per ticket04 contract.
