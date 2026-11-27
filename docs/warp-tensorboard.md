# Warp native training logs

Future `supermimic_go2_ballet_odometry` runs enable TensorBoard by default.
Events live at `<machine.runs_dir>/supermimic_go2_ballet_odometry/<run-name>/tensorboard`.

```bash
tensorboard --logdir <machine.runs_dir>/supermimic_go2_ballet_odometry --port 6006
```

The native transition logger shares RunLogger filtering, JSONL, and console output.
It records `Reward/mean`, `Episode/completed_count`, `Episode/length_mean`,
`Episode/return_mean`, `Perf/transitions_per_s`, and `Perf/iteration_s`.
Episode averages appear only when episodes end; lengths count control steps.
Resumed runs start fresh episode accumulators, matching their fresh physics episodes.
Throughput measures collection and learner updates, excluding checkpoint/export time.
Learner diagnostics retain their names, including `Loss/actor`, `Loss/value`,
`WorldModel/loss`, `Odometry/velocity_loss`, `Odometry/displacement_loss`,
`Odometry/velocity_rmse`, `Odometry/displacement_rmse`, and
`Odometry/schedule_target_predicted_fraction`, `Odometry/branch_predicted_fraction`,
`Odometry/branch_truth_fraction`, `Odometry/schedule_progress_steps`.
Losses appear only when corresponding updates occur. No Isaac parity metrics are fabricated.
Each iteration flushes events; completion and interruption close the writer in `finally`.
An interrupted partial iteration has no iteration aggregate. Historical runs are not reconstructed.

Bounded real CUDA verification:

```bash
TRACKING_GPU_TESTS=1 /tmp/opencode/learned-odometry-validation-venv/bin/python -m pytest tests/tracking/test_warp_logging.py
```
