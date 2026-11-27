# 03: 端到端策略梯度开关

**What to build:** 提供策略损失是否反向更新学习式里程计的显式开关，使真实与想象轨迹的策略优化都遵守同一梯度路由，并保留独立真值监督。

**Blocked by:** 02：按回合逐步接入预测输入。

**Status:** resolved

- [x] 关闭时仅策略损失不能更新估计器，但策略自身仍正常更新；开启时有效预测分支允许策略梯度经过预测位置与参考误差进入估计器。
- [x] 两种设置下真实仿真监督均更新估计器，速度与位移监督权重不因开关变化。
- [x] 真实与世界模型想象轨迹中的策略更新均遵守开关；想象状态不作为估计器监督真值。
- [x] 明确想象轨迹的本体历史和积分初始状态来源，使其与轨迹起点一致；想象分支状态不污染真实环境状态。
- [x] 有限序列反传在边界截断梯度但保留积分数值，不通过片段边界真值重置隐藏漂移。
- [x] 隔离监督和策略损失，通过实际参数更新验证开关效果，避免只断言配置字段或梯度存在。
- [x] 开关两种配置均能完成短采样与联合参数更新，不发生重复反传或计算图无限增长。

## Answer

The supported `go2_shared` SuperMimic route routes policy gradients at the real replay start and subsequent imagined steps through the same switch. Horizon-one parameter-update tests isolate the real replay start; horizon-two tests also exercise imagined estimates. No separate model-free real policy objective is introduced. Real supervision remains independent; imagined estimates never enter supervision. Replay snapshots retain start history, origin and displacement; imagined integration is private and bounded by the imagination horizon. Real supervision truncates graphs while preserving integrated values.

## Validation (Codex takeover)

- Preserved the existing nine-file implementation and independently reran focused tests: `PYTHONPATH=. /tmp/opencode/learned-odometry-validation-venv/bin/python -m pytest -q tests/tracking/test_go2_shared.py tests/tracking/test_predicted_input_schedule.py tests/tracking/test_supervised_odometry.py` — 53 passed.
- Integration base `f4f4cb6` is already HEAD's ancestor (`git merge-base --is-ancestor feat/learned-odometry-integration HEAD` succeeded); no merge commit needed.
- Public smoke command, executed for SWITCH=false/true with NAME=issue03-off/issue03-on: `PYTHONPATH=. /tmp/opencode/learned-odometry-validation-venv/bin/python -m rl_infra.cli.train --project-root . --run-name NAME experiment=supermimic_go2_warp54_mimic_odometry_smoke train.steps_per_env=6 algorithm.model.warmup_steps=1 algorithm.model.world_window=1 algorithm.odometry.truth_steps=0 algorithm.odometry.ramp_steps=0 algorithm.odometry.policy_gradient=SWITCH algorithm.odometry.sequence_length=2`. Both completed, with 24 real transitions and six actor/world/value updates. Logs `/tmp/issue03-off.log`, `/tmp/issue03-on.log`; result and checkpoint artifacts under `runs/supermimic_go2_warp54_mimic_odometry_smoke/issue03-{off,on}/`.
- Saved-weight verification repeated the command with `train.iterations=2 train.steps_per_env=3` and NAME=issue03-off-weights/issue03-on-weights. Compared checkpoint_1.pt to checkpoint_2.pt, actor weight/bias tensors and odometry estimator tensors. Both changed under both settings. Exact maximum changes and counters: `.scratch/learned-odometry/evidence/03-weight-updates.json`. Artifacts under matching run directories; logs `/tmp/issue03-{off,on}-weights.log`.
- Initial smoke attempt with warmup_steps=1 and default world_window=2 was correctly rejected by configuration validation; successful commands explicitly set world_window=1.
- These are short mechanism checks, not convergence, accuracy or long-training claims. Deployment package tests require the absent sibling lowlevel-runtime contract and are excluded from the available-suite run.
- Available full suite: `PYTHONPATH=. /tmp/opencode/learned-odometry-validation-venv/bin/python -m pytest -q --ignore=tests/deployment_export/test_package.py` — 466 passed, 10 skipped, 11 subtests passed in 77.84s. Log `/tmp/issue03-tests.log`. `git diff --check` passed.

## Integration verification

- Fast-forward merged `67b0dda4a5ac07666ec76eab5b6aba1fda6b389a` into `feat/learned-odometry-integration`; focused tests rerun: 53 passed in 15.35s.
- Preserved all four smoke run directories (including checkpoints) at `/home/donquiheto/work/rl-infra/runs/supermimic_go2_warp54_mimic_odometry_smoke/issue03-{off,on}{,-weights}/`; copied logs to its `issue03-evidence/` directory. These ignored artifacts survive source worktree cleanup and are not committed.
- Independently loaded preserved checkpoint_1/checkpoint_2 and confirmed actor weight/bias and estimator changes for both switch settings exactly match `03-weight-updates.json`.
