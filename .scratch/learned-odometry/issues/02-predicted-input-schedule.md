# 02: 按回合逐步接入预测输入

**What to build:** 世界模型预热后，通过回合级随机分支调度，把策略使用的位置跟踪误差从全真值逐步切换为全预测值，并能在全预测输入下闭环运行。

**Blocked by:** 01：真实仿真中的监督里程计。

**Status:** resolved

- [x] 世界模型预热期间监督训练估计器，但策略不使用预测误差；输入调度从世界模型预热完成后开始计数。
- [x] 支持可配置的固定全真值阶段和线性增长阶段，预测占比由 0 增至 1 后保持全预测。
- [x] 每个环境仅在新回合开始时按当前占比随机选择分支，回合内保持；不是数值混合或逐控制步切换。
- [x] 真值和预测分支均持续运行估计器、积分并接受真实仿真监督，分支选择不校正累计位置。
- [x] 预测位移沿用已有参考起点位置和航向对齐，误差方向为实际减参考，输出在当前参考水平朝向系；共同任务观测契约不被算法隐式替换。
- [x] 记录调度进度、目标占比与实际分支使用情况；可复现测试覆盖预热边界、0/1 占比、回合保持和异步重置。
- [x] 通过现有训练入口完成全预测分支短闭环采样；本票暂阻断策略损失至估计器的梯度，监督更新正常。

## Comments

- Focused tests: `PYTHONPATH=. /tmp/opencode/learned-odometry-validation-venv/bin/python -m pytest -q tests/tracking/test_predicted_input_schedule.py tests/tracking/test_supervised_odometry.py tests/tracking/test_composable_entry.py tests/tracking/test_checkpoint_contract.py tests/tracking/test_go2_shared.py` — 62 passed.
- Full available suite: `PYTHONPATH=. /tmp/opencode/learned-odometry-validation-venv/bin/python -m pytest -q --ignore=tests/deployment_export/test_package.py` — 456 passed, 10 skipped, 11 subtests passed. The unignored full suite has two unrelated deployment-package failures because the sibling `lowlevel-runtime/contracts/action-package/v1/contract.json` is absent in this worktree.
- Real Go2 Warp public-entry smoke: run `issue02-predicted-input-smoke-20261127` using the exact requested validation venv, with 6 vector steps, a 1-step world-model warmup and a short 3-step episode. It completed 24 real transitions through `go2_shared` / `mujoco_warp`; final metrics recorded schedule progress 4, target predicted fraction 1.0, actual predicted branch fraction 1.0, truth branch fraction 0.0, and 3 completed episodes. Artifact: `runs/supermimic_go2_warp54_mimic_odometry_smoke/issue02-predicted-input-smoke-20261127/training_result.json`. These are mechanism-check metrics, not a convergence or precision claim.
- Policy optimization through model imagination was not exercised by this short smoke (`world_only_updates=1000`); the schedule changes real closed-loop policy observations, while imagined task observations still use the shared task's state-derived tracking offset. No long training or accuracy comparison was run.
