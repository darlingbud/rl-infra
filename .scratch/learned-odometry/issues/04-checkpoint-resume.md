# 04: 联合训练保存与恢复

**What to build:** 通过现有保存恢复入口保存联合训练状态，在独立进程恢复后继续监督与策略更新，保持输入切换进度和实验配置一致。

**Blocked by:** 03：端到端策略梯度开关。

**Status:** resolved

- [x] 检查点包含估计器参数、优化状态、调度进度、梯度开关及必要配置，并与现有策略和世界模型状态一致保存。
- [x] 明确恢复时环境、历史、积分和回合分支状态的处理：继续回合必须一致恢复；若现有契约重置环境，则同步重置对应动作状态但不重启全局调度。
- [x] 独立进程恢复后输入调度不重新预热，估计器和策略可继续参数更新。
- [x] 缺失估计器状态或配置不兼容的检查点明确拒绝恢复或通过显式支持路径处理，不静默创建随机估计器继续训练。
- [x] 在现有检查点契约和恢复测试边界验证两种梯度配置，覆盖全真值、增长阶段或全预测阶段的代表性恢复行为。

## Partial implementation evidence

- Claimed on branch t3/fe5abce0 at required base bddc70eb558528a0ee66ecc824ff512c6478759b. Integration tip merged (already up to date).
- TDD: public Learner.training_state/restore test first demonstrated changed policy_gradient was silently accepted. Added explicit serialized odometry configuration and pre-mutation rejection of missing/incompatible configuration or missing estimator/optimizer/schedule.
- Both gradient switches covered at truth/ramp/predicted global steps (1/4/6); schedule progress survives restore.
- Command: `PYTHONPATH=. /tmp/opencode/learned-odometry-validation-venv/bin/python -m pytest -q tests/tracking/test_go2_shared.py tests/tracking/test_resume.py` — 46 passed in 14.23s; log /tmp/issue04-tests.log. `git diff --check` passed.
- Not resolved: independent-process public Warp save/resume update smoke and explicit reused-learner physical/history/integral/branch reset verification remain outstanding. Existing lifecycle resets physical episodes; learner transient-state handling needs further audit. No accuracy or full acceptance claim.

## Completed verification

- Fixed reused-Learner restore leaking old history, integration origin/displacement, supervision sequences, trajectory metrics and pending policy context. Six public restore cases failed before the fix; all pass after it. Physical simulator resets on full resume (`run_lifecycle`); transient episode state now clears with it. The first fresh observation initializes history/origin and draws a new episode branch at the preserved global schedule progress. Saved branch decisions are discarded; saved schedule RNG is retained. Replay remains checkpointed training data, not live episode state.
- Both gradient switches at truth/ramp/predicted phases covered through public training_state/restore. Focused checkpoint, schedule, supervision and learner suites: 66 passed in 18.84s (`/tmp/issue04-final-tests.log`); `git diff --check` passed.
- Independent public CLI processes for both switches saved at iteration 2 and resumed to iteration 3. Actor, world, critic and real-vector counters continued 6 → 9; estimator and actor weights changed in both arms. Predicted fraction remained 1 and schedule progress reached 7 rather than restarting warmup. Exact deltas and artifact pointers: `../evidence/04-resume.json`; executable command record: `../evidence/04-smoke.sh`.
- Durable ignored runs and logs: `/home/donquiheto/work/rl-infra/runs/supermimic_go2_warp54_mimic_odometry_smoke/issue04-{off,on}{,-resume}/` and `issue04-evidence/`. Each contains resolved configuration, checkpoints and result JSON. Short mechanism verification only; no convergence or odometry accuracy claim.
- Integration tip bddc70e was already an ancestor; `git merge feat/learned-odometry-integration` reported already up to date. Integration branch itself was not changed.
