# 04: 联合训练保存与恢复

**What to build:** 通过现有保存恢复入口保存联合训练状态，在独立进程恢复后继续监督与策略更新，保持输入切换进度和实验配置一致。

**Blocked by:** 03：端到端策略梯度开关。

**Status:** claimed

- [ ] 检查点包含估计器参数、优化状态、调度进度、梯度开关及必要配置，并与现有策略和世界模型状态一致保存。
- [ ] 明确恢复时环境、历史、积分和回合分支状态的处理：继续回合必须一致恢复；若现有契约重置环境，则同步重置对应动作状态但不重启全局调度。
- [ ] 独立进程恢复后输入调度不重新预热，估计器和策略可继续参数更新。
- [ ] 缺失估计器状态或配置不兼容的检查点明确拒绝恢复或通过显式支持路径处理，不静默创建随机估计器继续训练。
- [ ] 在现有检查点契约和恢复测试边界验证两种梯度配置，覆盖全真值、增长阶段或全预测阶段的代表性恢复行为。

## Partial implementation evidence

- Claimed on branch t3/fe5abce0 at required base bddc70eb558528a0ee66ecc824ff512c6478759b. Integration tip merged (already up to date).
- TDD: public Learner.training_state/restore test first demonstrated changed policy_gradient was silently accepted. Added explicit serialized odometry configuration and pre-mutation rejection of missing/incompatible configuration or missing estimator/optimizer/schedule.
- Both gradient switches covered at truth/ramp/predicted global steps (1/4/6); schedule progress survives restore.
- Command: `PYTHONPATH=. /tmp/opencode/learned-odometry-validation-venv/bin/python -m pytest -q tests/tracking/test_go2_shared.py tests/tracking/test_resume.py` — 46 passed in 14.23s; log /tmp/issue04-tests.log. `git diff --check` passed.
- Not resolved: independent-process public Warp save/resume update smoke and explicit reused-learner physical/history/integral/branch reset verification remain outstanding. Existing lifecycle resets physical episodes; learner transient-state handling needs further audit. No accuracy or full acceptance claim.
