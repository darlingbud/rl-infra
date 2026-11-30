# 03: 共同回合与 RSI 全流程

**What to build:** 四组合共同决定初始化、终止、RSI 评分和重置顺序，并能恢复采样状态。

**Blocked by:** 01: 共同奖励输入契约贯通四组合

**Status:** ready-for-agent

- [ ] 捕获终态后评分记录，再生成重置方案、后端施加和新观测；保留 Isaac 自动重置执行机制。
- [ ] 使用现有可用时域评分，提前失败剩余时域计零；短动作、末帧、周期/非周期、多动作和初始错峰结果一致。
- [ ] 联合帧空间按轨迹边界分桶，重复桶先平均再 EMA；动作历史、参考时钟、观测历史与任务上下文按共同规则清理。
- [ ] 真实入口覆盖完整正常回合和提前失败；独立进程恢复验证 sampler 与进度，明确恢复从新回合开始。

实施授权：用户已调用 implement-spec 并指定 OpenCode 子智能体；按依赖图实施。真实训练仅限验收所需的独立 bounded 运行，不重启既有训练。

## Comments

- 已在共同初始化模块集中可用时域评分及分轨迹末帧时域计算；Isaac 与 Warp 适配器均通过 `AdaptiveFrameSampler.record_episode` 评分并更新 RSI。Warp 不再固定除以配置最大回合长度。
- 已集中清理动作历史与观测历史的 episode reset 入口；后端仍自行施加物理重置，Isaac 保留 DirectRLEnv 自动重置。Warp 仍先生成终态 `next_critic` 和 RSI 记录，再重置并生成新观测。
- 检查点中的 sampler 状态恢复已有生命周期实现；新增 sampler 状态/概率往返测试。独立进程完整恢复及四组合完整正常/提前失败真实验收仍未验证。
- 证据：
  - `PYTHONPATH=. conda run -n env_isaaclab pytest -q tests/tracking/test_public_episode_semantics.py` — 5 passed（可用时域、末帧周期轨迹、预算上限、重复桶 EMA、sampler 恢复、选择性历史清理）。
  - `TRACKING_GPU_TESTS=1 PYTHONPATH=. conda run -n env_isaaclab pytest -q tests/tracking/test_mujoco_warp_go2.py -k real_warp_composition` — 2 passed，2 deselected；独立短 Warp 组合运行覆盖 adaptive RSI 更新、终态 clock 捕获、显式物理重置及 action history 清理。
  - `PYTHONPATH=. conda run -n env_isaaclab pytest -q tests/tracking` — 268 passed, 11 skipped。
  - `PYTHONPATH=. conda run -n env_isaaclab python -m py_compile rl_infra/learning/initialization/sampling.py rl_infra/learning/observation/assembler.py rl_infra/backends/isaaclab/joint_env.py rl_infra/backends/mujoco_warp/go2.py` — passed。
- 未运行既有训练，未进行独立进程训练恢复；Isaac 真实后端、全回合正常与提前失败、四组合端到端 sampler/checkpoint 验收仍标记未验证。
- 集成记录（2026-11-30）：干净的 `integration/training-semantics` 从 `4740129e8c689ee560d7d5e8f5f99c6312f39b93` 对 `1d7d85745a4adfb40f3089a563c62beb294a769e` 执行 fast-forward；检查了七个变更文件，无冲突或丢弃编辑，`git diff --check` 通过。`PYTHONPATH=. conda run -n env_isaaclab pytest -q tests/tracking/test_public_episode_semantics.py tests/tracking/test_public_sampling.py tests/tracking/test_composable_entry.py tests/tracking/test_go2_shared.py tests/backends/test_cpu_public_tracking.py tests/tracking/test_mujoco_warp_go2.py` — 70 passed, 3 skipped；三个跳过项是显式 CUDA/MuJoCo Warp 验收。未在本次集成中验证 Isaac 真实后端、四组合完整正常/提前失败入口或独立进程恢复；以上验收仍保持未完成，本记录不改变状态。
