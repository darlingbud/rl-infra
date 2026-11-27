# 06: 验证扩展注册与能力拒绝

**What to build:** 任务、学习路线、后端通过仓库内显式注册声明能力。

**Blocked by:** 03：接入 PPO + MuJoCo Warp、04：接入 SuperMimic + Isaac Lab

**Status:** completed

- [x] 任务、学习路线、后端通过仓库内显式注册声明能力。
- [x] 仅支持真实交互的测试任务能经公开入口用于 PPO，缺少预测能力时拒绝 SuperMimic。
- [x] 观测、随机化和未实现 AMP 选择提前明确拒绝，不静默降级。
- [x] AMP 风格奖励保留独立扩展位置，不实现判别器完整训练。

## Verification

- Replaced the hard-coded supported-combination set with a repository-local `CompositionRegistry`. Task capabilities, route task/backend requirements, backend capabilities and observation terms are registered separately; route requirements cannot be satisfied by the wrong component. Existing four Go2 combinations derive from the registered task, two routes and two backends.
- `compose_training` and the earlier `preflight_training` use the same plan. The CLI/config path resolves registrations and rejects missing task/backend capabilities, unsupported observations, randomization, AMP algorithms and unregistered AMP reward extensions before backend construction, model creation or simulator startup. No fallback is selected.
- `test_registered_offline_task_and_backend_extend_the_public_ppo_composition` registers a new real-only offline task and fake real-interaction backend, then composes them through the public entry with the actual PPO learner. The task has no predicted-state capability; the registered fake backend cannot supply it on the task's behalf.
- `test_composition_rejects_missing_prediction_before_backend_startup`, `test_unimplemented_capabilities_and_amp_fail_before_backend_startup`, `test_amp_style_reward_has_a_separate_unimplemented_registration_slot`, and config-preflight cases verify explicit rejection before backend startup. AMP remains a reward-extension registration slot; no discriminator or AMP training implementation was added.
- Verification: `tests/tracking/test_composable_entry.py`, `tests/tracking/test_go2_shared.py`, `tests/config`, and the NumPy/Torch observation parity tests: **134 passed**. `TRACKING_GPU_TESTS=1 ... pytest tests/tracking/test_mujoco_warp_go2.py`: **3 passed** in `env_isaaclab`, including real Warp composition coverage. `git diff --check` and `py_compile` passed. Full repository suite not run.
