# 02: 预测状态独立计算与共同软生存权重

**What to build:** SuperMimic 在两后端依据预测状态计算任务行为，并使用同一现有软生存权重。

**Blocked by:** 01: 共同奖励输入契约贯通四组合

**Status:** ready-for-agent

- [x] 预测运动学、奖励、硬终止和观测仅依赖传入状态与上下文，改变真实仿真缓存不改变预测计算。
- [ ] 改变预测关节状态能够正确改变足端位置与相关任务结果；同输入跨后端结果在有依据的容差内一致。
- [x] 复用 Isaac 现有各终止协议的软权重公式、任务阈值及显式 temperature，移入共同学习模块；不新增最危险条件公式。
- [ ] 真实回合保持硬终止；真实入口完成两后端 SuperMimic 想象更新，验证梯度及参数更新，不只预热。

实施授权：用户已调用 implement-spec 并指定 OpenCode 子智能体；按依赖图实施。真实训练仅限验收所需的独立 bounded 运行，不重启既有训练。

## Comments

- 2026-11-30 implementation evidence: moved the existing Isaac soft-survival equations without changing either protocol into `rl_infra/learning/algorithm/supermimic/survival.py`; Isaac Lab and MuJoCo Warp task adapters both delegate to it. Explicit threshold/temperature formula checks passed for `height_tilt_v1` and `backend_native` in `tests/tracking/test_public_task_semantics.py::test_shared_supermimic_survival_preserves_each_failure_protocol`. The bounded MuJoCo Warp SuperMimic update also exercised this shared survival path.
- Bounded evidence: after merging integration tip `9173a9c`, `PYTHONPATH=. conda run -n env_isaaclab pytest -q tests/tracking/test_public_task_semantics.py tests/tracking/test_go2_shared.py tests/tracking/test_composable_entry.py tests/tracking/test_public_episode_semantics.py tests/tracking/test_public_sampling.py tests/backends/test_cpu_public_tracking.py tests/tracking/test_mujoco_warp_go2.py` → 79 passed, 4 skipped. `tests/tracking/test_mujoco_warp_go2.py::test_warp_keybody_kinematics_uses_the_supplied_predicted_state` compares Warp/Isaac FK positions, orientations and velocities at `atol=1e-6`, and confirms joint changes affect FK. `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TRACKING_GPU_TESTS=1 PYTHONPATH=. conda run -n env_isaaclab pytest -q tests/tracking/test_mujoco_warp_go2.py::test_real_warp_supermimic_imagined_update_uses_predicted_state` → 1 passed (real Warp; changing supplied state changes FK velocity, reward, hard termination and critic observations; changing supplied context changes critic observations; world/actor/critic updates have nonzero gradients and changed parameters). `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TRACKING_GPU_TESTS=1 PYTHONPATH=. conda run -n env_isaaclab pytest -q 'tests/tracking/test_mujoco_warp_go2.py::test_real_warp_composition_uses_shared_ppo_and_reset_contract[False]'` → 1 passed.
- Still pending: full cross-backend task-result parity and a real Isaac Lab SuperMimic imagined update. The real Isaac Lab rollout was not run; CPU adapter tests are not backend acceptance. These criteria remain unchecked.
- 2026-11-30 merger verification: clean `integration/training-semantics` fast-forwarded from `9173a9c` to `af552bfbc9e3be48e11dac729b64c0c2d1bb52e3`; episode/RSI integration remains in ancestry. Focused prediction/survival/reward/episode suite in `env_isaaclab` (the seven test files listed above) → 79 passed, 4 skipped; `git diff --check HEAD^ HEAD` clean. The four skipped cases are explicitly GPU-gated and were not run in this merger check. No acceptance criteria were promoted: real Isaac Lab imagined-update acceptance and full cross-backend task-result parity remain pending and unchecked.
