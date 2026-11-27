# 03: 接入 PPO + MuJoCo Warp

**What to build:** 更换后端即可执行共同任务的 PPO 真实训练。

**Blocked by:** 02：贯通参数化观测与策略导出

**Status:** completed

- [x] 更换后端即可执行共同任务的 PPO 真实训练。
- [x] 采样、更新、独立恢复与导出通过。
- [x] 验证坐标、关节顺序、动作、重置和随机化口径；后端不支持的能力启动前拒绝。

## Verification

- Registered `go2_shared + reference_tracking + mujoco_warp + mimic_ppo` at the public composition root. The adapter builds and steps a batched native Go2 MuJoCo Warp model, maps it into `RobotState`, and calls the existing `ReferenceTrackingTask`, observation assembler, reward kernels, and PPO `Learner`. It does not invoke the `tracking_shared` task or runner. Backend stepping/reset is separate from learner PPO updates; unsupported Warp SuperMimic, assistance, chained motion, and enabled domain randomization fail before model construction.
- Configuration: `experiment=ppo_go2_shared_warp`, `assets/motions/go2_stand_10s`, 2 environments × 2 control steps per iteration, small `[16,16]` actor/critic networks. Physics uses 2 ms × 10 substeps = 20 ms control. Source tree base revision: `96fe2740423b9d0924853b392c6ad0ded09f89b9` plus the uncommitted 03 work in this shared tree.
- Actual CUDA Warp PPO run `runs/ppo_go2_shared_warp/issue03-accepted-warp-base/`: 2 vector steps / 4 physical transitions, 20 actor and 20 critic updates, 64-wide configured Actor input, checkpoint and TorchScript export; reload parity error `0`.
- Parameterized history/future run `runs/ppo_go2_shared_warp/issue03-accepted-warp-history-future/`: 11 configured sparse history offsets, 10 future offsets, selected future fields and yaw/xy offsets; Actor width 618 / Critic width 803, 4 physical transitions, 20 actor/critic updates, export reload parity `0`.
- Independent CLI process resumed the first run’s `checkpoint_1.pt` into `runs/ppo_go2_shared_warp/issue03-accepted-warp-resume/`: cumulative progress advanced from iteration 1 / 2 vector steps to iteration 2 / 4 vector steps (4 → 8 physical transitions); actor/critic update counts advanced 20 → 40. All 6 actor network parameter tensors changed after restore (maximum absolute delta `0.0125444`). The export was reloaded and compared with the learner on identical inputs; maximum error `0`. Physics resumes as fresh episodes while learner, adaptive reset sampler, and RNG state are restored.
- `TRACKING_GPU_TESTS=1 python -m pytest -q tests/tracking/test_mujoco_warp_go2.py -k real_warp_composition`: 2 passed. Covers real Warp reset/step/PPO updates for both observation layouts; named joint order and reference-position/orientation/velocity coordinates; zeroed action history and reset target; functional predicted-state observation/history advancement without mutating physical history; and early randomization rejection. Backend-neutral same-named physical/predicted `RobotState` task results are compared in the CPU contract test.
- Targeted combined tests: `55 passed, 2 skipped` (the skips are the explicitly gated GPU cases, separately run and passed above). `git diff --check` passed. The full repository suite was not run.
- Runtime verification: `torch 2.7.0+cu128`, Isaac Lab `0.47.2`, Warp `1.16.0`, MuJoCo `3.11.0`, MuJoCo Warp `3.11.0`; the latter two were installed into `env_isaaclab` with `--no-deps`, leaving Torch and Isaac Lab unchanged. GPU: RTX 4060 Laptop, 8 GiB. No long or remote training was run.
