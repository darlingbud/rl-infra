# 05: 接入 SuperMimic + MuJoCo Warp

**What to build:** 直接组合已有后端 adapter 与学习 module，不建立专属运行路线。

**Blocked by:** 03：接入 PPO + MuJoCo Warp、04：接入 SuperMimic + Isaac Lab

**Status:** completed

- [x] 直接组合已有后端 adapter 与学习 module，不建立专属运行路线。
- [x] 实际完成采样、世界模型及策略更新、独立恢复、导出。
- [x] 相同任务计算与观测配置跨算法后端保持定义一致。

## Verification

- Registered `go2_shared + reference_tracking + mujoco_warp + supermimic` in the shared composition root. It combines the existing `MujocoWarpGo2Adapter`, `ReferenceTrackingTask`, and `go2_shared.Learner`; it does not use `tracking_shared` or a SuperMimic-specific simulator runner. Capability checks now permit both shared PPO and SuperMimic on Warp while still rejecting unsupported adapter capabilities before model construction.
- Extracted `go2/lifecycle.py` for the shared iteration/update, full checkpoint restore/save, RNG and adaptive-sampler state, and actor export/reload path. Both the Isaac Lab runner and Warp runner use it; the learner owns its algorithm-specific update boundary, so backend and algorithm routing are not cross-wired in the lifecycle.
- RTX 4060 Laptop / CUDA short run, MuJoCo 3.11.0, MuJoCo Warp 3.11.0, Warp 1.16.0, Torch 2.7.0+cu128:
  - Ordinary layout: `runs/supermimic_go2_warp/issue05-supermimic-warp-base/`; 2 environments × 2 steps, 4 physical transitions, 2 world updates, 2 imagined actor updates, 2 critic updates. Nonzero world/actor/critic gradients and world loss `0.6648`; actor dimension 64 / critic 253.
  - History/future/yaw-xy layout based on the issue 03 and 04 presets: `runs/supermimic_go2_warp/issue05-supermimic-warp-history-future/`; 11 configured sparse history offsets, 10 future offsets, selected future joint-position/base-height fields and yaw/xy terms. 4 physical transitions, 2 world updates and 2 actor/critic updates; actor dimension 618 / critic 803.
  - Each run exported and reloaded `actor.pt`; maximum output error was `0`.
- Independent CLI processes restored each `checkpoint_1.pt` in full mode and continued to iteration 2: `runs/supermimic_go2_warp/issue05-supermimic-warp-{base,history-future}-resume/`. Both reached 8 cumulative transitions and 4 world/actor/critic updates. Checkpoint comparison showed actual trainable parameter changes: base layout world `14/14` tensors (max delta `0.002005`), actor `6/6` (`0.002009`), critic `6/6` (`0.002010`); history/future layout world `14/14` (`0.002005`), actor `6/6` (`0.001988`), critic `6/6` (`0.002003`). Both restored exports reloaded with error `0`.
- The shared lifecycle also completed a short Warp PPO regression run at `runs/ppo_go2_shared_warp/issue05-common-lifecycle-ppo-check/`: 4 real transitions, 20 actor and critic updates, export reload error `0`.
- Targeted checks: `46 passed, 2 skipped` across shared Go2, composable entry, Warp adapter, and observation parity tests. The two gated GPU pytest cases were skipped by default; real GPU runs above exercised the training and resume paths. No long or remote training was run.
