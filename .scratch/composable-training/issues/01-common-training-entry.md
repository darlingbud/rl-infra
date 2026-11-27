# 01: 以 PPO + Isaac Lab 打通共同训练入口

**What to build:** 命名机器人状态、共同任务计算通过公开组合入口驱动 PPO + Isaac Lab。

**Blocked by:** None (can start immediately)

**Status:** completed

- [x] 命名机器人状态、共同任务计算通过公开组合入口驱动 PPO + Isaac Lab。
- [x] 真实短 rollout 的采样计数和 PPO 目标参数均变化。
- [x] 保存后独立进程恢复并继续更新；策略导出重载数值一致。
- [x] 迁移期间保留旧入口，已有测试保持可运行。

## Verification

- `rl_infra.learning.runtime.composition.compose_training` explicitly composes the Go2 reference-tracking task, Isaac Lab adapter and learner; unsupported combinations fail instead of falling back. `RobotState` names the backend-neutral state fields and keeps the previous flat model/checkpoint layout. The legacy `Go2Task` name and `rl-infra-train` dispatch remain available.
- Real Isaac Lab PPO smoke: `ppo_go2_shared`, `assets/motions/go2_stand_10s`, 2 environments × 2 steps, 1 iteration. Result: 2 vector steps / 4 real transitions, 1 actor and 1 critic update. PhysX/shared parity maxima: actor `3.73e-9`, critic `2.84e-7`, reward `1.94e-7`, foot FK `2.84e-7`. Output: `runs/ppo_go2_shared/issue01-ppo-smoke2/`.
- Independent process resumed `checkpoint_1.pt` with full state and continued to iteration 2: cumulative 4 vector steps / 8 transitions, 2 actor and 2 critic updates. 8 actor-network tensors changed between checkpoints (maximum absolute delta `1.0014e-3`). Output: `runs/ppo_go2_shared/issue01-ppo-resume/`.
- Reloaded `actor.pt` and compared it with the resumed checkpoint policy on the same CPU inputs: maximum absolute output error `0`.
- Targeted compatibility tests: 35 passed. Full suite is dependency-blocked: the environment lacks `mujoco`; 374 tests passed, 9 skipped, and the remaining 5 failures / 12 setup errors all require that missing package. Two additional MuJoCo test modules also fail collection for the same reason.
