# 07: 删除旧路线与重复实现

**What to build:** 删除已迁移旧入口、重复任务计算和配置，所有调用方使用共同契约。

**Blocked by:** 05：接入 SuperMimic + MuJoCo Warp、06：验证扩展注册与能力拒绝

**Status:** completed

- [x] 删除已迁移旧入口、重复任务计算和配置，所有调用方使用共同契约。
- [x] 旧检查点不兼容恢复明确拒绝。
- [x] 更新实际操作文档和回归测试，Go2 训练不再依赖旧双输入运行路线。

## Verification

- Removed the `Go2Task` compatibility alias and updated its evaluation/test callers to use `IsaacLabGo2Adapter`. Isaac Lab physical termination, reward inputs and observations now pass through `ReferenceTrackingTask`; predicted-state evaluation already uses that same task. The independent yaw-turn/AMP and G1 source implementations remain isolated.
- The old `experiment=mimic_offsets` Go2 RSL alias was removed. `ppo_go2_shared_offsets` and `supermimic_go2_offsets` retain the confirmed parameterized observation selection for current/history/future terms, order, offsets and future fields.
- The training-console motion-to-package preparation now resolves its Go2 template from `ppo_go2_shared`, not the retired direct-RSL `mimic` recipe; deployment still validates its own action/runtime contract.
- Both `cli.train` and the legacy tracking runtime entrypoint reject Go2 reference-tracking training before simulator start. This includes old Go2 `tracking_shared` configurations; the Go2 shared composition dispatches via its registered task/learning-route/backend plan rather than an algorithm × backend fallback. Legacy config compositions remain available to low-level regression tests, not as a training route.
- Resume preflight inspects saved run configuration and rejects legacy Go2 `tracking_shared` checkpoints before simulator startup, with an explicit two-input history/goal incompatibility message. The checkpoint lifecycle also guards payloads without a readable sidecar. The legacy exporter gives a corresponding Go2-specific rejection. G1 source checkpoint/export behavior is unchanged.
- Regression: 105 passed, 3 skipped across route retirement, composition, observation parity, checkpoint/export, Go2 shared learner and legacy source-level tests. `py_compile` and `git diff --check` passed.
- Warp GPU regression in `env_isaaclab`: `TRACKING_GPU_TESTS=1 ... pytest -q tests/tracking/test_mujoco_warp_go2.py` — 3 passed.
- Real Isaac Lab PPO regression in `env_isaaclab`: `ppo_go2_shared`, Go2 stand motion, 2 envs × 2 control steps, 1 iteration; 4 real transitions, 20 actor + 20 critic updates, checkpoint and export reload error 0. Shared-vs-physical maxima: actor 0, critic `2.83e-7`, reward `2.09e-7`, foot FK `2.83e-7`. Output: `/tmp/opencode/issue07-runs/ppo_go2_shared/issue07-isaac-task-smoke/`. This is a bounded regression, not four-combination acceptance or policy-quality evidence.
- Full repository suite in `env_isaaclab`: 440 passed, 9 skipped, 11 subtests passed; one unrelated failure remains in `tests/backends/test_reference_ghost.py::test_console_recorder_uses_post_tick_callback_without_mj_step_patch` because this environment's MuJoCo 3.11.0 module does not expose top-level `mujoco.Renderer`. It is not reported as passing.
