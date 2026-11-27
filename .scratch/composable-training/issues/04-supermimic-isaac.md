# 04: 接入 SuperMimic + Isaac Lab

**What to build:** 世界模型预测转换为命名机器人状态，真实与想象路径调用同一任务计算。

**Blocked by:** 02：贯通参数化观测与策略导出

**Status:** completed

- [x] 世界模型预测转换为命名机器人状态，真实与想象路径调用同一任务计算。
- [x] 实际完成世界模型与策略更新，不只完成预热。
- [x] 独立进程恢复后继续更新，导出重载数值一致。

## Verification

- The registered `go2_shared + reference_tracking + isaaclab + supermimic` composition uses the Go2 shared learner and Isaac adapter; it does not dispatch to the legacy `tracking_shared` runner. The adapter decodes predicted state vectors through `RobotState`, and real/imagination paths both use `ReferenceTrackingTask` and the configured observation assembler for task evaluation, reward, termination, and observations.
- Added `test_supermimic_model_step_fits_world_and_updates_from_real_transition` to cover the learner's real-transition → model-fit → imagined actor/value update path after the configured warmup, including changed learner state.
- RTX 4060 Laptop / CUDA, Torch 2.7.0+cu128, Isaac Lab 0.47.2: real Isaac Lab run with 2 environments × 2 control steps, one iteration, `algorithm.model.warmup_steps=1`, world window/batch 1/2, imagination horizon/batch 2/2. It recorded 4 real transitions, 2 world updates, 2 actor updates, and 2 critic updates; world loss was `0.6708` and actor/critic gradients were nonzero. Output: `runs/supermimic_go2/issue04-supermimic-smoke/`.
- A separate CLI process restored `checkpoint_1.pt` in full mode and continued from iteration 1 / 2 vector steps to iteration 2 / 4 vector steps. World/actor/critic update counts advanced from 2/2/2 to 4/4/4; all actor, critic, and world network parameter tensors changed (6/6, 6/6, and 10/10 respectively; maximum deltas `0.00196`, `0.00199`, and `0.00196`). Reloaded exported TorchScript versus the restored checkpoint actor on identical CPU inputs had maximum error `0`. Output: `runs/supermimic_go2/issue04-supermimic-resume/`.
- Physical parity in the first run: actor `0`, critic `2.83e-7`, reward `5.96e-8`, foot FK `2.83e-7`; exported actor reload error `0`. This is a bounded integration check, not a convergence or policy-quality claim.
- Targeted checks: `29 passed` (`tests/tracking/test_composable_entry.py`, `tests/tracking/test_go2_shared.py`); `git diff --check` passed. No long training or remote execution was performed.
