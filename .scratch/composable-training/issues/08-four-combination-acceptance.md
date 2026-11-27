# 08: 执行最终四组合验收

**What to build:** 清理后同一源码版本执行 PPO/SuperMimic × Isaac Lab/MuJoCo Warp 四组合。

**Blocked by:** 07：删除旧路线与重复实现

**Status:** completed

- [x] 清理后同一源码版本执行 PPO/SuperMimic × Isaac Lab/MuJoCo Warp 四组合。
- [x] 逐一提供真实采样、目标参数更新、独立进程恢复后继续更新证据。
- [x] 导出重载数值一致；runtime 支持结构通过实际官方 verifier。
- [x] 共同任务数值测试覆盖坐标、偏移符号、重置、终止、真实及预测路径。
- [x] 缺少设备或依赖明确标为未验收，不能用跳过或预检替代；GPU 验收项已实际运行，其他 skip 单独列出。

## Verification

- Final source lock: Git HEAD `96fe2740423b9d0924853b392c6ad0ded09f89b9`; working-tree source/config/assets SHA-256 fingerprint `d34f7320ca06f8d2caecc1dc43982121bcbcb6822d883806edf77531bbe410aa` over 512 files plus scoped Git diff. Evidence: [source manifest](../acceptance/source-manifest.json), [environment and tool hashes](../acceptance/environment.json).
- An initial package-export attempt exposed that MuJoCo Warp runs discarded preflight motion hashes from `policy_interface.json`. `mujoco_warp_runner` now preserves that metadata; all four combinations and their independent resumes were rerun after this fix under the final fingerprint. The small `Renderer` test-compatibility adjustment is also included in the fingerprint.
- Each final run used Go2 `go2_stand_10s`, 2 environments × 2 control steps. First process: 4 real transitions per combination. A separate CLI process restored iteration 1 in `full` mode and continued to iteration 2 / 8 cumulative transitions. PPO actor/critic updates: 1/1 initially, 2/2 cumulative after resume. SuperMimic world/actor/critic updates: 2/2/2 initially, 4/4/4 cumulative. Nonzero initial gradient norms were recorded.
- Direct checkpoint comparison (iteration 1 vs. the checkpoint produced after independent resume) found changes in every trainable network tensor: PPO actor and critic 6/6 each; SuperMimic actor and critic 6/6 each, world 10/10 each. TorchScript-vs-checkpoint and in-run export/reload maximum errors were 0. ONNX Runtime vs. TorchScript SDK-order errors were `5.72e-6`–`7.63e-6`.
- All four actual Go2 action packages passed `/home/donquiheto/work/lowlevel-runtime/output/rlinfra-v1-verifier/motion_policy_check` using `/home/donquiheto/work/lowlevel-runtime/contracts/action-package/v1`. Verifier status was `passed` with no errors; it emitted non-fatal `from_frame` / `to_frame` unknown-field warnings. Evidence: [package verification](../acceptance/package-verification.json), [ONNX parity](../acceptance/onnx-parity.json), and [independent checkpoint comparison](../acceptance/checkpoint-comparison.json).
- Focused shared-task/layout/GPU regression: **59 passed**, including actual CUDA Warp cases for ordinary and history/future/yaw/xy layouts. It covers named physical/predicted state parity, coordinates, joint order, reset/action history, termination, yaw/xy signs, and history/future assembly. Full suite: **441 passed, 9 skipped, 11 subtests passed**; skips are reported separately and are not treated as acceptance passes. Evidence: [test results](../acceptance/test-evidence.json).
- Environment limitation: MuJoCo 3.11.0 lacks the top-level `mujoco.Renderer`; importing the classic Renderer fails because `glfw` is absent. The test's fake renderer compatibility path passes, but native/video rendering is **not** claimed. Isaac Lab emitted visual-prim reference warnings while creating scenes; both physical training and resume rollouts completed. No convergence, policy-quality, or hardware claim is made.
- Concise report and machine-readable summary: [acceptance report](../acceptance/report.md), [acceptance JSON](../acceptance/acceptance.json), [CLI commands and run evidence](../acceptance/cli-runs.json). No commits or pushes were made.
