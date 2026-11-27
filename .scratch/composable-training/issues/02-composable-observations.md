# 02: 贯通参数化观测与策略导出

**What to build:** 观测项、顺序、历史项及长度、未来参考项及窗口显式组合，无固定默认布局。

**Blocked by:** 01：以 PPO + Isaac Lab 打通共同训练入口

**Status:** completed

- [x] 观测项、顺序、历史项及长度、未来参考项及窗口显式组合，无固定默认布局。
- [x] 包含与 runtime 同口径 yaw 和 xy 跟踪误差。
- [x] 共同任务计算生成观测，策略显式组织单输入或多输入；不硬编码维度。
- [x] 训练、恢复兼容性、导出重载数值一致，不支持的布局明确拒绝。

## Verification

- Removed the Go2 shared runtime's single-frame-only validation. Observation widths now derive from configured actor/critic terms, sparse history offsets, future offsets, and an explicit ordered subset of future reference fields.
- `ReferenceTrackingTask.observations` is called by both Isaac Lab's physical observation path and the Go2 shared adapter's predicted-state path. Both use the same field formulas for reference-relative yaw/xy, frame transforms, and named critic inputs. The model rollout carries full history buffers in replay and functionally advances those buffers; raw actions are converted through the configured action-history rule before entering the next observation.
- Policy metadata records `single_flat_tensor_v1` and its computed layout. Actor TorchScript is reloaded and compared with the learner. Runtime action-package export explicitly rejects actor history and unsupported actor terms rather than silently flattening them.
- Targeted offline checks: `60 passed`, including NumPy/Torch observation parity with custom future fields/order and sparse history, PPO updates for alternate layouts, SuperMimic imagined-history updates, runtime layout rejection, and `tests/deployment_export/test_package.py`. The package test exercised the official verifier at `/home/donquiheto/work/lowlevel-runtime/output/rlinfra-v1-verifier/motion_policy_check`; supported current-frame offsets passed.
- RTX 4060 short PPO + Isaac Lab run, each with 2 environments × 2 steps per iteration:
  - `runs/ppo_go2_shared/issue02-accepted-base/` and `runs/ppo_go2_shared/issue02-accepted-base-resume/`: computed actor input 64; 4 real transitions at iteration 1, independently resumed to iteration 2 / 8 cumulative transitions; 20 then 40 cumulative actor updates. Reload parity `0`; physical actor/critic/reward parity maxima `0`, `2.84e-7`, `2.09e-7`.
  - `runs/ppo_go2_shared/issue02-accepted-history-future-offsets/` and `runs/ppo_go2_shared/issue02-accepted-history-future-offsets-resume/`: computed actor input 618 from the selected layout, 11 sparse history offsets, 10 future offsets, future fields `[reference_joint_pos, reference_base_height]`, and actor yaw/xy terms. Independently resumed from iteration 1 to 2 / 8 cumulative transitions; 20 then 40 cumulative actor updates. Reload parity `0`; physical actor/critic/reward parity maxima `0`, `7.16e-7`, `3.28e-7`. Checkpoint comparison showed 9 actor tensors changed after resume; reloaded export versus restored checkpoint policy error was `0` on seeded inputs.
- Full-suite limitation: `pytest -q` cannot collect two modules because `mujoco` is absent. Excluding those two collection-blocked files yielded 379 passed, 9 skipped, 5 failures, and 12 setup errors; every failure/setup error shown depends on the same missing `mujoco` package. These are not reported as passed.
