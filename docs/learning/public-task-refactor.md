# Public Mimic / SuperMimic task implementation

> 后续清理已删除本文中历史阶段的旧配置转发、字段读别名和导入桥接；当前路径及支持边界以 [核心清理记录](core-cleanup-20261104.md) 和 [配置说明](../../configs/README.md) 为准。下面的物理验收结果对应其记录的原始提交。

Implementation starts from aae3db4 in the existing supermimic checkout. The progress ledger is [mimic-supermimic-refactor-progress.md](../mimic-supermimic-refactor-progress.md). Unrelated panda motion data is excluded.

## Ownership and calls

Hydra composes strict runtime schemas in `config/runtime.py`, `config/tracking/schema.py` and `config/go2_shared.py`. Compatibility field names in the composed schemas are read aliases; canonical authored values now live under the directories in [configs/README.md](../../configs/README.md). Unknown keys are never filtered out.

Robot standard joint order is FL, FR, RL, RR, each hip/thigh/calf. Motion adapters reorder named columns into this order. The IsaacLab articulation maps named joints at its boundary. MuJoCo `backends/mujoco/joint_mapping.py` independently resolves generalized-position addresses, generalized-velocity addresses and actuator transmissions. Warp gathers canonical state and scatters resets/controls using these independent maps. Model construction applies gains/efforts/passive parameters by joint name.

`environment/motion/contract.py` records fps, named joint/body order, wxyz local-to-world quaternions, right-handed z-up coordinates, SI units and world link-origin velocities. `environment/motion/sampling.py` owns time offsets, clamp/loop, interpolation, SLERP, contact hold and clip boundaries. Exact-grid SuperMimic transitions remain integer gathers on the explicitly qualified 50 Hz grid; `MotionLib.sample` supplies the continuous public sampler. A yaw/translation reset transform rotates positions, orientations and both velocities. Uniform, first-frame and return-adaptive reset strategies are explicit; the reference recipe preserves HoloMotion f52dd81's sampling/reset/DR values.

`learning/action/residual.py` owns squash, residual clipping, calibration addition, scaling, target projection and previous-action selection. Both baseline sources use the same construction. The shared `control_transition_standing` group (`default_pose_residual`) uses `robot.standing_joint_pos`; historical default-pose recipes explicitly retain the motion-first-frame baseline. Reference residuals target t+dt. Tracking WorldModel inputs encode the actual projected target when target clipping is selected, retaining calibration separately in context. The G1 source imagination action contract is preserved.

Backends prepare `TrackingState` in standard coordinates, then call `learning/reward/control_transition.py` and `learning/reward/tracking.py`. Height/tilt failure and smooth termination live in `environment/task/termination.py`; timeouts/clip ends remain separate. Public recipes set obsolete native guards to null. `termination.*` supplies the sole effective height/tilt threshold; reward compatibility fields are checked aliases. Contact costs remain prohibited when physical/predicted contact forces are unavailable.

`learning/metrics/physical_tracking.py` owns physical_tracking_v1. Joint RMSE is computed per transition, then averaged over valid transitions; positions are mm, angles degrees, velocities SI. Terminal transitions count; failed/padded tails do not. Full-clip evaluation first averages actual measurements per trial/clip and then clips equally. Reward scores may separately penalize unexecuted failure tails with the full planned denominator. Training transition averages and full-clip scores are labeled separately. Old unversioned metric keys retain their historical meanings.

Native Go2 algorithm implementations live under `learning/algorithm/go2_shared`, with old runtime imports forwarding. `backends/isaaclab/control_task_adapter.py` owns native state/index preparation and calls the public task kernels; it does not own the optimizer.

Network classes now live in `rl_infra/model/network/{actor,critic,world_model}`. Legacy learning-network imports forward to these classes. Replay/window selection, model fitting, GAE, lambda-return and update scheduling remain in their respective algorithms. Shared RunningNorm math remains in learning/normalization; actor real-only statistics, critic real/imagined statistics, update boundaries and frozen exports remain explicit in resolved contracts. Network/history sizes can be selected independently of algorithm.

## Keypoint geometry migration

The native MuJoCo contact sphere centre is `[-0.002, 0, -0.213]` on each calf; Board/IsaacLab foot link origins are `[0, 0, -0.213]`. This is a frame-definition difference, not numeric tolerance. `robot/go2_standard.yaml` explicitly selects standard link origins for the public control-transition Warp recipes. Physical collision geoms are unchanged. The old `supermimic_go2_warp54` retains native contact centres. Tests compare all 54 clips against source foot positions directly at 1e-5 m, without an added correction, for the standard definition. Logs/checkpoints record the selected geometry and do not reclassify historical measurements.

## Supported routes and acceptance

| Robot/task runtime | Algorithm | Backend | Implementation | Acceptance |
| --- | --- | --- | --- | --- |
| Go2 native/shared | Mimic PPO / SuperMimic | IsaacLab PhysX | implemented | CPU tests; isolated physical update, checkpoint/recovery, 10 s clip evaluation and actor export |
| Go2 public tracking | reference PPO / SuperMimic | MuJoCo Warp | implemented | CPU tests; isolated PPO/SuperMimic updates, recovery, full-clip evaluation and TorchScript export |
| G1 source reference | reference PPO / SuperMimic | MuJoCo Warp | preserved | source golden/CPU tests; no new G1 physical acceptance |
| G1 reference | either | IsaacLab PhysX | lifecycle unqualified | explicit error; no fallback |
| Go2 deployment evaluation | exported native actor | MuJoCo CPU | existing evaluator preserved | original RSL PPO update/recovery, TorchScript/ONNX export and actual 10 s / 500-step CPU closed loop |
| Batched tracking training | either | MuJoCo CPU | unavailable | explicit unsupported route |
| AMP yaw / multi-turn | AMP PPO | existing IsaacLab entry | preserved | configuration/regression only in this change |

Physical evidence is recorded in [public-task-20261104.json](validation/public-task-20261104.json), including source revisions, artifact hashes, real counters and retained failed attempts. None of these checks certify trained motion quality or full IsaacLab-vs-Warp physics equivalence. No new long training is started.

## Checkpoints and exports

Tracking checkpoints retain the resolved configuration, shared task/model identity, algorithm configuration, source/input hashes, runtime versions, optimizer/replay/RNG/normalizer/curriculum state and progress counters with units. Recovery restarts physical episodes; it does not restore solver/contact state. Contract changes reject full recovery before loading model state. Export stores its actual config, named layout, action processing, keypoint/coordinate semantics and frozen normalization; TorchScript reload parity is checked. Native Go2 checkpoints use the strict task/policy/config digest and do not claim real-robot deployment acceptance.

Compatibility YAML/group aliases do not migrate old checkpoint tensors or logs. To continue a historical run, use its immutable source/configuration snapshot. To change geometry/action/reward state semantics, start a new run (or perform an independently reviewed explicit weight conversion); do not bypass compatibility checks.

## Remaining acceptance limits

Full cross-engine physics parity, G1 physical execution, real-robot deployment and CPU batched training are not certified here. Reset/DR implementations differ in supported physical quantities and strategies; no equivalence between PhysX friction coefficients and MuJoCo frictionloss is asserted. Legacy AMP-specific dictionaries and entrypoints remain isolated rather than being rewritten into the new task schema.

## Canonical configuration behavior

Public native/shared and Warp recipes select the same `control_transition_reference` or `control_transition_standing` action configuration and one Go2 nominal-control definition. Overrides of gains, effort, standing position and action scale reach physical actuation, reward inputs and export metadata. Scalar/map/standard-order-vector controls are validated; unknown fields and conflicting legacy aliases fail. Reference observation uniform augmentation half-widths and goal-velocity scale are effective configuration, with source defaults preserved. Height/tilt termination is selected independently of reward input semantics and reads `termination.*` in the real, imagined and CPU paths.

The CPU evaluator consumes the strict evaluation-only `sim/mujoco/cpu.yaml` profile and records it alongside the immutable IsaacLab training sim configuration. It maps standard tracked link origins without changing collision geometry or inertia. Continued viewing after first failure is excluded from physical_tracking_v1 reductions.

## Final acceptance (2026-11-04)

The final isolated GPU snapshot is `6cde472`, archive SHA-256 `37ad3735d44b4251fa34be1626cec6bfedb390439f66c8c40405076e37a75e0b`, under `/home/xiaoyang/work/rl-infra-public-task-20261104-6cde472` on server3. The later `8b369ed` change only rejects conflicting legacy clip aliases; `f2638a2` fixes named motion adaptation at the CPU/collection boundary and is exercised by the CPU result. Source archives, per-run resolved config/source manifests and prior logs remain in their isolated directories. The evidence JSON retains earlier successful stages and both failed training attempts; records are artifacts, not independent statistical trials.

| Final route | Real rollout / recovery | Actual optimizer counters after recovery | Evaluation / export |
| --- | --- | --- | --- |
| Warp PPO, reference residual | 16 → 32 vector steps, 4 envs | actor 16, critic 16 | complete 190-transition taps clip; TorchScript export |
| Warp SuperMimic, reference residual | 14 → 24 vector steps, 4 envs | world 8, actor 6, critic 12 | complete 190-transition taps clip; TorchScript export |
| Warp PPO / SuperMimic, standing residual | 16 / 14 initial vector steps | PPO actor/critic 8; SM world 4, actor 2, critic 4 | complete selected clip evaluation; export; standing recovery not repeated |
| IsaacLab shared PPO, reference residual | 8 → 12 vector steps, 4 envs | actor 6, critic 6 | full 500-transition stand trial; actor export |
| IsaacLab shared SuperMimic, standing residual | 8 → 12 vector steps, 4 envs | world/actor/critic 11 each | full 500-transition stand trial; actor export |
| Original RSL Mimic PPO | 2 → 3 completed iterations | original RSL PPO learner | actual TorchScript and ONNX exports; CPU result below |

Native independent stand trials completed with failure fraction zero. Across final native training runs, the maximum measured reward adapter difference was `4.62e-7`, and foot FK difference was `2.84e-7 m`. Four saved native TorchScript actors were independently reloaded and compared at batch sizes 1 and 3 with exact zero output difference. Warp capacity overflow was zero; ordinary bounded solver-limit bit 1024 occurred during training and is retained, not relabeled as capacity failure. Smokes use FP32, eager execution and thin networks; BF16/compilation/graph capture and trained-policy quality are outside this acceptance.

The original RSL ONNX actor ran locally for **10 seconds / 500 physical control transitions**, with no failure, ONNX parity max absolute error **0**, and initial standard-foot FK error **9.73e-9 m**. The recorded profile is MuJoCo CPU at 0.002 s physics dt; its frozen training profile remains IsaacLab. `physical_tracking_v1` includes all 500 transitions. The remote Python environment lacked ONNX Runtime, so the verified export was copied to the existing local environment without modifying remote packages. This run exposed and fixed the CPU adapter's source-joint-order assumption: hash validation still precedes named in-memory reordering; source files are never rewritten.

A real Go2 GPU model independently permuted body-tree and actuator order. Reset state and mapped targets matched exactly; one airborne PD transition's largest state difference was `5.96e-8` at a `1e-5` bound. This supplements the multi-step CPU synthetic physical mapping test; it does not establish contact-solver ordering or cross-engine physics equivalence. All54 direct standard-point FK regression remains at `1e-5 m`, without correction offsets or tolerance changes.

Final local regression: **408 passed, 28 skipped, 11 subtests passed**; nine expected compatibility warnings. Independently enabled pinned HoloMotion golden: **3 passed**. Five historical recipes have zero changed pre-existing leaf values against aae3db4. The unrelated Panda motion directory and running server2 AMP source/log/model were not modified; no new long training was started.
