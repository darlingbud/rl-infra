# Public Mimic / SuperMimic task implementation

Implementation starts from aae3db4 in the existing supermimic checkout. The progress ledger is [mimic-supermimic-refactor-progress.md](../mimic-supermimic-refactor-progress.md). Unrelated panda motion data is excluded.

## Ownership and calls

Hydra composes strict runtime schemas in `config/runtime.py`, `config/tracking/schema.py` and `config/go2_shared.py`. Compatibility field names in the composed schemas are read aliases; canonical authored values now live under the directories in [configs/README.md](../../configs/README.md). Unknown keys are never filtered out.

Robot standard joint order is FL, FR, RL, RR, each hip/thigh/calf. Motion adapters reorder named columns into this order. The IsaacLab articulation maps named joints at its boundary. MuJoCo `backends/mujoco/joint_mapping.py` independently resolves generalized-position addresses, generalized-velocity addresses and actuator transmissions. Warp gathers canonical state and scatters resets/controls using these independent maps. Model construction applies gains/efforts/passive parameters by joint name.

`environment/motion/contract.py` records fps, named joint/body order, wxyz local-to-world quaternions, right-handed z-up coordinates, SI units and world link-origin velocities. `environment/motion/sampling.py` owns time offsets, clamp/loop, interpolation, SLERP, contact hold and clip boundaries. Exact-grid SuperMimic transitions remain integer gathers on the explicitly qualified 50 Hz grid; `MotionLib.sample` supplies the continuous public sampler. A yaw/translation reset transform rotates positions, orientations and both velocities. Uniform, first-frame and return-adaptive reset strategies are explicit; the reference recipe preserves HoloMotion f52dd81's sampling/reset/DR values.

`learning/action/residual.py` owns squash, residual clipping, calibration addition, scaling, target projection and previous-action selection. Both baseline sources use the same construction. New `standing_residual` uses `robot.standing_joint_pos`; historical default-pose recipes explicitly retain the motion-first-frame baseline. Reference residuals target t+dt. Tracking WorldModel inputs encode the actual projected target when target clipping is selected, retaining calibration separately in context. The G1 source imagination action contract is preserved.

Backends prepare `TrackingState` in standard coordinates, then call `learning/reward/control_transition.py` and `learning/reward/tracking.py`. Height/tilt failure and smooth termination live in `environment/task/termination.py`; timeouts/clip ends remain separate. Public recipes set obsolete native guards to null. `termination.*` supplies the sole effective height/tilt threshold; reward compatibility fields are checked aliases. Contact costs remain prohibited when physical/predicted contact forces are unavailable.

`learning/metrics/physical_tracking.py` owns physical_tracking_v1. Joint RMSE is computed per transition, then averaged over valid transitions; positions are mm, angles degrees, velocities SI. Terminal transitions count; failed/padded tails do not. Full-clip evaluation first averages actual measurements per trial/clip and then clips equally. Reward scores may separately penalize unexecuted failure tails with the full planned denominator. Training transition averages and full-clip scores are labeled separately. Old unversioned metric keys retain their historical meanings.

Network classes now live in `rl_infra/model/network/{actor,critic,world_model}`. Legacy learning-network imports forward to these classes. Replay/window selection, model fitting, GAE, lambda-return and update scheduling remain in their respective algorithms. Shared RunningNorm math remains in learning/normalization; actor real-only statistics, critic real/imagined statistics, update boundaries and frozen exports remain explicit in resolved contracts. Network/history sizes can be selected independently of algorithm.

## Keypoint geometry migration

The native MuJoCo contact sphere centre is `[-0.002, 0, -0.213]` on each calf; Board/IsaacLab foot link origins are `[0, 0, -0.213]`. This is a frame-definition difference, not numeric tolerance. `robot/go2_standard.yaml` explicitly selects standard link origins for the public control-transition Warp recipes. Physical collision geoms are unchanged. The old `supermimic_go2_warp54` retains native contact centres. Tests compare all 54 clips against source foot positions directly at 1e-5 m, without an added correction, for the standard definition. Logs/checkpoints record the selected geometry and do not reclassify historical measurements.

## Supported routes and acceptance

| Robot/task runtime | Algorithm | Backend | Implementation | Acceptance |
| --- | --- | --- | --- | --- |
| Go2 native/shared | Mimic PPO / SuperMimic | IsaacLab PhysX | implemented | CPU task/optimizer tests; new physical smoke pending |
| Go2 public tracking | reference PPO / SuperMimic | MuJoCo Warp | implemented | CPU task/model tests; new physical smoke pending |
| G1 source reference | reference PPO / SuperMimic | MuJoCo Warp | preserved | source golden/CPU tests; no new G1 physical acceptance |
| G1 reference | either | IsaacLab PhysX | lifecycle unqualified | explicit error; no fallback |
| Go2 deployment evaluation | exported native actor | MuJoCo CPU | existing evaluator preserved | new physical acceptance pending |
| Batched tracking training | either | MuJoCo CPU | unavailable | explicit unsupported route |
| AMP yaw / multi-turn | AMP PPO | existing IsaacLab entry | preserved | configuration/regression only in this change |

Physical results will be appended below after isolated runs. None of these checks certify trained motion quality or full IsaacLab-vs-Warp physics equivalence. No new long training is started.

## Checkpoints and exports

Tracking checkpoints retain the resolved configuration, shared task/model identity, algorithm configuration, source/input hashes, runtime versions, optimizer/replay/RNG/normalizer/curriculum state and progress counters with units. Recovery restarts physical episodes; it does not restore solver/contact state. Contract changes reject full recovery before loading model state. Export stores its actual config, named layout, action processing, keypoint/coordinate semantics and frozen normalization; TorchScript reload parity is checked. Native Go2 checkpoints use the strict task/policy/config digest and do not claim real-robot deployment acceptance.

Compatibility YAML/group aliases do not migrate old checkpoint tensors or logs. To continue a historical run, use its immutable source/configuration snapshot. To change geometry/action/reward state semantics, start a new run (or perform an independently reviewed explicit weight conversion); do not bypass compatibility checks.

## Remaining acceptance limits

Full cross-engine physics parity, G1 physical execution, real-robot deployment and CPU batched training are not certified here. Reset/DR implementations differ in supported physical quantities and strategies; no equivalence between PhysX friction coefficients and MuJoCo frictionloss is asserted. Legacy AMP-specific dictionaries and entrypoints remain isolated rather than being rewritten into the new task schema.
