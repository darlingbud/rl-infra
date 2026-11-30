# Integration review: f1902b3...1d1d101

Status: finding-resolved; acceptance-partial

## Standards

0 hard violations, 0 open code findings. The prior judgement-call finding is resolved: Isaac `DomainRandomization.randomization_metrics` and the Warp adapter now use the shared public projection in `rl_infra.learning.metrics.tracking`, which owns selected-item filtering and public CoM/noise names. Backend-specific readback and measurement acquisition remain in each adapter. Warp still reports mapped sliding friction only and does not invent restitution.

## Spec

No scope creep or additional substantiated semantic divergence found in reviewed real/predicted reward, termination/reset, checkpoint and logging paths. Requirements remain partially verified: four-combination public CLI runs and independent restore, normal completed episodes, per-transition/episode evidence, real noise/disturbance/material readback and PhysX controlled experiments. Synthetic TensorBoard/JSONL event comparisons do not establish real backend acceptance.

## Resolution Evidence

- Common projection regression tests cover selected-item filtering, public names for CoM/noise/disturbances, and omission of unavailable material fields. Backend-facing assertions were added to the existing opt-in Isaac and Warp readback tests.
- CPU-only regression command with GPU/Isaac acceptance flags unset: `env -u TRACKING_GPU_TESTS -u TRACKING_ISAAC_TESTS CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. /home/donquiheto/miniconda3/envs/env_isaaclab/bin/python -m pytest -q tests/tracking tests/learning/test_physical_randomization.py tests/learning/test_material_randomization.py tests/learning/test_disturbance_pulses.py tests/backends/test_cpu_public_tracking.py tests/backends/test_isaaclab_physical_randomization.py` — **318 passed, 16 skipped**. No simulator, Kit, GPU, or training workload was run.
- `py_compile` and `git diff --check` passed.

## Remaining acceptance gaps outside these findings

The reviewed integration now includes `3052344` (`fix: handle Isaac actuator slices and omit undefined Warp ratios`): Isaac slice selectors are expanded safely, and Warp mass/inertia metrics exclude zero-nominal bodies. The new Isaac slice regression passed in the CPU suite. The opt-in Warp readback test for configured `[0.98, 1.02]` bounds and the new Isaac backend-metric assertions were not run because simulator/GPU workloads are out of scope here. Treat the previous CLI slice failure and ~0.765 Warp aggregate as code-path fixes pending real backend revalidation, not as accepted simulator evidence.

Other acceptance gaps remain: four-combination public CLI runs and independent restore, normal completed episodes, per-transition/episode evidence, real noise/disturbance/material readback, PhysX controlled experiments, and raw-event comparison.

## Follow-up

Revalidate touched behavior and rerun affected bounded acceptance after blocker fixes. The review finding is resolved, but this does not close ticket09's remaining evidence or ticket10 / any missing simulator acceptance. Full completion also requires final review of later changes and safe cleanup of this task's merged worktrees.

## Merger Evidence (2026-11-30)

- Fast-forwarded `integration/training-semantics` from `64a209bb7cae63f8f388c5832bb623d944987bd1` to merge commit `a0615bbc0e01beec21a35ed6bae8f494c72ec436` (parents `2da7ccb24a113255b5a67bceadede09e3465b4f2` and `64a209bb7cae63f8f388c5832bb623d944987bd1`). Ancestry checks confirm both parents and blocker-fix commit `30523440c35c7ad9a99e23f3e52c84622b1becd6` are included.
- Inspected the real call sites: Isaac `joint_env.py` records `self.dr.randomization_metrics()` at the real-transition seam; Warp obtains `randomization_metrics()` in its diagnostics-enabled step path. Both adapters supply lazy backend-specific measurements to the shared selector/projector. Warp public material metrics contain mapped `sliding_friction` only; no restitution metric is emitted. Its mass and inertia body selections use independent nonzero-nominal masks.
- Preserved the Isaac actuator-slice handling (`torch.arange(...)[actuator.joint_indices]`) and its existing CPU regression. Ticket10's real-backend acceptance remains **PARTIAL, non-accepted**; no simulator-backed assertions were counted as passed.
- CPU-only verification in `env_isaaclab`, with GPU/Isaac opt-in flags unset and CUDA disabled: `env -u TRACKING_GPU_TESTS -u TRACKING_ISAAC_TESTS CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. /home/donquiheto/miniconda3/envs/env_isaaclab/bin/python -m pytest -q tests/backends/test_isaaclab_physical_randomization.py tests/tracking tests/learning/test_physical_randomization.py tests/learning/test_material_randomization.py tests/learning/test_disturbance_pulses.py tests/backends/test_cpu_public_tracking.py` — **318 passed, 16 skipped**. `git diff --check 64a209bb7cae63f8f388c5832bb623d944987bd1..HEAD` passed. No GPU, Kit, simulator, or training workload was run.
