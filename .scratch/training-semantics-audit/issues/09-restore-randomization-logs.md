# 09: 随机化日志与恢复一致性

**What to build:** 使用者能从公共日志核实随机化实际生效，并在独立恢复后继续同义训练。

**Blocked by:** 04: 质量、惯量、质心和增益随机化, 05: 共同观测噪声, 06: 速度冲量与力／力矩脉冲, 07: 材料随机化与引擎映射, 08: 公共任务与回合日志

**Status:** ready-for-agent

- [ ] 公共指标记录实际随机化参数和必要调度信息，缺测量不填造；相同样本跨后端口径一致。
- [x] 复用共同 checkpoint 生命周期，保存学习状态、sampler、RNG 和必要随机化调度状态；明确新回合恢复及不恢复求解器状态。
- [ ] 四组合独立进程恢复后继续参数更新，计数和日志横轴单调，采样/调度符合声明。
- [x] 任务语义版本与旧评分/输入定义兼容性明确；不兼容 checkpoint 拒绝或显式迁移，不静默续训。

实施授权：用户已调用 implement-spec 并指定 OpenCode 子智能体；按依赖图实施。真实训练仅限验收所需的独立 bounded 运行，不重启既有训练。

## Comments

### Implementation evidence (2026-11-30)

- The shared `Randomization/` metric family now consumes backend measurements at each real transition. It reports actual mass/inertia and gain ratios, signed base-local CoM offsets, material values, actor-noise standard deviations, applied disturbance magnitudes, and live event/pulse countdowns. Reductions and units are documented in `PUBLIC_METRIC_DICTIONARY`; missing values are omitted. Isaac values are cached only after simulator readback checks. Warp reports its actual mapped `sliding_friction` separately and omits restitution because MuJoCo Warp has no restitution measurement; it does not emit a fabricated zero. These tags share TensorBoard/JSONL and cumulative `vector_steps` logging.
- Shared Go2 checkpoints are now `go2-shared-v2` with task semantics `go2_reference_tracking_v1`, a hash of the selected task/route/backend capability declarations, and a validated `real_transitions` counter. They restore learner state, adaptive sampler state, Python/NumPy/Torch CPU/CUDA RNG, and randomization-schedule identity/RNG. Recovery intentionally starts fresh episodes: live disturbance countdowns and active pulses are not serialized, reset clears/resamples episode-local schedule state, and physics solver state is not restored. This distinction is recorded in both checkpoints and `runtime_contract.json`.
- Checkpoint resume preflight rejects old/missing task-semantics metadata and mismatched capability identity from the run contract before backend startup where the sidecar is available; lifecycle restore independently rejects legacy v1 checkpoints and incompatible semantics/identity. No silent migration is provided.
- TDD/public-seam evidence: `tests/tracking/test_randomization_logs.py` verifies measured-value aggregation, omission, and both shared logger paths; `tests/tracking/test_go2_lifecycle_checkpoint.py` runs save/restore across an independent CPU process through `run_lifecycle`, verifies fresh reset, continued parameter updates and monotonic vector/transition counters, and rejects old/incompatible checkpoints; `tests/learning/test_disturbance_pulses.py` verifies schedule identity and fresh-episode behavior.
- CPU regression command: `env -u TRACKING_GPU_TESTS -u TRACKING_ISAAC_TESTS OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. conda run -n env_isaaclab python -m pytest -q tests/tracking tests/learning/test_physical_randomization.py tests/learning/test_material_randomization.py tests/learning/test_disturbance_pulses.py tests/backends/test_cpu_public_tracking.py` — **313 passed, 14 skipped**. `py_compile` and `git diff --check` passed.

### Acceptance still pending

- The independent-process test is CPU-only and uses the shared lifecycle seam, not the simulator/CLI; it does not count as four-combination training acceptance. Real Mimic PPO/SuperMimic × Isaac Lab/Warp restart runs, actual backend randomization metric readback against raw transitions, and event/log axis comparison remain unverified. Given the host's approximately 3 GiB available memory/no swap and prior Isaac signal-9/Warp-137 failures, no real training or simulator/GPU process was started. Hardware acceptance remains open; no existing training was restarted.
- The first and third checklist items stay unchecked until same-sample cross-backend metric/readback evidence and all four bounded independent-process training recoveries are available.

### Merger evidence (2026-11-30)

- Fast-forward integrated `3b3114a68a2d8eacf73de991c97b656557e45408` onto `integration/training-semantics` from its direct parent, with no conflict resolution or edits to the implementation.
- Rechecked the v2 restore path: checkpoint task/capability identity is validated; learner and sampler state plus global RNG are restored, then the randomization schedule identity/RNG, and only then the supplied reset starts fresh episodes. Active force/torque pulses and live countdowns are intentionally not serialized or presented as continued live state.
- Rechecked metric sources and logging axes: backend-supplied parameter measurements feed the shared reducer; unavailable measurements are omitted. Warp reports its mapped `sliding_friction` value and does not emit a restitution metric. JSONL/TensorBoard axes use cumulative `vector_steps`; `real_transitions` is derived from vector steps × environment count and validated on restore.
- CPU verification in `env_isaaclab`: `env -u TRACKING_GPU_TESTS -u TRACKING_ISAAC_TESTS OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. conda run -n env_isaaclab python -m pytest -q tests/tracking tests/learning/test_physical_randomization.py tests/learning/test_material_randomization.py tests/learning/test_disturbance_pulses.py tests/backends/test_cpu_public_tracking.py` — **313 passed, 14 skipped**. `git diff --check d7f400d97ac8ea46896520b9b450533d0c078981..HEAD` passed.
- Simulator-backed readback and the four independent-process Mimic PPO/SuperMimic × Isaac Lab/Warp recoveries remain unverified; the corresponding first and third checklist items remain open. No GPU, Kit, simulator, training, or push was run.

### Shared metric projection follow-up (2026-11-30)

- Public randomization selection and projection now live in `rl_infra.learning.metrics.tracking.project_public_randomization_metrics`: it owns selected-item filtering, CoM axis tags, actor-noise suffixes, and common disturbance/material names. Isaac and Warp retain backend-specific acquisition from their respective readback/state.
- Material capabilities remain explicit: Isaac provides static/dynamic friction and restitution measurements; Warp supplies only its mapped `sliding_friction`. Missing fields are omitted; no Warp restitution value is synthesized. The Warp nonzero-nominal mass/inertia mask and Isaac actuator-slice mapping from the integrated blocker fixes are preserved.
- Regression evidence: common metric projection tests plus existing CPU suites, run with GPU/Isaac acceptance flags unset — **318 passed, 16 skipped**. The added assertions in actual Isaac/Warp readback acceptance tests are opt-in and were not run. No simulator, Kit, GPU, or training workload was started.
- The first checklist item remains unchecked: same-sample cross-backend readback and four-combination independent-process training recovery are still not available. Ticket10 acceptance remains partial; this refactor does not close any real-backend acceptance.

### Merger evidence (2026-11-30)

- Fast-forwarded `integration/training-semantics` from `64a209bb7cae63f8f388c5832bb623d944987bd1` to `a0615bbc0e01beec21a35ed6bae8f494c72ec436` (merge parents: implementation `2da7ccb24a113255b5a67bceadede09e3465b4f2`, prior integration tip `64a209bb7cae63f8f388c5832bb623d944987bd1`). Verified ancestry for both parents, blocker-fix commit `30523440c35c7ad9a99e23f3e52c84622b1becd6`, and earlier integration merge `c54557fc8474561535302fe409c7acc573f2f16b`.
- Traced production call sites: Isaac `joint_env.py` logs `self.dr.randomization_metrics()` at the transition seam; Warp calls its adapter projection on the diagnostics-enabled step path. The shared projector handles common selection/naming while each backend retains its own measurements. Warp exposes mapped `sliding_friction` only in public randomization metrics and does not emit restitution. Mass and inertia use separate Warp masks based respectively on positive nominal mass and positive nominal inertia sum.
- Confirmed the Isaac actuator slice fix remains present and its CPU regression is in the focused suite. Ticket10 remains **PARTIAL, non-accepted**: real Isaac/Warp readback, GPU/Kit, and four-combination acceptance were not run.
- CPU-only command in `env_isaaclab` with GPU/Isaac opt-in flags unset: `env -u TRACKING_GPU_TESTS -u TRACKING_ISAAC_TESTS CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. /home/donquiheto/miniconda3/envs/env_isaaclab/bin/python -m pytest -q tests/backends/test_isaaclab_physical_randomization.py tests/tracking tests/learning/test_physical_randomization.py tests/learning/test_material_randomization.py tests/learning/test_disturbance_pulses.py tests/backends/test_cpu_public_tracking.py` — **318 passed, 16 skipped**. `git diff --check 64a209bb7cae63f8f388c5832bb623d944987bd1..HEAD` passed. No GPU, Kit, simulator, or training workload was started.
