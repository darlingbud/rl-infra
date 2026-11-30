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
