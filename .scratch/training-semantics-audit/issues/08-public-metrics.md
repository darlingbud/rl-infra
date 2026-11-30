# 08: 公共任务与回合日志

**What to build:** 四组合输出同口径任务、回合和 RSI 指标，并能在实际 TensorBoard 事件中验证。

**Blocked by:** 02: 预测状态独立计算与共同软生存权重, 03: 共同回合与 RSI 全流程

**Status:** ready-for-agent

- [x] 共同定义奖励分项/总值/百分比、跟踪误差、终止原因、完成回合数/长度/时长/回报、RSI 评分及分桶概率的名字、单位、分母与 reduction。
- [x] 相同转移及回合序列得到相同公共聚合；没有完成回合时省略未定义均值，不输出伪造或过期数据。
- [x] 复用共同写出流程，算法/后端专有诊断单独扩展；明确旧日志名称迁移。
- [ ] 读取四组合真实事件验证 tag、值和 vector_steps 横轴，并对照 JSONL 的 iteration/real_transitions 与原始数据。

实施授权：用户已调用 implement-spec 并指定 OpenCode 子智能体；按依赖图实施。真实训练仅限验收所需的独立 bounded 运行，不重启既有训练。

## Comments

### Implementation and metric contract

`rl_infra.learning.metrics.tracking.PUBLIC_METRIC_DICTIONARY` is the metric contract. Reward terms and total reward are arithmetic means over real control transitions (including the terminal transition); reward percentages derive from the reduced weighted term and configured maximum. Versioned physical tracking metrics use `Tracking/physical_tracking_v1/<metric>` and average each documented per-transition value over the same valid real-transition population. Termination reasons, failure and truncation fractions use ended episodes as denominator. Episode return, length and duration are means over episodes ended in the interval; `Episode/completed_count` is always present, including zero, while episode means are omitted for an empty interval. RSI episode similarity is averaged over sampler-scored segments/episodes; probability bins, temperature and normalized entropy are latest adaptive-sampler snapshots.

Isaac Lab and MuJoCo Warp now send real transitions through `record_public_task_transition` and the shared `RolloutMetrics` reduction. Both use `RunLogger`/`TransitionLogger` for TensorBoard and JSONL output. TensorBoard uses cumulative `vector_steps` as its step for both routes; `Train/real_vector_steps` and `Train/real_transitions` are also scalar tags, while JSONL records `iteration`, `vector_steps` and `real_transitions`. Backend-only Isaac diagnostics are under `Backend/IsaacLab/`; PPO/SuperMimic diagnostics retain their own groups.

### Old-name migration

New writes normalize `Reward/mean` → `Reward/total_per_step`, `Episode/return` → `Episode/return_mean`, `Episode/length_mean` or `Episode/length_steps` → `Episode/length_mean_steps`, and `Episode/duration_s` → `Episode/duration_mean_s`. The old Isaac-only tracking diagnostics moved under `Backend/IsaacLab/Tracking/` (and its worst-foot episode diagnostic under `Backend/IsaacLab/Episode/`). Historical event files are not rewritten. Old unversioned tracking curves used different reductions/units and must not be overlaid as if they were `physical_tracking_v1`.

### Evidence and pending acceptance

- Post-merge CPU/event suite: `/home/donquiheto/miniconda3/envs/env_isaaclab/bin/python -m pytest -q tests/tracking`; actual TensorBoard event values/steps are compared with JSONL and known input transition batches. Result: **279 passed, 13 skipped**.
- `test_warp_logging.py` is the bounded CUDA integration test and remained skipped; no Isaac Lab/Kit or GPU training was started. `git diff --check` and Python compile checks passed.
- The synthetic logger batches prove shared aggregation/writing, not backend acceptance. Real event/transition acceptance remains pending for Isaac PPO, Isaac SuperMimic, MuJoCo Warp PPO and MuJoCo Warp SuperMimic; no mock or CPU logger result is represented as a backend pass.
- Merge-validation rerun (2026-11-30, HEAD `0a7cbe6`, including both ticket 05/08 merges): checked prior results and active processes first; no reusable CPU test log or active tracking/Kit process was present. `env -u TRACKING_GPU_TESTS PYTHONPATH=. conda run -n env_isaaclab python -m pytest -q tests/tracking` → **286 passed, 14 skipped** (full output: `/tmp/opencode/training-semantics-merger-tracking-20261130.log`). The suite includes `test_public_task_metrics.py`, which writes TensorBoard events and JSONL through both logger implementations, reads the actual event files with `EventAccumulator`, and checks known synthetic transition values, tags, and `vector_steps` against emitted values and JSONL iteration/transition counters. Supplementary CPU validation `env -u TRACKING_GPU_TESTS -u TRACKING_ISAAC_TESTS PYTHONPATH=. conda run -n env_isaaclab python -m pytest -q tests/config tests/learning/test_disturbance_pulses.py tests/learning/test_physical_randomization.py tests/backends/test_cpu_public_tracking.py` → **90 passed** (full output: `/tmp/opencode/training-semantics-merger-supporting-20261130.log`). No GPU/Kit workload or real backend training was started. `git diff --check` passed before recording this evidence. These are CPU and synthetic-event checks only: they do not close the outstanding requirement to validate actual TensorBoard/JSONL events against raw transitions from Isaac PPO, Isaac SuperMimic, Warp PPO, and Warp SuperMimic.
- Merger regression rerun (2026-11-30, test tree at `2f267ce`, including subsequent integration changes): `env -u TRACKING_GPU_TESTS -u TRACKING_ISAAC_TESTS PYTHONPATH=. conda run -n env_isaaclab python -m pytest -q tests/tracking tests/learning/test_physical_randomization.py tests/learning/test_disturbance_pulses.py tests/backends/test_isaaclab_physical_randomization.py tests/backends/test_cpu_public_tracking.py tests/infrastructure/test_tensorboard_script.py tests/config/test_tracking_profile.py tests/config/test_training_route_retirement.py` → **344 passed, 15 skipped**. This covers noise/DR/disturbance, composition preflight, public metrics, TensorBoard/JSONL, and tracking regressions. `test_public_task_metrics.py` checks actual synthetic TensorBoard events against JSONL, common reductions, tags, cumulative `vector_steps`, `real_transitions`, and iteration values. GPU and Isaac acceptance flags were unset; this CPU regression did not start GPU/Kit or real training. A post-run process check found a separate active `cli.train --run-name issue10-final-isaac-ppo-initial` command; it was not started by or touched for this regression. These regression checks do not close the remaining four-combination real backend event acceptance: Isaac PPO, Isaac SuperMimic, Warp PPO, and Warp SuperMimic.
