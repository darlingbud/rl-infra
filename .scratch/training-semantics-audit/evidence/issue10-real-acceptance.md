# Issue 10 — 真实入口综合验收记录

**状态：部分验收，不能关闭。** MuJoCo Warp PPO 已有当前源码初始训练与独立恢复证据；本轮又补齐 MuJoCo Warp SuperMimic 的当前源码 bounded 初始训练、独立 v2 restore、参数更新和 TensorBoard/JSONL 对照。Warp SuperMimic 真实 CLI 报告 episode/RSI 与随机化聚合指标，但 mass/inertia 均值超出配置范围，且没有逐 episode/逐 transition 原始记录。Isaac Lab PPO 启动失败并在无进度后被有界 SIGINT 退出。四组合正常完整回合、逐项随机化、原始记录对照及跨后端同输入数值一致性仍未全部验证。

## 源码与环境

- 起始集成提交：`2f267ce92316f611fc65784c69c9e53b9c16b03f` (`integration/training-semantics`)。
- 最终已将最新本地集成 tip `082251d6772c7fe6d54f3e9e15f9d25627beb089` 合入；实现提交 `7d483bc4f26c59d0f77e922217f7aef104e7b1e6` 位于最终 merge commit `dbda857cba1500d3e60ad828068ce3f86032cdfe`。合入差异仅是 issues 05/08 的文档证据更新，不改变运行代码。
- 当前源码树指纹：`54ddee0052020a2206e97ac4bf061c07cd072d170bdb9e45a750c81cbda34832`，覆盖 537 个代码、配置、测试与指定资产文件（含本轮 Go2 ballet motion bundle）；生成算法及逐文件哈希见 [source manifest](issue10-source-manifest.json)。
- 环境：Python 3.11.15、PyTorch 2.7.0+cu128、Isaac Lab 0.47.2、MuJoCo 3.11.0、MuJoCo Warp 3.11.0、Warp 1.16.0；NVIDIA GeForce RTX 4060 Laptop GPU，8 GiB 显存。
- 服务器重启后采样到 RAM 31 GiB 总量、27 GiB 可用、无 swap；GPU 仅有桌面 Xorg 进程（96 MiB 显存）。该资源快照不覆盖先前运行期间。
- `.scratch/composable-training/acceptance` 的旧四组合运行使用 Git `96fe274` 和源码指纹 `d34f7320…`，早于本轮任务语义/随机化日志/恢复语义集成；不作为本票通过证据。

## 有效的当前源码 Warp PPO 证据

训练文件保存在忽略目录 `/home/donquiheto/work/rl-infra/runs/issue10-real-acceptance-20261130/`，不纳入提交。

1. 初始进程（`ppo_go2_shared_warp`，2 env × 2 steps，1 iteration，单 epoch/mini-batch，hidden dims `[32,32]`，无随机化）exit 0：4 个真实 transitions，PPO actor/critic updates 为 1/1；生成 checkpoint 和 actor export。episode 完成数为 0。
2. 独立 CLI 进程以 `resume_mode=full` 从该 checkpoint 恢复，exit 0：累计 8 个真实 transitions，actor/critic updates 为 2/2；生成 iteration 2 checkpoint。
3. 对两进程实际 event files 使用 TensorBoard `EventAccumulator` 读取 154 个 scalar tags，并与每个 run 的 JSONL 行比较。`Train/real_vector_steps`、`Train/real_transitions`、`Reward/total_per_step`、`Loss/actor`、`Loss/value` 均匹配；event 横轴分别为 vector_steps 2 和 4，JSONL 分别记录 iteration 1/2、4/8 transitions。
4. 比较初始与独立恢复 checkpoint 的 trainable tensor：actor 9/9、critic 9/9 均发生变化。详情见 [Warp PPO event/JSONL 检查](issue10-warp-ppo-event-check.json)；命令日志及 checkpoint 保存在上述 runs 目录。
5. 精确 CLI 命令及参数保存在 `logs/final-warp-ppo-initial.log`、`logs/final-warp-ppo-resume.log`；resolved config、event、JSONL、checkpoint 路径及 SHA-256 见 [artifact manifest](issue10-warp-ppo-artifact-manifest.json)。

这两个两步运行没有结束 episode，也未启用随机化；因此不能用于 RSI、正常完整回合或随机化生效结论。Logger 输出的是转移聚合，并未保留可逐转移复核的原始 transition 流。

## Warp SuperMimic — 曾完成但原始产物已丢失

修复嵌套 logging metadata 后，初始 `supermimic_go2_warp` CLI（2 env × 2 steps，world window/batch 1/2，imagination horizon/batch 2/2）及独立 full-restore 进程均曾返回 exit 0。初始控制台记录：4 transitions、`Episode/completed_count=1`、`Termination/failure_episode_fraction=1`、`WorldModel/loss=0.7076411`、actor loss `0.0415224`、critic loss `0.1311124`、imagined final survival `0.8918183`。恢复后控制台记录 iteration 2、累计 8 transitions、world model loss `0.4591796`、actor loss `-0.3224492`、critic loss `0.0245689`。

这些文件位于 `/tmp/opencode/training-semantics-audit/issue10-20261130/`，在 server restart 后目录消失。由于当前无法读取其 checkpoint、JSONL、TensorBoard events、RSI score/bins 或精确 update counters，这段执行记录不提升为可独立复核的本票验收通过；没有重跑该组合。

## Isaac PPO — 运行失败，未形成训练证据

- 公开 CLI 命令见 `/home/donquiheto/work/rl-infra/runs/issue10-real-acceptance-20261130/logs/final-isaac-ppo-initial.log`；参数为 `ppo_go2_shared`、2 env × 2 steps、1 iteration、1 epoch/mini-batch、hidden dims `[32,32]`、无随机化。
- shell 报告 exit 0，但 run directory 只有 `resolved_config.yaml`、资产缓存和 `training_error.json`；后者内容为 `"'slice' object is not iterable"`。没有 `training_result.json`、checkpoint、`runtime_contract.json`、metrics JSONL 或 TensorBoard event。因此 exit 0 不计为训练通过，也没有独立恢复。
- `/usr/bin/time` 记录 elapsed 6m55.12s、max RSS 4,257,980 kB、无 swap。PID 9226 在约 6m30s 仍 CPU-active，但日志与 run artifacts 约 6m49s 无更新；保存状态后只对该 acceptance PID 发送 SIGINT，进程即时退出。日志另有 Isaac USD visual prim unresolved-reference warnings；没有证据表明它们是该 TypeError 的原因。
- 因当前没有 traceback/窄到具体源位置的证据，未改 Isaac 环境/重置语义，也未再次启动 Isaac。Isaac PPO 和 SuperMimic 均保持未验收。该运行的持久文件哈希与 Warp SuperMimic 文件见 [continuation artifact manifest](issue10-warp-supermimic-artifact-manifest.json)。

## Acceptance blocker 与最小修复

初次 Warp PPO CLI 在 PPO update 退出 1：`expected Tensor as element 0 in argument 0, but got dict`。Warp runner 把嵌套 `public_metrics` 放在 transition 中交给 learner；PPO rollout 对每个字段做 `torch.stack`。SuperMimic 随后同样因 replay 对嵌套 dict 调用 `.new_empty` 而失败。两者均为日志 metadata 混入学习数据契约，不是资源失败。

最小修复在 `Learner.observe_real_transition` 进入 PPO/World Model 路径前排除 `public_metrics`；后端 `TransitionLogger` 仍在同一真实 transition 上先记录公共日志。未改变奖励、终止、采样或优化语义。新增 parameterized CPU regression 覆盖 PPO 与 SuperMimic。

验证：新 regression 2 passed；`tests/tracking/test_go2_shared.py` 为 **45 passed**。此前 `env CUDA_VISIBLE_DEVICES='' TRACKING_GPU_TESTS=0 TRACKING_ISAAC_TESTS=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. /home/donquiheto/miniconda3/envs/env_isaaclab/bin/python -m pytest -q tests/tracking/test_go2_shared.py tests/tracking/test_go2_lifecycle_checkpoint.py tests/tracking/test_randomization_logs.py` 为 **53 passed**。本轮合并后的完整聚焦回归结果在本记录末尾更新。

## 尚未验收

- Isaac PPO 和 SuperMimic 的真实入口更新/独立恢复及 Isaac PhysX 随机化读回。
- 四组合中每项受支持随机化的真实 CLI 生效/readback 对照；Warp SuperMimic 随机化运行发现 mass/inertia 比例聚合异常，不能作为该项通过证据。
- 所有组合正常完整回合、提前失败、RSI score 和 bins 的逐 episode 原始证据。Warp PPO stand attempt 只有提前失败；Warp SuperMimic 有 truncation 计数但仅留聚合行。
- 每组合实际 TensorBoard 与 JSONL 的原始转移、完成回合及随机化 readback 逐项对照。
- 同输入跨后端奖励分项、硬终止和 RSI 评分的数值对照；不能以 CPU/mock 测试替代。

逐项未验收不降低标准，也不把旧指纹证据或 server restart 后不可读的 `/tmp` 产物计作通过。

## 2026-11-30 续验：Warp SuperMimic 与回合/随机化日志

- 在已合并源码上，经公开 `cli.train` 入口执行 Warp SuperMimic：`2 env × 500 vector steps`，one-shot `go2_ballet_1125` manifest motion，开启 mass/inertia、base-local CoM、PD-gain 随机化；显式缩小模型窗口/批次以形成 bounded 验收。初始进程 exit 0：1000 real transitions、world/actor/critic updates `499/499/499`、episode completed `239`，failure/truncation fraction `0.9958/0.00418`，RSI episode similarity 和 probability bins 已记录。
- 独立 `resume_mode=full` CLI 进程从初始 `checkpoint_1.pt` 恢复；checkpoint 为 `go2-shared-v2` / `go2_reference_tracking_v1`。累计 2000 transitions、world/actor/critic updates `999/999/999`；初始与恢复 checkpoint 的 actor/critic/world trainable 参数张量分别 `6/6`、`6/6`、`10/10` 改变。恢复后 vector_steps 轴为 1000。
- 两个 run 各有 183 TensorBoard scalar tags，分别在 steps 500/1000；`EventAccumulator` 对照 JSONL 的采样计数、episode/termination、RSI score/bins、随机化、reward 与 losses。JSONL 只保存每 iteration 聚合（每 run 一行），没有逐 transition/episode trace。
- 读回 metric：CoM x 均值 `-0.000100/0.000182 m`，stiffness `1.000007/1.000528`，damping `0.999890/0.999615`；但 mass/inertia scale 均值 `0.764651/0.764553`，与配置 `[0.98,1.02]` 不符。前者只证明指标可读并与 events/JSONL 一致，不证明全部逐样本满足范围；mass/inertia 明确未通过，需另查。
- 额外 PPO stand bounded run（2 env × 500 steps，无随机化、actor noise std 0.001）有 1000 transitions 与 actor/critic update `1/1`，但 40 个 ended episodes 全部为 failure，未观察到正常回合。
- 可复核细节见 [SuperMimic event/JSONL comparison](issue10-warp-supermimic-event-check.json)、[SuperMimic/PPO/Isaac artifact hashes](issue10-warp-supermimic-artifact-manifest.json)、[machine-readable summary](issue10-real-acceptance.json)。
- 尚缺：四组合完整正常 episode 与逐 episode 记录；四组合实际 events/raw transition 对照；Isaac Lab PPO/SuperMimic 更新和恢复；randomization 全项 readback 与异常 mass/inertia 解释；跨后端任务数值 parity。保持 issue open。
- 合并后的本地回归：`env -u TRACKING_GPU_TESTS -u TRACKING_ISAAC_TESTS CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. <env_isaaclab>/bin/python -m pytest -q tests/tracking tests/learning/test_physical_randomization.py tests/learning/test_material_randomization.py tests/learning/test_disturbance_pulses.py tests/backends/test_cpu_public_tracking.py` — **315 passed, 14 skipped**。GPU/Isaac-gated tests未在本次 CPU 回归中运行；真实 Warp CLI 证据如上单独记录。

## 2026-11-30 bounded continuation after latest integration merge

**Status remains partial, not accepted.** `3052344` is an ancestor of the starting worktree. The latest local integration tip `8aa9e78559adc010bd2931bab0e759dda7b60919` was merged as `832bfeb894ed6ade4c45514eb94b0492e3483f66`. The merge includes the shared randomization-metric projection refactor; its code paths overlap the Isaac/Warp DR adapters, so I reran randomized SuperMimic initial/restore and a 500-step Warp randomized run on the merged source. The new source fingerprint is `0d94eea7d8bbd0cf924afcb25b191e9a5ae8ba1518a929d0e78bf0d5a5c8fd01` ([manifest](issue10-a48-source-manifest.json)).

### Completion matrix

| Combination | Update + independent v2 restore | Normal full episode | Early failure / RSI | Randomization readback |
| --- | --- | --- | --- | --- |
| Warp PPO | Reused verified 4→8 transition run; actor/critic updates 1/1→2/2 | Not observed; current bounded 500-step stand attempt ended 40 episodes, all failures | Early failures; RSI is aggregate | No DR enabled |
| Warp SuperMimic | Reused long 1000→2000 run; current-source randomized short initial/restore 8→16 transitions, updates 4/4/4→8/8/8; current 500-step run 1000 transitions, 500/500/500 updates | Not independently established; current long aggregate has 239 ended episodes, 97.91% failure and 2.09% truncation, but no per-episode trace | Early failures and aggregate RSI score/bins | Current 500-step mass/inertia mean 0.999953; CoM x -0.000139 m, stiffness 1.000311, damping 0.999978. Historical ~0.765 is not reproduced |
| Isaac PPO | Reused valid 4-transition update; independent restore to 8, actor/critic 1/1→2/2 | Observed: two 500-step / 10s non-failure truncated episodes at exploration std 0.0001 | Separate standard-noise run: 18 early-failure episodes; aggregate RSI | No DR enabled |
| Isaac SuperMimic | 8→16 transitions; world/actor/critic updates 4/4/4→8/8/8; randomization-projection pair also restores independently | Not observed; 500-step run produced 308 episodes, all early failures | Early failures and aggregate RSI score/bins | Current randomized initial/restore mass/inertia, CoM and gains means lie in configured ranges; not all items enabled |

In all four combinations, independent restore continuity and algorithm update paths now have executable evidence. The remaining full-normal-episode requirement is not met across all four: only Isaac PPO observed normal time-limit completion; Warp SuperMimic’s truncations are aggregate-only and cannot be attributed episode-by-episode.

### Updated blocker fix and readback

The first randomized Isaac SuperMimic reset failed with `Key 'robot' not in 'Randomization'`: `DomainRandomization.reset()` read `c.robot.joint_names` while `c` referred to the randomization block. Commit `ba3c80407f42fc4974e089155195641920504e00` now obtains the joint count from `env.project_config.robot.joint_names`. A bounded public CLI randomized SuperMimic run and an independent full restore passed with real world and imagined actor/critic updates.

An opt-in PhysX readback test now exercises `env.reset()` and reaches its inertia-ratio check, but that existing assertion fails: maximum relative error `1.5596e-5` against `rtol=1e-5`. The tolerance was not widened; the failure is retained as open evidence in [JSON](issue10-a48-isaac-randomization-test-failure.json). The CPU-focused suite passes **318 passed, 16 skipped**; skipped opt-in simulator checks are not counted as passing.

The historical Warp mass/inertia average near `0.765` came from source hash `b94ea18` (the pre-`3052344` `go2.py` hash). Commit `3052344` excludes undefined ratios for zero-nominal/massless bodies; on current merged source a 500-step public CLI run reports both means as `0.999953`. This fixes the historical aggregate anomaly, but per-body raw readbacks were not retained, so it does not establish that every sample/item passed.

### Logging and remaining evidence

The current training TensorBoard event scalars match every corresponding `metrics.jsonl` aggregate value at `vector_steps` for the newly checked runs (rtol `1e-5`, atol `1e-6`); parallel Evaluation event tags are checked separately and excluded from the training JSONL comparison. There is still only one JSONL aggregate row per iteration—no raw per-transition or per-episode trace was captured. Same-state cross-backend reward, hard-termination and RSI parity also remain unmeasured. Randomization items beyond mass/inertia, CoM and gains, plus PPO randomization, remain open.

Machine-readable matrix and exact run counters: [continuation](issue10-a48-continuation.json). Training events/checkpoints: [event comparison](issue10-a48-isaac-event-check.json). Raw artifact hashes: [artifact manifest](issue10-a48-artifact-manifest.json). All runtime files are under `/home/donquiheto/work/rl-infra/runs/issue10-real-acceptance-20261130/`; they remain outside the repository.
