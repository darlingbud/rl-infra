# Issue 10 — 真实入口综合验收记录

**状态：部分验收，不能关闭。** 仅 MuJoCo Warp PPO 的当前源码 bounded 初始训练、独立恢复、实际 TensorBoard/JSONL 指标对照和 checkpoint 参数变化已取得可复核文件证据。MuJoCo Warp SuperMimic 的两次 CLI 执行曾以 exit 0 完成，但服务器重启清除了其 `/tmp` 原始产物；当前 Isaac Lab PPO 在启动/构造阶段写出 `training_error.json`，没有训练结果或 checkpoint。正常完整回合、逐项随机化实际读回、四组合原始转移对照及跨后端同输入数值一致性尚未全部验证。

## 源码与环境

- 起始集成提交：`2f267ce92316f611fc65784c69c9e53b9c16b03f` (`integration/training-semantics`)。
- 最终已将最新本地集成 tip `082251d6772c7fe6d54f3e9e15f9d25627beb089` 合入；实现提交 `7d483bc4f26c59d0f77e922217f7aef104e7b1e6` 位于最终 merge commit `dbda857cba1500d3e60ad828068ce3f86032cdfe`。合入差异仅是 issues 05/08 的文档证据更新，不改变运行代码。
- 当前源码树指纹：`a5e8b29286e12c906baca25cf78b2054f08d47cec806797ddc74a6a31a429be6`，覆盖 534 个已跟踪代码、配置、测试与指定资产文件；生成算法及逐文件哈希见 [source manifest](issue10-source-manifest.json)。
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
- shell 报告 exit 0，但 run directory 只有 `resolved_config.yaml`、资产缓存和 `training_error.json`；后者内容为 `"'slice' object is not iterable"`。没有 `training_result.json`、checkpoint、`runtime_contract.json`、metrics JSONL 或 TensorBoard event。因此 exit 0 不计为训练通过，也没有独立恢复。完整命令/错误/配置文件哈希见 [Isaac PPO failure artifact manifest](issue10-isaac-ppo-failure-artifact-manifest.json)。
- `/usr/bin/time` 记录 elapsed 6m55.12s、max RSS 4,257,980 kB、无 swap。日志另有 Isaac USD visual prim unresolved-reference warnings；没有证据表明它们是该 TypeError 的原因。
- 因当前没有 traceback/窄到具体源位置的证据，未改 Isaac 环境/重置语义，也未用第二次昂贵 Isaac 启动猜测修复。Isaac PPO 和 SuperMimic 均保持未验收。

## Acceptance blocker 与最小修复

初次 Warp PPO CLI 在 PPO update 退出 1：`expected Tensor as element 0 in argument 0, but got dict`。Warp runner 把嵌套 `public_metrics` 放在 transition 中交给 learner；PPO rollout 对每个字段做 `torch.stack`。SuperMimic 随后同样因 replay 对嵌套 dict 调用 `.new_empty` 而失败。两者均为日志 metadata 混入学习数据契约，不是资源失败。

最小修复在 `Learner.observe_real_transition` 进入 PPO/World Model 路径前排除 `public_metrics`；后端 `TransitionLogger` 仍在同一真实 transition 上先记录公共日志。未改变奖励、终止、采样或优化语义。新增 parameterized CPU regression 覆盖 PPO 与 SuperMimic。

验证：新 regression 2 passed；`env CUDA_VISIBLE_DEVICES='' TRACKING_GPU_TESTS=0 TRACKING_ISAAC_TESTS=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. /home/donquiheto/miniconda3/envs/env_isaaclab/bin/python -m pytest -q tests/tracking/test_go2_shared.py tests/tracking/test_go2_lifecycle_checkpoint.py tests/tracking/test_randomization_logs.py` 为 **53 passed**。最终源码 Warp PPO CLI 及独立恢复在修复后的代码上重新执行成功。

## 尚未验收

- Isaac PPO 和 SuperMimic 的真实入口更新/独立恢复及 Isaac PhysX 随机化读回。
- 四组合中每项受支持随机化的真实 CLI 生效/readback 对照；本记录中的有效 Warp PPO 配置关闭了随机化。
- 所有组合的正常完整回合、提前失败、RSI score 和 bins 的原始证据。当前可复核 Warp PPO 两步运行没有 episode 结束。
- 每组合实际 TensorBoard 与 JSONL 的原始转移、完成回合及随机化 readback 逐项对照。
- 同输入跨后端奖励分项、硬终止和 RSI 评分的数值对照；不能以 CPU/mock 测试替代。

逐项未验收不降低标准，也不把旧指纹证据或 server restart 后不可读的 `/tmp` 产物计作通过。
