# 10: 四组合真实入口综合验收

**What to build:** 提供完整四组合真实训练证据，确认共同配置实际生效。

**Blocked by:** 09: 随机化日志与恢复一致性

**Status:** ready-for-agent

- [ ] 经用户授权后，从公开训练入口完成四组合正常完整回合、提前失败、RSI 更新和每项支持随机化的生效验证。
- [ ] 实际采样计数增加，PPO actor/critic 更新；SuperMimic world 和想象策略更新；独立进程恢复后继续更新。
- [ ] 读取实际 TensorBoard 事件，与原始转移/回合及随机化证据对照公共指标及横轴。
- [ ] 同输入奖励、硬终止和 RSI 评分一致；物理参数与受控实验使用预先记录且有依据的容差，不要求跨引擎轨迹逐位一致。
- [x] 记录源码指纹、环境、命令、参数与可用原始证据；不可用/丢失证据明确标未验收，mock 和跳过不算真实后端通过。

实施授权：用户已调用 implement-spec 并指定 OpenCode 子智能体；按依赖图实施。真实训练仅限验收所需的独立 bounded 运行，不重启既有训练。

## Comments

- 2026-11-30：从 `integration/training-semantics` 起始提交 `2f267ce92316f611fc65784c69c9e53b9c16b03f`。旧 `.scratch/composable-training/acceptance` 指纹 `d34f7320…` 来自 `96fe274`，不覆盖本轮随机化日志/恢复语义，未作为本票证据。
- 实现提交 `7d483bc4f26c59d0f77e922217f7aef104e7b1e6` 已合入最新本地 integration tip `082251d6772c7fe6d54f3e9e15f9d25627beb089`，最终 HEAD 为 `dbda857cba1500d3e60ad828068ce3f86032cdfe`；该集成层只带来 issues 05/08 文档更新。
- 识别并修复 Warp CLI 的窄验收阻塞：嵌套 `public_metrics` 被传入 PPO rollout/SuperMimic replay，分别导致 `torch.stack` 收到 dict 和 replay `.new_empty` 错误。`Learner.observe_real_transition` 现在在算法路径前剔除该日志 metadata；logger 仍在 learner 接收前记录原 transition。没有更改训练语义。PPO/SuperMimic regression 2 passed；聚焦 suite 53 passed。
- 当前源码 Warp PPO：公开 CLI 2 env × 2 steps 初始进程 4 transitions、actor/critic updates 1/1；独立 full-restore 进程累计 8 transitions、updates 2/2。实际 event files 154 tags/run，5 个关键 tag 与 JSONL 数值匹配，steps 为 2/4；actor 与 critic checkpoint 各 9/9 trainable tensors 改变。原始结果与 SHA-256 清单见 [evidence](../evidence/issue10-real-acceptance.md)、[machine-readable summary](../evidence/issue10-real-acceptance.json)、[event comparison](../evidence/issue10-warp-ppo-event-check.json)。
- Warp SuperMimic 的前一对初始/独立 restore 进程此前均 exit 0；初始输出包含 4 transitions、1 个提前失败 episode、world/actor/critic loss 以及 imagined survival 诊断。那两次原始运行目录在 server restart 时随 `/tmp` 丢失；缺少其 events、JSONL、checkpoint、RSI bins 与精确 update counters，所以仍不将那次执行提升为可复核通过。2026-11-30 的新持久化 CLI 初始/restore 证据见下方。
- Isaac Lab 首次运行的 shell daemon 在 server restart 时被停止，日志及 `/tmp` 产物均不存在，不能据此报 exit/signal。当前持久化目录的串行 PPO 尝试留下 `training_error.json`：`'slice' object is not iterable`，且无 result/checkpoint/events/JSONL；进程在约 6m55s 后、日志约 6m49s 无更新时仍活跃。记录状态后仅向该 acceptance PID 发送 SIGINT，进程正常退出；未把 wrapper 的 exit 0 计为通过，也未重启 Isaac。
- 其余验收保持开放：四组合正常完整回合、四组合 durable RSI/raw-event 对照、每项支持随机化在真实 CLI 中的 readback，以及跨后端同输入奖励/硬终止/RSI 数值对照。Warp PPO 的既有 2-step runs 未启用随机化且没有 episode 结束；后续 SuperMimic 续验见下。
- 2026-11-30 续验（合入 `integration/training-semantics` `082251d6772c7fe6d54f3e9e15f9d25627beb089` 后）：
  - 当前源码 Warp SuperMimic 公开 CLI：2 env × 500 vector steps，1000 real transitions，初始 v2 checkpoint 中 world/actor/critic 更新数为 499/499/499。独立 full-restore 进程继续到 2000 cumulative real transitions、更新数 999/999/999；actor/critic/world trainable 参数张量分别 6/6、6/6、10/10 改变。checkpoint `format=go2-shared-v2`、task semantics `go2_reference_tracking_v1`。每次真实事件文件 183 scalar tags；event 与 JSONL 的 vector step、transition、episode、RSI、随机化、loss 数值匹配，横轴为 500/1000。
  - SuperMimic 初始/恢复分别记录 239/183 个结束 episode，failure fraction 0.9958/0.9891，truncation fraction 0.00418/0.01093；RSI episode similarity 与 89 个 sampling probability bins 均输出。另一个 2 env × 500-step Warp PPO stand attempt 记录 40 个结束 episode，全部为提前失败。聚合日志无法恢复每个 episode 的原始逐步序列；不能声称四组合的正常完整回合已逐 episode 复核。
  - SuperMimic 真实 CLI 开启了 mass/inertia、CoM、PD-gain 随机化；TensorBoard/JSONL 均有读回指标。CoM 与 gain 均值可读取，但质量/惯量比例均值约 0.7646，超出配置 `[0.98, 1.02]`，故 mass/inertia 不计通过，需另行调查；未为通过而改动随机化或训练语义。逐参数原始值未保留。
  - 运行结果、事件对照与哈希见 [continuation evidence](../evidence/issue10-real-acceptance.md)、[machine-readable summary](../evidence/issue10-real-acceptance.json)、[Warp SuperMimic event check](../evidence/issue10-warp-supermimic-event-check.json)、[artifact manifest](../evidence/issue10-warp-supermimic-artifact-manifest.json)。训练产物均在忽略的 `runs/issue10-real-acceptance-20261130/`。
- 尚未验收：Isaac PPO/SuperMimic 初始训练与独立恢复；四组合逐项随机化生效与一致读回；所有组合正常完整 episode、逐 transition/episode 原始记录对照、RSI 跨后端一致性；同输入奖励/硬终止/RSI 数值 parity；质量/惯量异常均值的根因。
- 合并后 CPU 聚焦回归：`env -u TRACKING_GPU_TESTS -u TRACKING_ISAAC_TESTS CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. <env_isaaclab>/bin/python -m pytest -q tests/tracking tests/learning/test_physical_randomization.py tests/learning/test_material_randomization.py tests/learning/test_disturbance_pulses.py tests/backends/test_cpu_public_tracking.py` — **315 passed, 14 skipped**。跳过项是 opt-in GPU/Isaac acceptance，不作为真实后端通过。
- 2026-11-30 merger integration：干净 fast-forward 将 `b94ea18b83715f607d566990a7e42b4e5205d106` 合入 `integration/training-semantics`；该提交包含 learner nested `public_metrics` metadata 修复 `7d483bc4f26c59d0f77e922217f7aef104e7b1e6`。CPU 聚焦 learner/checkpoint/metrics tests（`test_go2_shared.py`、`test_go2_evaluation.py`、`test_go2_lifecycle_checkpoint.py`、`test_checkpoint_contract.py`、`test_go2_logging.py`、`test_public_task_metrics.py`、`test_randomization_logs.py`）结果 **79 passed**；`git diff --check 082251d6772c7fe6d54f3e9e15f9d25627beb089..b94ea18b83715f607d566990a7e42b4e5205d106` 通过。未运行模拟器或训练 workload。验收状态继续为 **PARTIAL，非 accepted**：Isaac `'slice' object is not iterable` 和 Warp mass/inertia 约 `0.765`（配置 `[0.98, 1.02]`）仍未解决。
- 2026-11-30 follow-up：后续 integration 已合入 `30523440c35c7ad9a99e23f3e52c84622b1becd6`，新增 Isaac actuator-slice CPU regression，并让 Warp mass/inertia metrics 排除零名义值。随本次共享 projection 的 CPU 回归为 **318 passed, 16 skipped**，包括 Isaac slice 回归。旧 Isaac CLI slice 报错与 Warp 指标异常因此有对应代码修复，但本次没有启动真实 Isaac/Warp simulator、Kit、GPU 或训练 workload；Isaac 新后端投影断言和 Warp `[0.98,1.02]` 读回验收均未执行。保留历史观测，不将代码修复当作真实后端验收；本票和相关真实接受标准继续为 **PARTIAL，非 accepted**。
- 2026-11-30 merger integration：确认 `30523440c35c7ad9a99e23f3e52c84622b1becd6`（Isaac actuator slice 与 Warp undefined ratios 修复）和 merge `c54557fc8474561535302fe409c7acc573f2f16b` 均存在；`c54557f` 的父提交为 `3052344` 与原 integration tip `e1b86f6939d8f6a54767517786381a21cbf97711`。在干净 `integration/training-semantics` 上 fast-forward 到 `c54557f`，未改写或删除 review 文档。CPU 检查：`env -u TRACKING_GPU_TESTS -u TRACKING_ISAAC_TESTS CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. /home/donquiheto/miniconda3/envs/env_isaaclab/bin/python -m pytest -q tests/backends/test_isaaclab_physical_randomization.py tests/tracking tests/learning/test_physical_randomization.py tests/learning/test_material_randomization.py tests/learning/test_disturbance_pulses.py tests/backends/test_cpu_public_tracking.py` — **316 passed, 16 skipped**；`git diff --check e1b86f6939d8f6a54767517786381a21cbf97711..c54557fc8474561535302fe409c7acc573f2f16b` 通过。Slice regression 覆盖完整与步进 slice。代码分别按 nominal mass `> 0` 与 nominal inertia sum `> 0` 建 mask，未定义比例不会由分母 clamp 产生伪零值。GPU/Kit acceptance 未运行，故真实质量/惯量读回及 Isaac acceptance 仍待验；本 issue 继续 **PARTIAL，非 accepted**。
