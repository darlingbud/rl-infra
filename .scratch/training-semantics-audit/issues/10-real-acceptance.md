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
- Warp SuperMimic 初始及独立 restore 进程此前均 exit 0；初始输出包含 4 transitions、1 个提前失败 episode、world/actor/critic loss 以及 imagined survival 诊断。两次原始运行目录在 server restart 时随 `/tmp` 丢失；当前缺少其 events、JSONL、checkpoint、RSI bins 与精确 update counters，所以不将其提升为可复核通过，也未重跑。
- Isaac Lab 首次运行的 shell daemon 在 server restart 时被停止，日志及 `/tmp` 产物均不存在，不能据此报 exit/signal。持久化目录中的单次串行 PPO 尝试虽然 shell exit 0，但留下 `training_error.json`：`'slice' object is not iterable`，且没有 result/checkpoint/events/JSONL；max RSS 约 4.1 GiB、耗时 6m55s。未把 exit 0 计为通过，也未重跑 Isaac 或启动 Isaac SuperMimic。
- 其余验收保持开放：所有组合正常完整回合、四组合 durable RSI/raw-event 对照、每项支持随机化在真实 CLI 中的 readback，以及跨后端同输入奖励/硬终止/RSI 数值对照。Warp PPO 当前有效 runs 未启用随机化，且 2-step 预算没有结束 episode。
