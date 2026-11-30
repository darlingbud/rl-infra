# 人工检查交接（2026-11-30）

Status: ready-for-human

用户要求提前结束自动实施/验收。代码已基本实现，整体验收仍为 PARTIAL，不能宣称 spec 全部完成。未 push，未创建 PR。

## 检查基线

集成分支 integration/training-semantics，功能源码基线 b032022（之后7059b4c、b032022为证据文档提交，最新交接提交也仅含文档）。以 git diff f1902b3...integration/training-semantics 检查本次整体变更。

## 已实现

- 共同奖励输入契约、真实/预测能力检查；明确物理量来源，缺能力拒绝。
- Warp 预测运动学消费传入状态；两后端共享原 Isaac 软生存权重。
- 共同可用时域 RSI 评分、分桶更新与回合重置规则。
- 物理参数随机化、actor-only 噪声、扰动脉冲及材料映射/逐项拒绝。
- 公共任务与随机化指标定义、聚合、TensorBoard/JSONL 接线。
- v2 检查点契约及新回合恢复；旧 v1 明确拒绝。
- 已修复 Isaac actuator slice、随机化 reset 配置读取、Warp 零名义惯量/质量指标及 learner 嵌套日志元数据错误。

## 已有验证与边界

四组合已有真实更新和独立恢复证据；不同证据使用不同源码指纹，应按各记录核对。CPU 集中回归最近为318 passed/16 skipped，后续 reset 定向62 passed/1 skipped，跳过不算真实通过。12次训练 TensorBoard 与 JSONL 聚合一致。参见 evidence/issue10-a48-continuation.json、issue10-a48-isaac-event-check.json 及 issue10-real-acceptance.md。

## 优先人工检查

1. PhysX 惯量原断言仍失败：逐分量相除对近零非对角元素敏感的可能性已分析，但没有原始张量证明。先保存完整 setter/readback，再核对整体张量、迹/主惯量与未选环境隔离；不能直接放宽容差。见 evidence/physx-inertia-readback-diagnosis.md。
2. 全部支持随机化项在四组合上的真实施加、读回、噪声和脉冲时序覆盖未闭环；材料仅有 Warp 受控依据，不能宣称 PhysX/Warp物理等效。
3. 正常/提前失败回合、RSI逐回合与相同状态跨后端对照尚未形成最终审核证据。
4. 最新 trace 草稿报告四组合各32条转移及部分对照通过，但未完成最终检查，不计入集成版本验收。

## 未合并草稿（保留，不作为已交付功能）

工作树：/home/donquiheto/.t3/worktrees/rl-infra/t3-f61c7fc8-61b0f0416b3887e1，分支 t3/f61c7fc8，基线3cb37f9。包含 opt-in trace/replay 工具、CLI接线、适配器诊断与测试，尚未提交、审核或合并。已备份 tracked patch 和 untracked archive 至 outputs/training-semantics-handoff/。原工作树保留供人工选择，不删除或自动合入。

## 后续操作

从 spec.md、reviews/01-integration-review.md 与 issues/10-real-acceptance.md 开始。票据01–09的实现已集成，但部分验收项仍开放；10未完成。停止自动推进，不新开子任务、不继续运行验收。为保留人工检查材料，本次不清理仍有证据或未合并提交的工作树。
