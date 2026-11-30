# 08: 公共任务与回合日志

**What to build:** 四组合输出同口径任务、回合和 RSI 指标，并能在实际 TensorBoard 事件中验证。

**Blocked by:** 02: 预测状态独立计算与共同软生存权重, 03: 共同回合与 RSI 全流程

**Status:** ready-for-agent

- [ ] 共同定义奖励分项/总值/百分比、跟踪误差、终止原因、完成回合数/长度/时长/回报、RSI 评分及分桶概率的名字、单位、分母与 reduction。
- [ ] 相同转移及回合序列得到相同公共聚合；没有完成回合时省略未定义均值，不输出伪造或过期数据。
- [ ] 复用共同写出流程，算法/后端专有诊断单独扩展；明确旧日志名称迁移。
- [ ] 读取四组合真实事件验证 tag、值和 vector_steps 横轴，并对照 JSONL 的 iteration/real_transitions 与原始数据。

实施授权：用户已调用 implement-spec 并指定 OpenCode 子智能体；按依赖图实施。真实训练仅限验收所需的独立 bounded 运行，不重启既有训练。
