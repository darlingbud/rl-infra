# 05: 短程仿真验收与对照配置

**What to build:** 提供梯度开关两组可复现实验配置，运行短程仿真机制验收并发布估计准确度与训练状态证据，为后续完整训练对比提供入口。

**Blocked by:** 04：联合训练保存与恢复。

**Status:** claimed

- [ ] 两组实验除策略梯度开关外保持相同配置，记录动作数据、初始化、随机种子、后端、默认参数与实际运行命令。
- [ ] 完成真实采样、监督和策略参数更新、输入调度阶段验证、保存与独立进程恢复后的继续更新；运行长度足以展示监督损失趋势。
- [ ] 评估采用全预测输入并覆盖完整动作回合，预测和真值仅在动作起点对齐，不在途中重新对齐。
- [ ] 主要报告累计 XY 位移相对真实仿真位移的全过程 RMSE，补充终点误差与明确统计口径的误差分位数；速度误差和闭环动作表现作诊断。
- [ ] 记录实际回合长度、提前终止及有效样本范围，避免将短回合的低累计误差误读为精度提升；不强制两组共用固定测试轨迹。
- [ ] 发布短程验收结果及未通过项，不将损失下降或短程结果宣称为优于规则里程计，不预设厘米级合格线。
- [ ] 不启动未经安排的长程训练或真机部署；若依赖或设备缺失，明确标记未验收并记录复现所需条件。

## Partial evidence

Claimed at required base 163d9ef; integration tip merged (already up to date). Paired 20-iteration Warp training and separate-process restore executed; configurations differ only in gradient switch. See ../evidence/05/report.md, scripts, resolved configs and result JSONs. Durable artifacts: /home/donquiheto/work/rl-infra/runs/issue05/. 59 focused tests passed. Full-motion independent evaluation, episode scope and loss trend evidence remain unfinished; no acceptance boxes resolved and no accuracy claim.
