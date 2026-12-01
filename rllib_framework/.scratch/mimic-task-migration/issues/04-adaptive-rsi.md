# 04: 根据 episode 表现自适应 RSI

**What to build:** 将 episode 跟踪表现反馈给统一桶池，并可保存恢复采样课程。

**Blocked by:** 03

Status: ready-for-agent

- [ ] 启用 adaptive 与 uniform 模式，精简字段使用 bin_frames、ema_alpha、base_temperature、uniform_mix。
- [ ] 默认桶长 5、EMA 0.005、基础温度 1、均匀混合 0.15；初始难度内部固定 0。
- [ ] 实际温度沿用基础温度除以 log(1+桶数)，采样为难度 softmax 与均匀桶混合。
- [ ] episode 得分按起点可用完整步数归一化，取剩余轨迹与时长上限之小；提前失败缺失步不获分。
- [ ] 难度为 1 减得分，仅更新起点桶；同批同桶先平均再 EMA，未访问桶不变。
- [ ] 独立保存恢复难度、随机状态和兼容信息；轨迹内容、顺序或分桶不兼容时拒绝恢复。
- [ ] 验证尾桶概率、难度更新、提前失败评分及恢复后采样序列一致性；不要求完整 RLlib checkpoint 接入。
