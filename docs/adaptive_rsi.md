# 逐帧 ZEST 风格 RSI

配置：`configs/learning/rsi/default.yaml`，Hydra 组合为顶层 `rsi`。
实验通过 `/learning/rsi@rsi: default` 引用，覆盖示例：`rsi.alpha=0.005`。
每帧一个 bin，保留短动作的阶段分辨率；不采用 ZEST 的 4 秒时间分箱。
当前环境每次训练加载一条轨迹，B 为该轨迹的有效帧数，不跨动作库采样。

- `alpha: 0.005`
- `base_temperature: 1.0`，实际温度 `tau = 1 / log(1+B)`。
- `uniform_floor_weight: 0.15`，固定均匀混合，不是归一化前的基础权重。
- `start_mode: adaptive`；也支持 `first`、`random`。

每个控制步以正权重跟踪奖励之和除以其理论最大值，得到 [0,1] 相似度。
排除存活、接触和正则化项；消去 dt。按 reward.terms 顺序选择 tracking=true 且 weight>0 的项，当前默认六项跟踪核（不含足端姿态）。Critic 使用同一选择结果，但输入原始核值，不乘权重或 dt。
默认六项均标记 tracking=true；不支持历史 Mimic/legacy 奖励分支。
对实际执行的 episode 步求平均（含终止步），得到 s。
正常结束、超时和失败结束均反馈 `1-s`，不额外混入二值失败标记。

统计归属于 episode 的**起始帧**。同一控制步结束且起帧相同的 episode
先平均，再做一次 `f = (1-alpha)*f + alpha*mean(1-s)`。
未访问帧保持原值；初始 f=0，因此初始采样均匀。
alpha 的时间尺度是该帧被更新的批次，不是仿真控制步数。

最终 `p = 0.85*softmax(f/tau) + 0.15/B`。每帧概率不低于 `0.15/B`。
不使用旧版邻帧平滑核或失败计数直接归一化。

日志包括 `Sampling/episode_similarity`、`Sampling/temperature`、
`Sampling/normalized_entropy` 和逐帧采样概率。

只支持顶层 rsi；motion.rsi、motion.start_mode 和旧 adaptive_* 字段已删除，旧配置明确拒绝。
跟踪项由 reward.terms 中 tracking=true 且 weight>0 的标记决定，不再维护名称白名单。
采样 EMA 写入 PPO 检查点的 infos.rsi_state，包含有效帧数与 frame-rsi-v1 格式标记。
full 恢复要求 RSI 状态存在、帧数一致、数值有限且位于 [0,1]；恢复后按保存的概率重新选帧。
不恢复物理现场或随机数发生器，因此不是逐步确定性重放。
