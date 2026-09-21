# 可配置分箱的 ZEST 风格 RSI

配置：`configs/learning/rsi/default.yaml`，Hydra 组合为顶层 `rsi`。
实验通过 `/learning/rsi@rsi: default` 引用，覆盖示例：`rsi.alpha=0.005`。
`rsi.bin_length` 是每个 bin 的帧数（正整数），默认5=0.1秒（50Hz），不再是逐帧。
50Hz 下5帧=0.1秒、25帧=0.5秒、50帧=1秒、200帧=4秒；不自动采用论文的4秒分箱。
当前环境每次训练加载一条轨迹，B=ceil(有效帧数/bin_length)，不跨动作库采样。
抽中bin后，在其中有效帧内均匀选帧；末bin不足长度不补帧、不越界。
长度超过整段轨迹时只有一个bin，退化为整段均匀选帧。
改默认值后，用其他 bin_length 训练的检查点做完整恢复必须显式传回相同值，否则布局校验失败。
仅adaptive模式使用bin；random仍对全部帧均匀采样，first仍选择第0帧。
覆盖示例：`rsi.bin_length=25 rsi.alpha=0.005`。

- `bin_length: 5`（默认），帧数，不是秒；50Hz 下 5 帧 = 0.1 s。
- `initial_failure: 0.0`，所有bin失败程度EMA的初值，必须为[0,1]有限数。
  它不是成功相似度或wrench强度；启用wrench时，f=0对应S=1、辅助为0。
  所有bin初值相同，所以任意合法初值都保持初始bin概率均匀。
  完整恢复使用检查点中的EMA，不用初值覆盖；辅助机制见[assistive_wrench.md](assistive_wrench.md)。
- `alpha: 0.005`，同一bin历次难度统计的EMA系数，不做相邻bin平滑。
- `base_temperature: 1.0`，实际温度 `tau = 1 / log(1+B)`。
- `uniform_floor_weight: 0.15`，固定均匀混合，不是归一化前的基础权重。
- `start_mode: adaptive`；也支持 `first`、`random`。

每个控制步以正权重跟踪奖励之和除以其理论最大值，得到 [0,1] 相似度。
排除存活、接触和正则化项；消去 dt。按 reward.terms 顺序选择 tracking=true 且 weight>0 的项，数量随配置变化。Critic 使用同一选择结果，但输入原始核值，不乘权重或 dt。
累计实际执行步的相似度（含终止步），除以本次没有失败时可执行的步数，得到 s。
提前失败缺失的步数相当于零分，不再除以实际存活步数。

- 循环轨迹且不在轨迹末帧终止：使用 episode 最大控制步数，不使用单个动作周期长度。
- 首批启动计时错开：扣除初始计时偏移；正常提前超时不因此被算作失败。
  分母为 `实际已执行步数 + max(最大episode步数 - 当前episode计时, 0)`。
- 非循环或启用轨迹末帧终止：再与起始帧到末帧所需控制步数取较小值；至少为1。
- 例：计划500步，执行100步、平均跟踪0.9后失败，s=90/500=0.18。
  若首批计时偏移400步，原本只允许100步，正常走完则s=90/100=0.9。

正常结束、超时和失败结束均反馈 `1-s`，不额外混入二值失败标记。
长度归一化不改变跟踪项选择、EMA和概率公式。

统计归属于 episode 的**起始帧所属bin**（start_frame // bin_length）。同一控制步结束且属于同bin的 episode
先平均，再做一次 `f = (1-alpha)*f + alpha*mean(1-s)`。
未访问bin保持原值；初始f由initial_failure指定（默认0），初始bin概率均匀。
alpha 的时间尺度是该bin被更新的批次，不是仿真控制步数。

最终 `p = 0.85*softmax(f/tau) + 0.15/B`。每bin概率不低于 `0.15/B`。
bin内每帧概率为该bin概率/有效帧数，因此较短末bin的单帧概率可能较高。
不使用旧版邻帧平滑核或失败计数直接归一化。

日志包括 `Sampling/episode_similarity`、`Sampling/temperature`、
`Sampling/normalized_entropy` 和逐bin采样概率（probability_bin_索引）。

只支持顶层 rsi；motion.rsi、motion.start_mode 和旧 adaptive_* 字段已删除，旧配置明确拒绝。
跟踪项由 reward.terms 中 tracking=true 且 weight>0 的标记决定，不再维护名称白名单。
采样 EMA 写入 PPO 检查点的 infos.rsi_state，包含有效帧数、bin_length与binned-rsi-v2格式标记。
full恢复要求RSI状态存在、帧数和bin长度一致、数值有限且位于[0,1]；恢复后按保存概率重新选帧。
旧frame-rsi-v1状态不自动迁移；改变bin长度不能完整恢复旧RSI统计。
新训练从零统计；如要加载旧策略，应使用不加载旧RSI状态的finetune，而不是full恢复。
不恢复物理现场或随机数发生器，因此不是逐步确定性重放。
