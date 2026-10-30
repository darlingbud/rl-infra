# 已保存的观测与网络配置

默认 `experiment=mimic` 保持原有单帧 64D 输入。
历史/未来预览分别保存为独立配置；选择它们属于显式的观测实验，不随算法名称自动切换。
所有已有实验、配置和检查点解释保留。

## Go2 Mimic PPO：普通 MLP

四个实验入口共用原 Mimic 的任务、奖励、动作、网络、归一化与算法，只选择不同观测配置。

| 实验入口 | 本体历史 | 单帧参考时间 | 额外未来参考 | Actor 维度 |
| --- | --- | --- | --- | ---: |
| mimic_single_frame | 当前 1 帧 | t+1 | 无 | 64 |
| mimic_history10 | 过去 10 帧＋当前，共 11 帧 | t+1 | 无 | 484 |
| mimic_future10 | 当前 1 帧 | t | 10 帧 | 284 |
| mimic_history10_future10 | 过去 10 帧＋当前，共 11 帧 | t | 10 帧 | 704 |

`mimic_single_frame` 与原 `mimic` 的观测逐项一致。
已有的 `mimic_history10_future10.yaml` 未改写，另两个时序方案从它的语义拆分。

稀疏过去偏移：`[-30,-25,-20,-15,-10,-5,-4,-3,-2,-1,0]`。
稀疏未来偏移：`[1,2,3,4,5,10,15,20,25,30]`。
单位是控制步，当前 dt=20 ms，所以最长覆盖过去/未来 600 ms。
这里的 history10 指十个过去时刻，**不是包括当前在内的十帧**。

每帧本体为 42D，每帧参考为 22D。Actor 与 Critic 都保存本体历史；
参考和 Critic 特权项只保留当前一份，未来参考块另行拼接。
Critic 宽度还依赖实际物理连杆/形状数及启用的跟踪奖励，启动时推导。

这四套均使用 `configs/learning/network/mimic.yaml` 的普通 MLP，未增加轨迹编码器。
未来方案沿用原可选配置的 episode_clamp 语义：单帧参考为 t，预览包含 t+1，避免重复。
要求 `motion.loop_mode=repeat`、不在 clip 末端终止，参考 horizon 与 episode 时限一致。
这是已有组合方案的限制，不静默改为其他末端行为。

```bash
# 解析配置；可分别替换为表中四个实验名
.venv-tracking/bin/python -m rl_infra.cli.config \
  experiment=mimic_single_frame

# 显式选择已有轨迹，并检查输入资源，不启动物理训练
.venv-tracking/bin/python -m rl_infra.cli.config --check-resources \
  experiment=mimic_history10_future10 \
  motion.bundle=assets/motions/go2_stand_10s \
  motion.loop_mode=repeat
```

也可在原实验上直接选择 observation group：

```bash
.venv-tracking/bin/python -m rl_infra.cli.config experiment=mimic \
  learning/observation@observation=mimic_future10
```

这些是原 native Go2 PPO 的输入预设；它们不表示 SuperMimic 的 Go2 生命周期已经接通。
扩展输入宽度的方案需要重新训练；原 64D 检查点不能直接当成对应历史/未来策略。
现有部署包的 64D 能力限制也不因保存了配置而改变。

## G1 reference：轨迹编码器＋动作解码器

以下配置均保留 G1 每帧 93D 本体 / 73D 参考，以及原来的参考编码器。
只切换历史长度与参考帧数，不将其当作 Go2 的 64D 方案。

| observation group | 连续本体帧数（含当前） | 连续未来参考帧数 | 原始历史输入 | 原始轨迹输入 |
| --- | ---: | ---: | --- | ---: |
| reference_single_frame | 1 | 1 | 1×93 | 73 |
| reference_history10 | 10 | 1 | 10×93 | 73 |
| reference_future10 | 1 | 10 | 1×93 | 730 |
| reference_history10_future10 | 10 | 10 | 10×93 | 730 |

原 `reference_tracking` 和两个默认 G1 实验继续使用 10 帧历史＋10 帧未来。
G1 的 history10 包含当前，共十帧；与上面的 Go2 稀疏十个过去时刻定义不同。
未来为连续 `t+1..t+K`，末端按原 G1 clip 规则夹持。
网络配置仍为 `configs/learning/network/reference_tracking.yaml`：默认将参考编码为 32D latent。
单帧参考方案也使用这个编码器；没有保存未实现的“关闭 G1 编码器”占位配置。

四套 observation group 可供 `supermimic_g1_reference` 和 `ppo_g1_reference` 两算法复用：

```bash
.venv-tracking/bin/python -m rl_infra.cli.config \
  experiment=supermimic_g1_reference \
  learning/observation@observation=reference_single_frame

.venv-tracking/bin/python -m rl_infra.cli.config \
  experiment=ppo_g1_reference \
  learning/observation@observation=reference_history10_future10
```

保存配置与 Hydra/输入测试不等于每个新增方案都完成物理训练。
本次验证四个 Go2 方案的资源 preflight 与 Torch/NumPy 观测一致性，以及四个 G1 方案在两算法上的组合。
未自动启动训练或覆盖任何已有 checkpoint。
