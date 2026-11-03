# 配置与训练

## 配置组织

组合入口是 `configs/config.yaml`，默认选择 `experiment=mimic`；实验档位组合子配置，
命令行使用解析后的字段覆盖，不在训练时自动挑选轨迹。

| 配置组 | 作用 |
| --- | --- |
| `environment/{robot,motion,sim,task}` | 资产、参考、仿真步长、任务语义 |
| `learning/{algorithm,network,observation,action,reward}` | PPO/AMP、网络、观测、动作、奖励 |
| `learning/{initialization,rsi,motion_curriculum}` | 初始化和参考采样相关配置；可用项以实际 YAML 为准 |
| `learning/{dr,wrench,train}` | 域随机化、助力外力、训练规模与恢复 |
| `validation/{evaluation,deployment,collection}` | 验证和数据采集配置 |
| `infrastructure/{machine,logging}` | 设备/目录、输出开关与指标选择 |

目录存在不代表每个配置组都有可选实现；不要从旧文档推断已经移除的配置名称。
主入口与只读结构校验见 [config/runtime.py](../../rl_infra/config/runtime.py)。

## 实验入口

```bash
python -m rl_infra.cli.train --preflight experiment=mimic \
  motion.bundle=assets/motions/panda_walk_sway_standard motion.loop_mode=manifest

python -m rl_infra.cli.train --preflight experiment=amp_yaw_turn
python -m rl_infra.cli.train --preflight experiment=mimic_stand_robust
```

去掉 `--preflight` 才会启动训练。`--gui` 显示 Isaac Sim，否则默认 headless。
预检验证配置、资产、运动学和训练接口，但不创建物理环境，不能替代 GPU rollout 或收敛验收。

| 实验 | 算法与目标 |
| --- | --- |
| `mimic` | PPO 跟踪指定参考，轨迹必须显式选择 |
| `supermimic_go2` / `ppo_go2_shared` | Go2 + Isaac Lab 独立共享任务训练，见 [配置与 smoke](go2-shared-isaaclab.md) |
| `supermimic_go2_expert54` / `ppo_go2_expert54` | 全部 54 个动作的专家参考库，见 [数据说明](../../assets/motions/board_actions54/README.md) |
| `supermimic_go2_warp54` | Go2 + MuJoCo Warp，G1 同款10帧历史／10帧未来与学习流程，见 [配置与验证](supermimic-go2-warp54.md) |
| `mimic_stand_robust` | 10 秒固定站立参考，增强域随机化与扰动 |
| `amp_yaw_turn` | PPO + AMP 风格奖励，执行 yaw 指令并限制位置漂移 |
| `amp_multi_turn` | 随机 ±360° 转身与完成后静止，见 [源工程复现说明](amp_multi_turn.md) |

`amp_multi_turn` 使用独立的 ManagerBased/RSL-RL 5 复现路径；下述公共 AMP 实现说明针对 `amp_yaw_turn`。

AMP 不要求策略逐帧跟踪专家中某一条轨迹。环境生成任务奖励和指令，判别器使用专家/策略特征历史
生成风格奖励，`learning/amp/ppo.py` 在计算回报前混合奖励，并在 PPO 更新后训练判别器。
判别历史覆盖时间由 `amp.duration_time` 与帧数、控制周期共同决定；通过整数跳帧覆盖指定时长。

## 观测、动作与执行器

Actor / Critic 输入由 observation 配置及实际机器人拓扑共同确定，不在文档硬编码 Critic 维度。
基础 Mimic Actor 是 64 维；历史/未来参考档位及 yaw-turn 使用不同输入契约，不能混用部署入口。
Critic 可有仿真特权信息，实机 Actor 不能依赖无法获取的真值。

动作是原始 Actor 输出经过配置的 squash、可选裁剪和 scale，再加参考姿态或默认姿态。
是否限制最终 PD 目标由 `action.clip_target_to_limits` 决定；测得关节的限位惩罚不等于裁剪目标。
训练执行器与标称 PD/力矩包络见 [robot YAML](../../configs/environment/robot/go2_default.yaml)，
实现分为公共计算和 Isaac Lab 执行器，不把 `scale` 当成 Kp。

训练动作噪声 `network.noise_std_mode`：`fixed` 固定为 `init_noise_std`；
`constant` 学习所有动作共享的标量；`variable` 学习各动作独立的标准差。
确定性导出使用 Actor 均值，不采样这些训练噪声。

## RSI、终止与奖励口径

Mimic 默认参考状态自适应初始化；AMP 转向默认从动作库随机状态初始化，并可规范化世界位置/yaw。
RSI 用于扩大状态覆盖，不意味着 AMP 接下来必须跟踪初始化所在的那条专家轨迹。
具体采样模式和失败统计参数见 `configs/learning/initialization/`。

随机起点、固定轨迹终点可能使 episode 长短不同。逐步奖励不按剩余长度额外放大，
累计 `Episode/return` 不能跨不同起始帧直接比较；应结合逐步质量和固定首帧评估。
自适应 RSI 相似度按可执行剩余时长归一化，提前失败仍受惩罚。

当前轨迹跟踪实现把物理失败作为 terminated，把达到时长上限和单轨迹末尾作为 timeout/truncated。
在默认无限时域包装下，PPO 会对 timeout 做价值补偿。这是当前训练语义，不在文档整理中更改。
闭合循环若未要求轨迹末尾终止，不会仅因环绕就重置；接续模式也不等同于结束整集。

## 运行目录与恢复

```bash
python -m rl_infra.cli.train --run-name my_run experiment=mimic_stand_robust

# 示例：从快照恢复；路径必须指向现有且契约兼容的检查点
python -m rl_infra.cli.train experiment=mimic_stand_robust \
  train.resume_mode=full train.checkpoint=/path/model_6999.pt \
  train.iteration_mode=additional train.iterations=1000
```

默认目录为 `runs/<config.name>/<run_name>/`。配置快照、接口、检查点和日志各自保留，不覆盖旧 run。
`full` 恢复受契约与状态完整性约束；`weights_only` 和 `finetune` 的优化器、Critic 与计数规则不同，
不能把它们当作完全恢复。调整配置前核对 `config/schema.py` 和 `learning/algorithm/rsl.py` 的校验。
日志与完成状态判读见 [基础设施指南](../infrastructure/README.md)。
