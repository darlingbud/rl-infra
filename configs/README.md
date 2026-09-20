# 当前训练配置

唯一入口 `experiment/default.yaml` 只组合子配置，不覆盖子配置参数。
轨迹通过 `motion.bundle=assets/motions/<名称>` 显式选择，训练参考固定 50 Hz。
启动物理引擎前校验配置；不兼容历史契约。

| 目录 | 职责 |
|---|---|
| `environment/robot` | 模型资产、PD、执行器、力矩包络 |
| `environment/motion` | 轨迹选择、循环和停顿 |
| `environment/sim` | 物理步长、控制降采样、场景与求解器 |
| `environment/task` | 足端/基座误差、接触、倾角、速度终止条件 |
| `learning/observation` | `default` 单帧；`history10_future10` 稀疏历史与未来参考 |
| `learning/action` | 参考关节位置加残差、限幅 |
| `learning/reward` | 唯一 `default`：六项跟踪（无足端姿态）、四项正则、存活、足滑与接触力；RSI/Critic 按配置选择跟踪项 |
| `learning/algorithm` | PPO、学习率和 KL 调度 |
| `learning/network` | Actor/Critic MLP |
| `learning/train` | 环境数、采样步数、迭代、检查点恢复 |
| `learning/rsi` | 逐参考帧起始采样、episode 相似度失败 EMA |
| `learning/dr/randomization` | DR 范围、观测噪声；总开关 `randomization.enabled` |
| `learning/dr/curriculum` | 默认**关闭**（DR 直接满强度 100%）；开启后为统一 20 级、每次 5%；组合为 `randomization.capability` |
| `infrastructure/machine` | 设备、目录、维护的 RSL-RL 路径 |
| `infrastructure/logging` | TensorBoard、JSONL、console 独立开关 |
| `validation` | 评估、部署、采集；SDK/实机完整验收列为后续待办 |

DR 关闭使用 `randomization.enabled=false`，不再选择历史 disabled 配置。
日志全部关闭且未启用采集时跳过诊断统计；奖励、RSI、课程和检查点保存仍执行。
初始化状态扰动暂不实现。旧观测、分组 DR、重力课程等配置已移动至
`backups/deprecated/configs/`，不再参与 Hydra 组合；已有资产与训练数据不改动。

仅配置/资源检查，不启动仿真或训练：

```bash
PYTHONPATH=src python -m sim2real.cli.train --preflight \
  motion.bundle=assets/motions/kaihe0915
```

训练模型零质量附属链接被补入额外质量，修正方式仍待确认。当前局部测试通过
不代表完整训练验收；进度与证据见 `docs/refactor_execution_status.md`。
