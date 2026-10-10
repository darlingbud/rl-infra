# 当前训练配置

实验入口按任务分家：`experiment/mimic.yaml`（唯一可运行档位）与 `experiment/amp.yaml`（骨架，校验会拒绝）。
档位只组合子配置，不覆盖子配置参数。
轨迹通过 `motion.bundle=assets/motions/<名称>` 显式选择，训练参考固定 50 Hz。
启动物理引擎前校验配置；不兼容历史契约。
命名判据：只服务单个任务的任务件用任务名（`mimic` / 将来 `amp`），两个任务共用的档位保留中性名
（`default`、`ppo`、`residual_direct` 等）。

| 目录 | 职责 |
|---|---|
| `environment/robot` | 模型资产、PD、执行器、力矩包络 |
| `environment/motion` | 轨迹选择、循环和停顿 |
| `environment/sim` | 物理步长、控制降采样、场景与求解器 |
| `environment/task` | 任务件：`mimic`（当前后端）与 `amp`（骨架，未实现）的足端/基座误差、接触、倾角、速度终止条件 |
| `learning/observation` | 任务件：`mimic` 单帧；`mimic_history10_future10` 稀疏历史与未来参考 |
| `learning/action` | 任务件：`residual_direct` 参考关节位置加残差、限幅 |
| `learning/reward` | 任务件：`mimic` 六项跟踪（无足端姿态）、四项正则、存活、足滑与接触力；RSI/Critic 按配置选择跟踪项 |
| `learning/algorithm` | 共用件：PPO、学习率和 KL 调度 |
| `learning/network` | 任务件：`mimic` / `amp` 的 Actor/Critic MLP；`init` 段管隐藏层 bias 与输出层初始化（default / uniform ±scale / orthogonal gain） |
| `learning/amp` | AMP 判别器（数值对齐 MimicKit）：网络 [1024,512]+ReLU、判别输入 10 帧 × 111 维、BCE+梯度惩罚+logit 正则、判别奖励与训练调度；`enabled=true` 时接入训练循环。见 `docs/AMP判别器.md` |
| `learning/train` | 环境数、采样步数、迭代、检查点恢复 |
| `learning/rsi` | 逐参考帧起始采样、episode 相似度失败 EMA |
| `learning/dr/randomization` | DR 范围、观测噪声；**唯一开关** `randomization.enabled`（开 = 满强度，关 = 完全关闭）；**无课程** |
| `infrastructure/machine` | 设备、目录、维护的 RSL-RL 路径 |
| `infrastructure/logging` | TensorBoard、JSONL、console 独立开关 |
| `validation` | 评估、部署、采集；SDK/实机完整验收列为后续待办 |

DR 关闭使用 `randomization.enabled=false`，不再选择历史 disabled 配置。
日志全部关闭且未启用采集时跳过诊断统计；奖励、RSI 和检查点保存仍执行。
初始化状态扰动暂不实现。旧观测、分组 DR、重力课程等配置已移动至
`backups/deprecated/configs/`，不再参与 Hydra 组合；已有资产与训练数据不改动。

仅配置/资源检查，不启动仿真或训练：

```bash
PYTHONPATH=. python -m rl_infra.cli.train --preflight \
  motion.bundle=assets/motions/kaihe0915
```

训练模型零质量附属链接被补入额外质量，修正方式仍待确认。当前局部测试通过
不代表完整训练验收；进度与证据见 `docs/refactor_execution_status.md`。
