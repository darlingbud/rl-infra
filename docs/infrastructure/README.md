# 环境、服务器与日志

## Python 与设备

训练需要已正确安装的 Isaac Lab / PyTorch 环境和 GPU；项目的 pip extras 不能替代这些安装。
MuJoCo、ONNX 和 Unitree SDK 分别由对应验证环境提供，依赖清单见 [项目首页](../../README.md)。
本机常用环境为 `env_isaaclab`、`m2kdr`、`deploy`，只是本机约定，不是通用安装保证。

RSL-RL 使用维护的 `third_party/rsl_rl/`，加载器检查实际路径、fork 名及版本，
不要用环境中另一个同名 pip 包替换。默认机器配置在
[machine/local.yaml](../../configs/infrastructure/machine/local.yaml)。
预检仅检查配置/资源/契约，不验证驱动、显卡内存是否足够或 PhysX 的最终物理效果。

## 服务器和训练产物

服务器身份、SSH 目标和目录统一读取 [servers.yaml](../../configs/infrastructure/servers.yaml)，
不在文档硬编码 IP、密钥或密码。机器重装、IP 变化应由操作者核对 SSH 主机身份。

```bash
bash scripts/servers.sh --help
bash scripts/latest_run.sh server3
bash scripts/download.sh server3 mimic my_run --checkpoint model_6999.pt
```

示例中的服务器、实验、run 和检查点必须真实存在；下载不会自动创建训练或执行模型。
训练目录默认 `runs/<config.name>/<run_name>/`，目录必须是新建的。

| 文件 | 用途 |
| --- | --- |
| `resolved_config.yaml` | 本次训练解析后的配置，不是当前 YAML 的动态引用 |
| `policy_interface.json` | 关节、观测、动作、拓扑等策略契约 |
| `model_*.pt` | 检查点；保存间隔由训练配置控制 |
| `metrics.jsonl` | 开启 JSONL 时，每次记录的 PPO 迭代一行 |
| `events.out.tfevents.*` | 开启 TensorBoard 时的事件数据 |
| `training_result.json` | 正常训练完成时生成，含迭代和阶段耗时 |
| `training_error.json` | 入口捕获训练异常时生成；强杀或崩溃不保证有记录 |

目录或检查点存在不等于训练正在运行，旧错误文件也不能代替当前进程状态。

## 三个日志开关

```text
logging.tensorboard.enabled
logging.jsonl.enabled
logging.console.enabled
```

三者独立，均不控制检查点保存。各输出的 `groups` 选择指标组，`[all]` 表示不过滤。
组是键的第一段前缀；清单在
[infrastructure/logging/groups.py](../../rl_infra/infrastructure/logging/groups.py)。
控制台精选键由 `logging.console.metrics` 控制，Mimic 和 AMP 转向使用不同日志档位。

```bash
# 仅例示覆盖方式；去掉 --preflight 才启动训练
python -m rl_infra.cli.train --preflight experiment=mimic_stand_robust \
  logging.tensorboard.enabled=false logging.jsonl.enabled=true
```

关闭全部输出且没有其他诊断消费者时，跳过纯日志统计；奖励、RSI、检查点、必要归一化、
自适应学习率 KL 和数值检查仍执行。不要把关闭日志理解为关闭这些训练机制。

## 指标如何读

| 指标 | 口径与注意点 |
| --- | --- |
| `Reward/<kind>/<term>` | 环境逐控制步的加权分项，是否乘 dt 依具体任务实现，不统一跨任务比较 |
| `Reward/total_per_step` | 环境奖励的步均值，不是 episode 累计分数 |
| `Episode/return` | 本轮结束 episode 的环境奖励累计值，按结束 episode 统计 |
| `Episode/duration_s` | 结束 episode 的实际执行时长，受 RSI、失败和时间上限影响 |
| `Tracking/*` | 跟踪误差；名称中的 RMS、坐标系与代码定义对应 |
| `Termination/*_episode_fraction` | 本轮结束 episode 中的原因比例，原因可重叠，不能简单相加 |
| `Sampling/*` | 初始化采样与失败统计，不是策略最终效果 |
| `Task/*` | 转向任务的 yaw、漂移、成功等指标 |
| `Disc/*` | 判别器损失、分类准确率和 logit，不是最终动作成功率 |
| `Loss/*`、`PPO/*` | 优化与策略更新诊断，不能替代跟踪或任务评估 |

AMP 的判别奖励在 PPO 接线处注入；环境记录的 `Episode/return` 不包含这一步后加的全部风格奖励，
不能直接将它解释为 PPO 最终混合训练回报。是否启用 AMP 以 algorithm 与实验档位为准。
RSI 会改变初始状态和可执行长度，单看累计 return 的上升/下降不足以判断收敛。
建议同时看误差、失败比例、逐步奖励，并从固定首帧进行完整评估。

`metrics.jsonl` 是平铺 JSON：`iteration` 加指标键，不是嵌套的 `metrics` 对象。
正在写的最后一行可能不完整；消费程序应等下一次写入后重试，不修改训练日志。

## 查看 TensorBoard

```bash
bash scripts/tensorboard.sh server3
```

该脚本会尝试启动/复用远端 TensorBoard 并建立 SSH 隧道，不是纯只读命令。
远端日志位置和本地端口来自服务器配置。只想读已有 JSONL，可在训练机器用 `tail -f`
查看准确 run 路径；它不启动新的服务。
本地工作台已恢复，提供训练看板、TensorBoard 嵌入和轨迹库：

```bash
bash scripts/webapp.sh serve --no-open
# 打开 http://127.0.0.1:8360/#training
```

工作台不自动启动训练或机器人运动。TensorBoard 默认由操作者点击后启动，
详见 [工作台指南](workbench.md)。

## 日志维护

训练快照、接口、检查点、TensorBoard 和 JSONL 应一起保存，以便解释指标与恢复。
不重写有哈希约束的历史配置；不在运行中删除日志或检查点；清理前明确 run 与用途。
本地旧文档备份见 [文档索引](../README.md)，它不是训练日志备份，更不是异地持久化。
