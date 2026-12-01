# RLlib 训练框架

本目录是新训练框架的项目根目录。当前提供 Hydra 驱动的 RLlib PPO 最小训练入口，默认 CartPole CPU 验证配置；机器人仿真后端尚未接入。

所有新框架重构在本目录内开展：

- `docs/`：架构、设计决策及使用文档。
- `configs/`：Hydra 实验配置。
- `src/rl_infra/`：Python 实现。
- `tests/`：新框架测试。
- `scripts/`：本项目开发与验证脚本。
- `.scratch/`：规格、任务及验收记录。
- `pyproject.toml`：独立依赖、打包与工具配置。

规格见 [.scratch/rllib-training-framework/spec.md](.scratch/rllib-training-framework/spec.md)。

父目录与 `legacy/` 是历史参考，按需迁入并调整引用。新框架不得依赖通过父目录 PYTHONPATH、旧包安装或旧配置搜索路径隐式加载历史实现。需要复用的代码与文档须明确迁入本项目；外部资产等资源通过显式路径配置引用，不要求复制大文件。

已有根目录测试、依赖环境与历史验收不代表本项目已通过验证。后续安装、配置加载、测试与运行均应以本目录为项目根目录独立验证。

## 运行训练入口

当前采用源码 editable 安装，配置从本项目 `configs/` 加载：

```bash
cd rllib_framework
python -m pip install -e .
rl-infra-train run.iterations=2 run.checkpoint_every=1
```

也可使用 `python -m rl_infra.cli.train`。运行目录默认为 `outputs/日期/时间/`，包含 Hydra 配置、解析后的 `experiment.yaml`、入口日志、`metrics/` 下 TensorBoard 标量指标与检查点。Ray 自身的临时工作目录及集群诊断日志仍由 Ray 管理。`run.iterations` 是本次调用追加执行的迭代数；`checkpoint_every=0` 关闭定期保存，`save_final` 控制正常结束时保存。异常退出会释放 Algorithm 与本入口创建的 Ray runtime，不承诺保存中断现场。

恢复示例（路径相对于命令启动目录解析）：

```bash
rl-infra-train run.restore=/absolute/path/to/checkpoints/final run.iterations=1
```

恢复须使用兼容的算法、环境与模型配置。入口不自动迁移配置或历史检查点。当前配置适配器仅支持 PPO；GPU 数据路径、Isaac Lab、策略导出尚未实现或验收。

## TensorBoard

在项目目录运行 `tensorboard --logdir outputs`。每次实验的事件文件写入其 `metrics/` 目录。记录训练结果中的数值标量，保留嵌套指标路径，横轴使用累计 `training_iteration`；不写配置、数组或媒体数据。每轮刷新，退出时关闭 writer。

通过 `logging.tensorboard.metrics` 选择要记录的指标，匹配展开后的完整路径，支持 `*`、`?` 等 glob 通配符。`["*"]` 记录所有数值标量，`[]` 不记录标量；只记录实际存在的指标，尚无 episode 时相应指标可能缺失。该配置控制写入，不改变 RLlib 的指标计算。

```yaml
logging:
  tensorboard:
    metrics:
      - env_runners/episode_return_mean
      - learners/*
```

## Mimic tracking

`rl_infra.metrics.mimic_tracking` 已迁入九项物理跟踪误差计算，`errors(current, reference)` 返回每个 transition 的 Tensor 指标，不执行 CPU 搬运。输入使用 `TrackingState`：SI 单位、统一关节和跟踪点顺序、wxyz 局部到世界旋转，根速度在世界坐标系表达。

输出名称沿用旧误差名和单位（位置 mm、姿态/关节位置 deg、速度 m/s 或 rad/s），指标命名空间改为 `mimic_tracking`。每项先按 transition 计算，再对有效 transition 求均值，包含终止一步，排除 padding；不按 episode 等权平均。`valid_transition_mask` 只用于单个 episode/clip，不能跨 reset 边界累计。空统计窗口不报告为零。

配置已预留 `env_runners/mimic_tracking/*`。当前尚无 MimicEnv/采集上报实现，因此 CartPole 运行不会产生这些任务指标；后续由自定义 EnvRunner 在 GPU 上批量归约，以有效 transition 的总和及计数提交 RLlib MetricsLogger；配置须传入采集端控制计算项。具体决定见规格的“已确认：任务指标采集与汇总”。

## Mimic 参考 episode 运行规则

`rl_infra.motion.ReferenceMotion` 只按轨迹与帧索引批量读取参考状态及未来窗口，不持有 episode 生命周期。`rl_infra.task.MimicEpisode` 组合该查询与独立的 `AdaptiveRSISampler`，负责有效起点采样、按 50 Hz 推进、episode 终止/截断及 RSI 反馈。每条轨迹的有效起点 `0..T-2` 按默认 5 帧分桶，形成不跨轨迹的桶池；先抽桶，再在桶内均匀抽起点并保留尾桶。到达末帧即 `terminated`，不追加停帧；时长上限默认 10 秒，重叠时终止和截断标记都保留。未来窗口超出末尾时重复末帧，不延长 episode。

`MimicEpisode.reset(slot_ids)` 返回的 `reference` 是目标轨迹状态，`initial_robot_state` (`RobotInitialization`) 是根位姿、关节位置/速度及根速度组成的后端 reset 任务契约；它不是仿真产生的机器人观测。可通过 `ResetPerturbation(enabled=True, ...)` 显式提供初始化扰动边界；未配置时不擅自推断基准扰动幅度。`advance(..., robot_observations=...)` 仅透传调用方在 reset 前取得的最终机器人观测，`final_reference` 始终单独表示参考状态。动作历史、最近奖励、累计奖励及 episode 步数按槽位维护，局部 reset 不清除其他槽位。

当前接口通过 CPU Tensor/NPZ 可独立验证运行契约，并保留 Tensor 批量状态路径；尚未连接 MimicEnv、真实机器人状态采集或 Isaac Lab reset/扰动执行，故不构成后端闭环验收。`advance(..., failure_reasons=...)` 可将任务计算产生的全部失败标记接入自然 episode 边界；提前失败与轨迹完成均为 `terminated`，时间上限为 `truncated`。`should_bootstrap` 仅在 truncated 且未 terminated 时为真；最终机器人观测仅透传后端实测值，缺失时保持 `None`。

## Mimic 共同任务计算

`rl_infra.task.MimicTask` 通过公开 `RobotState`、`ReferenceState` 与 `MimicTaskInputs` 边界计算旧 Mimic 基准奖励与失败原因。配置只列非零启用项，见 [configs/task/mimic.yaml](configs/task/mimic.yaml)；对应的旧实验完整 Hydra 解析结果固定在 [docs/baselines/mimic-legacy-892a97-resolved.yaml](docs/baselines/mimic-legacy-892a97-resolved.yaml)，来源为提交 `892a97e4e53ac88f7e93cf4002116225a9decf64`，不包括 `mimic_control_transition` 配方。

奖励保留基准指数核、关节均方聚合、足端完整基座局部坐标与四次幂聚合、动作差和加速度 L2 范数、软限位惩罚及固定 `0.02 × Σ(weight × raw_term)`。正权重跟踪项按其权重和归一化输出逐步相似度。启用输入缺失时拒绝计算；力矩输入明确要求执行器限幅前的名义 PD 需求力矩，不能用实际施加力矩代替。基准失败条件分别返回，不合并成单原因。

该任务计算通过独立数值样例验证，但尚未接入机器人后端或 RLlib 环境；不存在的真实观测、接触、加速度或 PD 力矩不会由参考状态伪造。RSI 自适应属于后续任务，完整采集日志也不在本实现范围。

## 模型与轨迹资产

真实模型保存在 `assets/robots/`，深蹲与芭蕾步保存在 `assets/motions/go2/`。当前仅保留资产，训练入口尚未接入资产选择或仿真环境。

轨迹数据的唯一权威契约是 [docs/contracts/trajectory.md](docs/contracts/trajectory.md)。所有 NPZ 字段、单位、坐标、名称顺序、时间和缺失语义以该文档为准；资产目录中的说明只描述文件组织，不重复定义数据语义。

## 开发检查

```bash
python -m pip install -e '.[dev]'
python scripts/check.py
```

统一命令执行 Ruff（含导入排序）、Black 格式检查与单元测试，并拒绝重复嵌套的项目目录。脚本以自身位置定位项目根目录，可以从任意工作目录调用。CI 使用同一命令，检查范围为本项目的 `src/`、`tests/`、`scripts/`；不格式化机器人资产中的上游代码。

Python 规则参考 [Ray 2.60.1 的 pre-commit 配置](https://github.com/ray-project/ray/blob/ray-2.60.1/.pre-commit-config.yaml)和 [Ruff 配置](https://github.com/ray-project/ray/blob/ray-2.60.1/pyproject.toml)：Black 22.10.0、88 字符行宽、Ruff 0.8.4 的 Python 规则与导入排序。保留上游 lint 忽略项，但启用导入排序，将本项目 `rl_infra` 识别为 first-party。Ray 内部模块排序及 C++/Bazel 检查不在本项目检查范围。

CI 检查代码风格与现有单元测试，不代表 Isaac Lab、GPU 采集或分布式训练验收。

继续本次工作前阅读 [会话交接记录](.scratch/rllib-training-framework/handoff.md)。
