# Go2 共享训练日志

适用 `supermimic_go2` / `ppo_go2_shared`。配置入口：
`configs/infrastructure/logging/go2_shared.yaml`，由两个实验共同继承；
公共开关与默认组在 `configs/infrastructure/logging/default.yaml`。

```yaml
# 修改 go2_shared.yaml；三个输出分别控制。
tensorboard:
  enabled: true
  groups: [all]
jsonl:
  enabled: true
  groups: [all]
console:
  enabled: true
  groups: [all]
  metrics:
    - Reward/total_per_step
    - Tracking/foot_position_rms_m
    - WorldModel/loss
    - Loss/actor
    - Loss/value
```

`groups` 按指标名的首段筛选，例如 `[Tracking, Reward, WorldModel]`。
TensorBoard/JSONL 的默认值为 `all`；`console.metrics` 在组筛选后逐项选择简洁输出，
留空会打印所选组的全部指标。指标计算与单位由代码定义，YAML 不包含计算公式。

命令行也可以覆盖：

```bash
python -m rl_infra.cli.train experiment=supermimic_go2 \
  motion.bundle=assets/motions/dstudio/dstudio_diagonal_foot_taps \
  'logging.tensorboard.groups=[Tracking,Reward,RewardPercent,WorldModel,Imagination,Loss]' \
  'logging.console.metrics=[WorldModel/loss,Loss/actor,Tracking/foot_position_rms_m]'
```

## 指标清单

| 组 | 记录内容 |
| --- | --- |
| `Reward` / `RewardPercent` | 整轮平均总奖励、每项加权奖励及跟踪核百分比；不只取最后一步 |
| `Tracking` | 基座位置/姿态/线角速度、关节位置/速度 RMS；每只足端与整体误差、最大误差、四足同时达标率 |
| `FootAmplitude` | 原环境的足端运动幅度和参考幅度诊断 |
| `Episode` | 完成数量、已结束 episode 的回报/时长/最坏足端误差、成功结束比例 |
| `Termination` | 每个数值失败原因占结束 episode 的比例，失败/超时占真实 transition 的比例 |
| `Control` | 原始动作幅度、残差角度、关节目标/力矩限幅率、实际力矩、PhysX 关节加速度 RMS |
| `Motion` | 各轨迹的采样 transition 比例、奖励与跟踪分数；采用轨迹名作子路径 |
| `Sampling` | 自适应 RSI 熵、温度、各桶概率和原环境采样诊断 |
| `Loss` | Actor 与 Critic 损失；整轮聚合全部实际更新 |
| `Policy` | Actor/Critic 梯度范数与触发裁剪比例、学习率、动作均值幅度、固定探索标准差、熵、价值/目标分布、explained variance |
| `PPO` | 原始 advantage 均值/标准差、近似 KL、策略 clip fraction、value clip fraction；只由 PPO 写出 |
| `WorldModel` | 拟合 loss、梯度/裁剪比例、学习率、各展开步 normalized RMSE、按状态量分组的物理 RMSE、输出归一化下限生效比例 |
| `Imagination` | 想象奖励、软延续率、硬失败/截断比例、各展开步 survival、最终 survival、有效展开步数、折扣奖励回报和 bootstrap 回报 |
| `Replay` | 缓冲区向量步数、真实 transition 数、占用率；只在模型算法中存在 |
| `Normalization` | Actor/Critic、世界模型输入/输出的样本计数、std 最小/平均/最大和 mean 绝对最大值 |
| `Diagnostics` | 自运行开始的 Actor/Critic、奖励与足端 FK 对原生 PhysX readout 的最大对齐误差 |
| `Train` | 累计真实向量步/transition、三个优化器更新次数、SM 两段预热剩余量 |
| `Perf` | 收集/学习/保存/整轮耗时、当前进程训练耗时、transition/更新吞吐、模型拟合和想象样本复用比例、CUDA 显存与整轮峰值 |
| `Evaluation` | 独立完整片段评测的完成/失败/存活比例、时长、各终止原因、保留失败尾部的跟踪分数/奖励和物理对齐误差 |

世界模型状态分组 `WorldModel/error_rms/` 使用每坐标 RMS：
`position_m`、`rotation_rad`、`linear_velocity_m_s`、`angular_velocity_rad_s`、
`joint_position_rad`、`joint_velocity_rad_s`、`joint_acceleration_rad_s2`、
`computed_torque_nm`、`base_contact_force_n`、`foot_contact_force_n`。
这些误差来自实际拟合批次的开环展开，不是留出集泛化指标。

## 聚合、输出和边界

- TensorBoard 和 JSONL 每轮写一次，横轴是**累计真实向量控制步**，即 JSONL 的
  `vector_steps`；`real_transitions = vector_steps × num_envs`。恢复后继续累计。
  JSONL 保持平铺的 `Group/name` 键，便于与旧任务日志共用读取工具。
- PPO 损失按 minibatch 样本数加权，梯度按实际 optimizer update 聚合；
  SM 汇总该轮全部更新及模型批次。RMSE 聚合平方后再开根，不直接平均多个 RMSE。
- episode 均值只包含本轮真实结束的样本；没有结束时只写完成数量 0，不重复上一轮均值。
  失败原因可以重叠。`success_episode_fraction` 表示无数值失败地正常结束，不代表部署成功。
- `Policy/explained_variance` 在 target 方差为零时省略，另写
  `Policy/explained_variance_defined=0`，不伪造 0 或 NaN。
- 没有发生更新、尚在预热或算法不适用时，不补零损失；PPO 不写世界模型/想象/replay。
  固定高斯探索的熵由当前标准差计算；SM 想象中的 Actor 是确定性的。
- `Perf/interval_s` 包含保存、收集和学习，统计截止本轮写日志之前；
  `training_wall_time_s` 是本次训练进程的时间，不含 Isaac 启动和导出/退出。
  显存以 MiB 为单位，峰值每轮重置；这些是 wall-clock/allocator 指标，不冒充 GPU kernel profiler。
- 三种输出全部关闭时，跳过新增纯诊断计算与写出，保留训练必需的归一化、梯度裁剪和
  有限性/物理契约检查。CPU 回归逐位比较日志开关前后的网络更新，确保不消耗额外 RNG。

独立评测继续保留 `evaluation_result.json`，同时在自己的输出目录写
`metrics.jsonl` / `tensorboard/`；评测横轴对应所评测训练 run 的真实向量步，
带 `clip` 身份。评分仍以完整计划片段为分母，失败后的尾部保留为零。
训练目录保存 `resolved_config.yaml`，因此实际日志选择随 run 一起留档。

## 本地验证（2026-10-30）

四环境、动态轨迹、32 向量步的小网络 GPU smoke：SuperMimic 写出 175 个
TensorBoard 标量标签，PPO 写出 133 个；两轮的 JSONL 和事件步数均为 `[16,32]`。
检查真实跟踪、分项奖励、RSI、episode、世界模型/想象及 PPO 专属指标均落盘且有限。
完整记录在 `runs/go2-logging-20261030/acceptance.json`。
额外检查 checkpoint 恢复后的 48 步日志和独立评测的 32 步日志轴。

独立评测写出 19 个标量标签；相关回归 **222 passed、20 skipped**，
日志为 `runs/go2-logging-20261030/regression.{log,xml}`。

## Checkpoint 并行评估

默认后台评估现在会把 `Evaluation/normalized_return`、失败/完成比例和每条轨迹得分
写入训练 run 的同一 TensorBoard。配置、完整分母及调度方式见
[Go2 checkpoint 并行评估](go2-evaluation.md)。
