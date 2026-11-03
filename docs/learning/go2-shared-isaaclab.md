# Go2 + Isaac Lab：共享任务训练

2026-10-30。入口 `supermimic_go2` / `ppo_go2_shared` 使用独立的
`runtime=go2_shared`；保留旧 `mimic` / AMP / G1 运行时。

## 配置与输入

两个算法共用 Go2 资产、Isaac Lab / PhysX、50 Hz 控制、参考残差动作、Mimic 奖励、
自适应 RSI、Actor/Critic 网络与评测。学习循环独立实现，不经过 RSL Runner。

- Actor 仍为原 Mimic **64 维单帧**：42 维本体和上一动作 + 22 维下一控制步参考。
  没有历史输入，没有未来多帧，也没有新增轨迹编码器。
- Critic 沿用原生无噪声特权项，维度由实际 PhysX 拓扑和奖励项确定；本机资产为 276 维。
- 世界模型的 76 维状态包含根位姿/速度、12 关节位置/速度，以及实际关节加速度、
  computed PD torque、基座与四足接触力。后三类是额外监督的绝对传感器输出；
  不用控制步有限差分替代 PhysX 加速度，也不在想象时补零。
- 世界模型输入使用高度、去 yaw 的倾斜、局部速度/力、关节/传感器状态、raw action、
  **共享动作变换算出的下一步 PD 目标**及实际物理参数。参考残差的基准随轨迹变化，
  因而不能只用状态和残差预测下一步。上述额外信息只给世界模型/Critic。
- 根/关节预测使用局部增量；通过同一 URDF 可微 FK 还原足端位置、姿态和绝对速度。
  真实/想象调用同一奖励与硬终止函数；想象把相同阈值软化为 survival。
  时间/片段截断从 reset 前的下一状态 bootstrap，并切断跨集递推。

| 配置 | 所有者 |
| --- | --- |
| `learning/algorithm/go2_supermimic.yaml` | replay、模型窗口、想象长度、批量、预热 |
| `learning/algorithm/go2_ppo.yaml` | PPO 更新；不创建世界模型/replay |
| `learning/network/go2_shared.yaml` | 共用 Actor/Critic、独立世界模型宽度、固定探索标准差 |
| `learning/normalization/go2_shared.yaml` | 归一化 epsilon/count、按物理量命名的输出标准差下限 |
| `experiment/{supermimic_go2,ppo_go2_shared}.yaml` | 共享组合与当前验收范围 |

首个支持范围明确限定：单帧、FP32、静态限幅 IdealPD、无 DR、无助力、无跨轨迹接续。
不支持的组合启动仿真前报错；既有历史/未来档位继续保存在旧入口。
这套 Go2 网络/传感器扩展是适配版本，不能宣称与来源 G1 权重或论文结果一致。

## HoloMotion 逐项对照与优化（2026-11-03）

对照源为本地 HoloMotion `f52dd81ae935a828b0296f5ee0f833beb7378bf0`。
每项先查看原实现，再记录差异、修改和验证；正在运行的冷启动对照实验不热更新。

| 顺序 | 确认项 | 状态 |
| --- | --- | --- |
| 1 | Replay 有效前缀与模型损失 mask | 本地已修改；尚未部署正在运行的实验 |
| 2 | Critic λ-return、epochs、minibatches | 待修改；已发现当前仅一次优化 |
| 3 | 真实采样归一化与 replay 重复统计 | 待逐项核对 |
| 4 | 参考轨迹批量索引与 CPU/GPU 同步 | 待逐项核对 |
| 5 | FK、参考采样及奖励/终止公共计算复用 | 待逐项核对 |
| 6 | compile、混合精度与图捕获边界 | 待逐项核对和性能验收 |
| 7 | 日志与诊断开销 | 待逐项核对 |
| 8 | 独立 SuperMimic 配方与更新时钟 | 待逐项核对和训练消融 |

第 1 项来源：`holomotion/src/algo/supermimic/buffer.py::sample_windows` 和
`learner.py::_wm_err/wm_update`。Go2 现在均匀抽取时间/环境，不枚举全部合法窗口；
返回 time-major `mask`，终止 transition 保留，终止后的跨集数据不参与模型损失。
优化目标按有效误差对坐标/批量平均、对时间求和；只有日志除以完整窗口长度，
与来源实现区分训练目标和报告值的做法一致。各 horizon 的误差日志仅统计有效样本。
物理状态、奖励和 Actor 输入契约保持不变；采样分布及模型梯度尺度属于学习行为变更，
应使用独立实验，不能与仅冷启动修复的实验混用。

## 运行

使用安装了 Isaac Lab 的 Python，**不要用仅为 MuJoCo/Warp 验证创建的 `.venv-tracking` 启动 Isaac**。
本机为 `/home/donquiheto/miniconda3/envs/env_isaaclab/bin/python`；服务器路径见
`configs/infrastructure/servers.yaml`。无需 G1 HDF5、RSL fork 或外部 HoloMotion checkout。

```bash
# 只检查配置/已有 Go2 轨迹资产，不启动仿真。
python -m rl_infra.cli.train --preflight experiment=supermimic_go2 \
  motion.bundle=assets/motions/dstudio/dstudio_diagonal_foot_taps

# 有界 GPU 验收：四环境、小网络，站立/动态 × 两算法。
python tools/validation/go2_shared_smoke.py --tag my-go2-smoke
```

smoke 脚本每组训练 32 个向量控制步，再启动独立进程从第 0 帧评测完整计划片段，
最后恢复 checkpoint 并训练额外 16 步；单个子进程超时 180 秒。
评测的 episode 时钟至少覆盖所选完整片段，保持原数值失败阈值。
失败后的尾部按零分保留在完整片段分母中，不把自动 reset 当作继续同一次评测。
`runs/go2-isaac-<tag>/acceptance.json` 汇总结果；日志和模型保存在对应 run 目录。

普通训练仍由 `train.num_envs / steps_per_env / iterations` 控制；
`iterations` 是总预算，SM 在满足预热后每真实向量步更新，PPO 在 rollout 边界更新。
更换轨迹只覆盖 `motion.bundle`，两算法保持相同任务配置。

```bash
python -m rl_infra.cli.train --run-name go2-stage1 experiment=supermimic_go2 \
  motion.bundle=assets/motions/dstudio/dstudio_diagonal_foot_taps
```

每次运行保存 resolved config、接口/状态布局、TensorBoard、metrics、结果或失败报告。
日志选择配置、指标清单与聚合语义见 [Go2 日志说明](go2-logging.md)。
checkpoint 包含优化器、世界模型、replay、归一化、更新计数、RSI 采样 EMA 和 RNG。
`train.resume_mode=full train.checkpoint=<checkpoint> train.iterations=<更大的总预算>`
从新的物理 episode 继续，**不恢复 PhysX 接触缓存，不承诺逐位连续轨迹**。
`actor.pt` 是含归一化的确定性 TorchScript，已检查与训练 Actor 数值一致；
实机部署包和已有 `cli.play` 并未因此自动获得该新 checkpoint 格式的支持。

本地结果见 [2026-10-30 验收记录](go2-isaaclab-validation-20261030.md)。
GPU smoke 证明物理、学习、保存/恢复与导出链路可运行；短训练的策略仍会提前失败，
不代表动作已学会，也不代表 DR、长训练收敛或真机部署已验收。

## 重置后的辅助状态（2026-11-02）

新 episode 尚未完成一个物理控制步时，加速度、computed torque、基座/足端接触力
没有本回合的有效测量，统一读为零。首次物理步后恢复实测值，终止步仍在自动重置前捕获。
重置同时同步 PD 位置目标，避免 reset() 写命令时使用默认目标或上一回合目标。
该规则由采样、Critic 观测与 Dynamics 输入共用；Dynamics/观测还在读取旧 replay 时应用，
不修改 PhysX 缓存、不修改奖励或终止条件，也不屏蔽后续真实/想象步的接触或力矩。
runtime_contract.json 的 auxiliary_reset_policy 记录该约定，Actor 输入维度不变。

冻结 checkpoint 5150 的原始验证数据中，初始化基座接触缓存均值为约 13,878 N。
仅清理重置起点的接触输入，68 个重置起点窗口的 8 步归一化回报 MAE 从 59.65 降至
1.21 个百分点，相关失败误报从 52 降至 0。这是定位输入污染的对照，不能当作重训后的性能。
本地 4 环境、30 控制步验证覆盖 24 次重置读数；观测/奖励物理一致性检查通过。

与本地 HoloMotion 的 reference_tracking/SuperMimic 实现不同，Go2 状态额外包含
加速度、力矩和接触力，以复用现有 Go2 奖励/终止条件；HoloMotion 的六元状态仅为
p、R、v、w、q、qd，重置时 ctrl=q，不消费这些辅助传感缓存。

修复后使用同一冻结 checkpoint 重新采集 54 轨迹×4 起点、100 控制步：
3456 个验证窗口中，68 个重置起点的 8 步回报 MAE 为 1.31 个百分点，
正常起点为 1.46 个百分点，总失败误报降至 7 个；真实/预测平均累计回报为
1.33393/1.33295。未进行优化更新，不代表重新训练后的收敛结论。
