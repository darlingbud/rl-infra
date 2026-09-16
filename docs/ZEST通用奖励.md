# ZEST 通用奖励配置

实现依据：用户提供的12项公式与参数。本次不声称复现论文的全部环境、终止逻辑或训练效果。实现位于 `src/sim2real/mdp/zest.py`，配置位于 `configs/reward/zest.yaml`。

`keyframe_kuabu` 已默认选择 `/reward: zest`。其他实验可显式使用 `reward=zest`；原 `stepping` 默认仍使用原来的两项初始奖励。

## 七项追踪奖励

每项为 `weight * exp(-kappa * squared_error / effective_sigma²)`，`kappa=0.25`。各项权重均为1。

| 配置名称 | 误差 | 有效 sigma |
|---|---|---|
| `base_position` | 基座刚体原点世界系位置差 | 0.4 m |
| `base_orientation` | 基座 SO(3) 最短旋转角 | 0.5 rad |
| `base_angular_velocity` | 基座世界系角速度差 | 1.5 rad/s |
| `base_linear_velocity` | 基座刚体原点世界系线速度差 | 0.6 m/s |
| `joint_position` | 全部关节角差 | `0.3 * sqrt(n_j)` rad |
| `keybody_position` | 各 keybody 相对各自基座的位置差 | `0.2 * sqrt(n_kb)` m |
| `keybody_orientation` | 各 keybody 相对各自基座的 SO(3) 姿态差 | `0.4 * sqrt(n_kb)` rad |

数组误差使用平方和。keybody位置的分母按刚体数量归一化，不按XYZ分量数量归一化。姿态使用最短SO(3)旋转角平方，`q` 与 `-q` 等价，不对欧拉角直接做减法。

关键刚体的位置转换为 `R_base^-1 * (p_body - p_base)`；姿态转换为 `inverse(q_base) * q_body`。当前和参考各使用自己的基座位姿。基座位置仍在世界系直接跟踪，仅补上并行环境原点；不自动做yaw对齐或去除位移误差。

## 四项正则化和存活项

| 名称 | 未乘 dt 的项 |
|---|---|
| `action_smoothness` | `-0.15 * ||raw_action_t - raw_action_(t-1)||₂` |
| `joint_acceleration` | `-1e-5 * ||joint_acc||₂` |
| `joint_position_limit` | `-1.0 * sum(relu(lower-q) + relu(q-upper))` |
| `joint_torque_limit` | `-0.1 * sum(relu(torque_lower-torque) + relu(torque-torque_upper))` |
| `survival` | 未失败终止时1，否则0 |

动作和关节加速度使用非平方L2范数。raw action 是tanh、scale和参考叠加前的策略输出；reset后上一动作归零。`joint_acc` 读取 Isaac Lab 的关节加速度，当前后端使用控制步末的物理状态样本，不另算控制步平均。

位置上下限使用资产URDF限位。Go2力矩上下限为URDF `effort` 的正负值。默认 `reward.zest.torque_source=computed`，读取显式PD执行器裁剪前需求力矩；可设为 `applied` 使用裁剪后实际命令。二者语义不同，已限幅的applied torque越限惩罚通常为零，不能把computed值当作测量力矩。

存活项按 `reset_terminated` 屏蔽失败步。时间上限或非循环参考结束属于truncation，当步仍计存活奖励；这与失败终止区分处理。

## 时间步缩放

12项分别乘权重后，统一乘一次控制步长 `dt=sim.dt*sim.decimation`，再求和。`reward.scale_by_dt=true` 对ZEST是必需设置；不是乘物理子步长，不重复乘decimation。

当前 `dt=0.005*4=0.02s`。零追踪误差、零正则化惩罚且未失败时，7项追踪+1项存活得到 `8*0.02=0.16`。日志中的 `Reward/zest/<term>` 是已加权、已乘dt的当前步批量均值。

## Go2 keybody与轨迹要求

`robot.keybody_names` 初始为 `FL_foot, FR_foot, RL_foot, RR_foot`，`reward.zest.keybody_names` 引用该列表。列表可按实验配置调整，必须唯一、非空，不重复包含已单独追踪的基座。

新训练轨迹必须在 `body_names` 中包含基座和全部所选keybody，并提供对应的 `body_pos_w`、`body_quat_w`；基座线速度/角速度也从同一训练轨迹读取。仿真端按名称映射到机器人刚体，不假定文件列顺序与Isaac Lab相同。

当前只生成基座字段的最小 `sim2real-prepare-motion` 输出**不能直接用于ZEST**。需由生成器或后续FK预处理提供完整keybody状态；已有正确状态时直接读取，不重复计算。缺少keybody的包在配置资源检查或训练预检时明确报错，禁止把这两项奖励静默关闭。

奖励本身不读取contact字段或接触传感器。统一轨迹协议仍保留contact数组，但可全部为 `-1`（未知），不会阻止ZEST预检。

## 使用与边界

```bash
sim2real-config experiment=keyframe_kuabu
sim2real-train --preflight experiment=keyframe_kuabu \
  robot.asset_manifest=assets/robots/go2/NEW/asset_manifest.json \
  motion.bundle=assets/motions/keyframe_kuabu/training-v1
```

上述资源路径是占位示例。奖励不包含足端接触、腾空、直立或跨步专用shaping。

此次仅切换奖励，kuabu任务原有低高度/倾斜失败和超时规则仍有效。没有新增论文中的接触力过大、偏离参考过远终止，因为当前没有明确阈值；要用于翻滚/后空翻等动作，还必须单独调整任务终止条件，不能仅靠换奖励得到动作通用性。

测试覆盖12项数值、dt一次缩放、维度归一化、基座相对变换、SO(3)符号与跨π行为、非平方范数、限位越界、存活mask及缺少keybody的预检拒绝。GPU环境中的实际奖励读数和训练效果仍待服务器验证。
