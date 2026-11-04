# 配置入口与迁移

`config.yaml → experiment/<名称>.yaml → 组件 → CLI override`。所有训练入口经严格 dataclass schema 校验；未知字段、未实现的引擎组合及不兼容 checkpoint 会报错。

| 目录 | 职责 |
| --- | --- |
| `algorithm/` | PPO / SuperMimic 的目标、损失、优化器、rollout、replay 与更新调度 |
| `robot/` | 标准关节/关键点顺序、站立姿态、名义控制参数 |
| `sim/mujoco/`, `sim/isaaclab/` | 引擎与执行方式、各自 `robot/` 下的资产及物理参数 |
| `task/motion/`, `task/reward/`, `task/termination/`, `task/tracking/` | 数据/时钟、奖励输入、失败与截断、误差及统计协议 |
| `task/initialization/`, `task/randomization/`, `task/assistance/` | 起点分布、扰动项目/分布/触发、辅助力 |
| `model/observation/`, `model/action/` | 特征/历史/未来与残差动作契约 |
| `model/network/actor/`, `critic/`, `world_model/` | 网络构造；训练方法仍在 algorithm |
| `model/normalization/` | 归一化数学/统计生命周期配置 |
| `run/train/`, `run/execution/` | seed、环境数、预算、checkpoint；精度、编译、microbatch |
| `validation/`, `infrastructure/`, `experiment/` | 验收/导出、运行基础设施、组件选择与实验覆盖 |

选择引擎使用 `sim=mujoco/go2_warp`、`sim=mujoco/warp`、`sim=isaaclab/default` 或 `sim=isaaclab/reference`。这只是配置选择；可运行矩阵以 [验收与迁移记录](../docs/learning/public-task-refactor.md) 为准。算法组不包含引擎选择。CPU MuJoCo 评测使用 `rl-infra-sim2sim <ONNX目录> --sim-profile configs/sim/mujoco/cpu.yaml --headless`；实际执行 profile 单独记录，不覆盖冻结的训练配置。当前没有 CPU batched tracking 训练入口。

旧 `environment/*`、`learning/*`、`infrastructure/execution` YAML 是转发文件，不再保存另一份参数。项目 CLI 将旧 Hydra group override 映射到新 group，并输出 `FutureWarning`。推荐写法：

```sh
rl-infra-config experiment=supermimic_go2_warp54_mimic termination.height_error_m=0.2
rl-infra-config experiment=ppo_go2_warp54_mimic
rl-infra-config experiment=mimic_control_transition model/action@action=control_transition_standing
```

引擎资产和被动力学的新写入路径是 `sim.robot.*`；`robot.urdf`、`robot.mjcf_manifest`、`robot.models.*`、`robot.actuation.armature/friction` 等保留为严格的兼容读别名，CLI 旧写法会提示并迁移。MuJoCo `frictionloss` 是力矩，PhysX joint friction coefficient 是无量纲系数，不能互换。

旧训练的冻结配置/日志不重写。旧未版本化 RMS/均值不能转换为新的 `physical_tracking_v1`。公共对照配方的 foot link 原点、executed residual history 与 termination 变更属于显式契约迁移，旧 checkpoint 不自动恢复到新契约。历史配方仍保持原已有参数；旧 raw YAML 直读应改用新文件，或使用 Hydra 组合转发文件。

公共 Go2 配方以 `robot/go2_nominal.yaml` 为名义控制参数唯一来源；`robot.stiffness`、`robot.damping`、`robot.effort_limit`、`action.scale` 可使用标量、按关节类型的映射或标准顺序向量。`robot.standing_joint_pos` 是标准顺序向量。两个后端实际控制器、奖励计算和导出读取同一展开结果。旧 `robot.actuation.*` 控制字段是读别名，冲突会报错。

两个算法的公共配方都选择 `control_transition_reference` 动作组；切换为 `control_transition_standing` 使用同一机器人站立姿态。旧动作组保留历史动作/初始帧语义。参考观测的均匀噪声半宽和目标关节速度缩放显式位于 `observation.noise_half_width` 与 `observation.goal_joint_velocity_scale`。
