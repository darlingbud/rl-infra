# 配置入口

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

仅接受上表中的配置目录和严格 schema。旧 group、字段及自动迁移入口已删除；未知字段直接报错。推荐写法：

```sh
rl-infra-config experiment=supermimic_go2_warp54_mimic termination.height_error_m=0.2
rl-infra-config experiment=ppo_go2_warp54_mimic
rl-infra-config experiment=mimic_control_transition model/action@action=control_transition_standing
```

引擎资产与被动力学只从 `sim.robot.*` 读取：原生 IsaacLab 的模型属性为 `sim.robot.models.isaaclab.*`，CPU 评测属性为 `sim.robot.models.mujoco.*`，Warp 为 `sim.robot.urdf` / `mjcf_manifest` / `armature` / `frictionloss`。MuJoCo 摩擦力矩与 PhysX 摩擦系数分别配置，不可互换。

旧 YAML 和 checkpoint 不自动转换。历史训练应使用其冻结的源码和配置；旧导出包 v2/v3 已不再读取，当前打包与校验只接受 v4。清理范围和验证见 [核心实现清理](../docs/learning/core-cleanup-20261104.md)。

公共 Go2 配方以 `robot/go2_nominal.yaml` 为名义控制参数唯一来源；`robot.stiffness`、`robot.damping`、`robot.effort_limit`、`action.scale` 可使用标量、按关节类型的映射或标准顺序向量。`robot.standing_joint_pos` 是标准顺序向量。两个后端实际控制器、奖励计算和导出读取同一展开结果。旧 `robot.actuation.*` 和 `robot.models.*` 字段已删除。

两个算法的公共配方都选择 `control_transition_reference` 动作组；切换为 `control_transition_standing` 使用同一机器人站立姿态。站立残差固定使用机器人定义的站立姿态。参考观测的均匀噪声半宽和目标关节速度缩放显式位于 `observation.noise_half_width` 与 `observation.goal_joint_velocity_scale`。
