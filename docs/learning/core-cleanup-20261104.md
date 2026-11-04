# 核心实现与测试清理（2026-11-04）

本次按要求同时精简测试、旧配置和兼容分支。清理基线为 `f05b404`。核心任务仍覆盖 Mimic PPO、SuperMimic、AMP；当前 Go2/IsaacLab、Go2/Warp、G1/Warp、CPU 导出评测等实现保留。此前停止的两个远端训练没有重启，远端冻结源码、日志和 checkpoint 未修改。

## 删除的过时部分

- 删除93个配置文件，包括整个旧 `configs/environment/`、`configs/learning/`、`configs/infrastructure/execution/` 转发目录，以及原生接触中心、重复 standing action、重复 sampling 和 PPO public 别名配方。
- 删除 Hydra CLI 自动重写、`robot.models/asset_manifest/actuation/urdf` 等镜像字段、`action.execution_clip`、闲置 `rsi` 配置和对应 resolver。旧 group/字段直接拒绝，不再提示后自动接受。
- 删除旧网络、task、learner、replay、motion、collection、infra 导入桥接。网络构造与初始化只在 `model/network`，算法在 `learning/algorithm`，IsaacLab 输入适配在 `backends/isaaclab/control_task_adapter.py`，采样在 `environment/motion/sampling.py`。公共 CLI 命令保留，脚本指向当前实现。
- 删除导出时的旧算法/任务名迁移和缺失接口字段补写；部署包只接受当前 v4，删除 v2/v3 读取与封存分支、旧训练格式导入工具。旧 snapshot/checkpoint 不自动转换，历史工作应使用其原始冻结源码。
- 站立残差只使用 `robot.standing_joint_pos`，删除运动首帧作为站立姿态的兼容路径。动作种类统一为 `reference_residual` / `default_pose_residual`。这会拒绝旧配置，不能假定旧站立策略在新契约下可直接复用。
- 奖励函数显式接收 `termination`，删除奖励里的镜像高度/倾斜阈值及其回退。PPO 不再携带不使用的 replay/世界模型配置。

## 保留的核心验证

保留配置正反例、轨迹数据保真与命名顺序、独立 MuJoCo 关节/actuator 映射、动作/观测/奖励/终止的数值与梯度验证、实际 PPO/SuperMimic 更新、恢复契约、导出重载与 ONNX/CPU 闭环、v4 包完整性、日志和控制台回归。

删除4个阶段性验收文件：外部 HoloMotion checkout golden、固定40条 LAFAN1 下载数据测试，以及两个前重构物理审计脚本；其历史验收 JSON/文档未改写。独立的 G1 张量、HDF5、模型更新、微批梯度等回归保留。合成轨迹与任务夹具抽到 `tests/support/`，测试文件不再互相导入；移除重导出身份比较和自比较等无效断言。

Go2 all54 数据保真、位置/姿态 FK 和速度验证合并到公共标准足端配方，一次读取全部片段，不再保留旧接触中心的偏移修正测试。直接 FK 容差仍为 `1e-5 m`。CPU 评测始终使用声明的标准关键点和 `physical_tracking_v1`；失败后的观看尾部依旧屏蔽，不再按旧奖励配方切换到另一套指标。适配层持有数组副本，避免把只读 NumPy 视图交给可写 Torch 张量。

GPU 生命周期矩阵从16个组合精简为两算法的 FP32 eager 与 BF16 compile/graph 主要模式，保留 reset 前终止状态、评测 RNG 和 Go2 PD 单步检查。使用仓库内资产及 pytest 临时目录，不依赖外部 checkout 或固定日期输出。GPU 仍需 `TRACKING_GPU_TESTS=1` 显式启用；本次没有运行新的 GPU 物理验收或训练。

## 当前配置入口

资产/被动力学：`sim.robot.*`；名义控制：`robot.stiffness/damping/effort_limit/standing_joint_pos`；动作：`action.scale/clip/squash/previous_action`；终止：`termination.*`。原生 IsaacLab 的模型元数据位于 `sim.robot.models.isaaclab.*`，CPU 评测位于 `sim.robot.models.mujoco.*`；Warp 使用 `sim.robot.mjcf_manifest` 或 `sim.robot.urdf` 及明确的被动参数。

公共 Go2 主入口：`mimic_control_transition`、`ppo_go2_control_transition`、`supermimic_go2_control_transition`、`ppo_go2_warp54_mimic`、`supermimic_go2_warp54_mimic`。单片段 `supermimic_go2_ballet_steps` / `supermimic_go2_jump_forward` 继续有效。其余当前配方及模块分工见 [配置目录](../../configs/README.md)。

## 验证结果

- 默认核心回归：415 passed、7 skipped、11 subtests passed；跳过项全部为显式 CUDA 物理用例。
- CPU 只读数组边界修正及归一化定向回归：14 passed，无警告。
- 训练控制台：84 passed、2 skipped、16 subtests passed；HTTP 用例使用临时本地端口执行。
- 现存26个实验配方全部严格组合成功；新增负例确保旧入口、旧字段、失配被动参数和旧包格式不会被静默接受。
- `git diff --check` 通过。没有删除用户未跟踪的 Panda 轨迹数据。

默认命令为 `.venv-tracking/bin/python -m pytest -q`。控制台可用 `PYTHONPATH=apps/training-console/server/src:. .venv-tracking/bin/python -m pytest -q --import-mode=importlib -p no:cacheprovider apps/training-console/server/tests`。完整测试说明见 [tests/README.md](../../tests/README.md)。历史物理验收对应其原始 source revision，不能作为本次清理后新 GPU 运行的验收结论。
