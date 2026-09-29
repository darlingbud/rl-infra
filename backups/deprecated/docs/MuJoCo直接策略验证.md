# MuJoCo直接策略验证（已归档，不可用）

> **2026-09-23 归档：本入口不可用。** `scripts/sim2sim.sh` 已移到
> `backups/deprecated/scripts/sim2sim.sh`，默认拒绝运行。
>
> 原因：这套 MuJoCo 物理栈与训练（Isaac Lab）和实机（Unitree SDK + 官方 unitree_mujoco）
> 都不等价，不能用于判断策略是否可上真机。同一策略、同一时间窗：SDK 链路
> `joint_rms≈0.03–0.05 rad`，本入口 0.10–0.27 rad；修正物理步长（0.004→0.002 s）后
> `--dynamics-model training` 不再摔倒，但 `native`（关节阻尼2.0/摩擦0.2）仍在约 6.3 s 摔倒。
>
> 替代入口：`scripts/onnxplay.sh`（SDK 仿真，与实机同链路）、`scripts/onnxreal.sh`（真机）、
> `scripts/play_motion.sh`（参考轨迹运动学播放）。详见 `backups/deprecated/README.md`。
>
> 以下内容保留为历史记录，含归档前的实测数据，不作为当前验证依据。

原入口（已归档）：`scripts/sim2sim.sh EXPORT_DIRECTORY`。这是物理闭环策略验证，不是 `play_motion.sh` 的运动学参考播放，也不是SDK/DDS验证。

```bash
cd /home/donquiheto/work/sim2real/refactor
./scripts/sim2sim.sh imports/server9/kuabu_freebase_stepping_dr_grouped/freebase-stepping-dr-grouped20-gate60-env10240-10000/model_3900/export
```

无界面测试：在命令后添加 `--headless --duration 30`。默认带窗口，运行30秒；超过训练失败阈值继续仿真，不终止、不自动重置。`--start-frame 70`选择起帧，`--speed 0.5`仅改变GUI播放速度，不改变控制时间步或参考相位。

## 同场景参考幽灵（查看用）

```bash
./scripts/sim2sim.sh EXPORT_DIRECTORY --show-reference --loop-mode repeat --loop-stationary-s 0.0
```

`--show-reference` 在同一个 MuJoCo 场景里多画一份**参考幽灵**（半透明、无碰撞、无执行器），两种 `--dynamics-model` 都支持：`native` 的机器人在被 include 的 `go2.xml` 里，直接取该文件；`training` 的机器人、地面和灯同在一个 worldbody 里，改为从同一文件剪掉非机器人节点后重建副本，避免把第二块地面附进世界体（只有 `ghost_` 前缀的几何体会被置为不碰撞）。
它与策略机器人共享同一世界坐标系与同一仿真时钟：每个控制步把参考基座位姿与参考关节角写进
幽灵，再刷新运动学后一起绘制，所以两侧在同一时刻对齐，可以直接看出策略"慢了、偏了、落地姿势不对"。
这比同时开两个窗口（参考播放 + SDK 闭环）可靠——那两个是两套模型、两个时钟，起点也对不齐。

- 幽灵只是显示：`contype/conaffinity = 0`、材质关闭、状态逐步覆写；它不参与接触求解，
  也不改变策略机器人的执行器接口（`nu` 仍是 12）与关键帧布局。
- `--loop-mode` / `--loop-stationary-s` 与 SDK 查看入口同款：只改被重放的参考与运行时钟，
  导出包、保存的配置和训练契约都不动，偏离写进 `result.json` 的 `viewing_override`。
- 非闭合轨迹（例如 `dance1_22_13`）强制 `repeat` 会被拒绝，仍按一次性片段播放。

## 环境与输出

- `env_isaaclab`：首次将原 `policy.pt` 转换为 ONNX，包含训练时归一化。结果写入原目录旁的 `export_onnx`，不覆盖TorchScript导出。
- `m2kdr`：MuJoCo、NumPy、ONNX Runtime执行闭环，不import Torch、Isaac Lab或宇树SDK。
- 解释器可通过 `SIM2REAL_EXPORT_PYTHON` 和 `SIM2REAL_MUJOCO_PYTHON`指定；默认使用 `$HOME/miniconda3/envs/` 下现有环境，不自动安装依赖。
- 每次运行先校验文件哈希，再用batch=1/7/32的固定样本比较ONNX与TorchScript输出。不重复归一化。
- CSV和JSON写到 `runs/<保存的实验名>/sim2sim-<UTC时间>/`，也可用 `--output 新目录`指定。目录不覆盖。
- 到达时长返回0；训练失败阈值仅记录，不终止。CSV记录各阈值逐步是否越界，JSON记录首次越界时间、越界步数和出现过的原因。`completed`仅表示跑满时长，不表示策略合格。关闭窗口是`viewer_closed`，不表示完成预定时长；没有自动重置。非有限数值等运行异常仍报错退出。

## 对齐范围

### 模型选择

- `--dynamics-model native`（默认）：原来的轨迹编辑器MJCF，保留其动力学差异。
- `--dynamics-model training`：训练URDF同源模型，资产为 `assets/robots/go2/mujoco_training/`。旧模型与当前训练URDF哈希一致；沿用旧简化碰撞模板，从当前URDF重新写入完整惯量张量，避免旧特征向量转四元数的反射矩阵歧义。旧内置Kp25位置执行器替换为直接力矩电机，控制由保存配置统一处理。

```bash
./scripts/sim2sim.sh EXPORT_DIRECTORY --dynamics-model training
./scripts/sim2sim.sh EXPORT_DIRECTORY --dynamics-model native
```

同源模式每次校验来源哈希和31个有质量连杆的质量、质心、惯量，总质量16.087kg；不会根据播放效果调参。其关节被动阻尼、armature和frictionloss为0，不重复叠加PD。PhysX的关节摩擦系数0.01没有等价映射为MuJoCo固定摩擦力矩，因此不直接照抄。碰撞仍是旧转换器简化几何，接触模型及求解器仍不同，**同源不等于严格同动力学**。

结果JSON增加 `dynamics_model` 和 `training_inertial_check`。新模型使用几何体显示，不依赖旧项目运行时目录。

从保存配置读取关节顺序、Actor观测、未来参考、历史排列、默认关节偏置、控制dt、PD、残差scale/tanh、软关节限位和Go2力矩-转速包络。物理子步重复PD计算。参考在一次控制更新及误差统计完成后推进，循环无停顿。重置时使用参考位置、四元数和速度；MuJoCo自由关节四元数为wxyz，角速度初始化转换到局部坐标。

默认使用保存配置声明的MuJoCo模型、1.0g，无DR和随机初始化。误差使用世界坐标足端点；失效判断沿用基座接触、基座高度、重力投影和足端偏离阈值，不计算跨引擎总奖励。

**这是原生MJCF动力学测试，不宣称物理参数与Isaac Lab等价。** 保留MJCF关节被动damping/frictionloss/armature以及接触模型、质量惯量；被动阻尼与显式PD的Kd共同作用。报告记录这些参数。动作目标受训练软限位与MJCF限位交集约束；力矩受训练包络、训练effort和MJCF控制范围共同约束。未为通过测试而调参或更换模型。

### 物理步长

`robot.models.mujoco.timestep` 独立于训练 dt：训练 dt（`sim.dt=0.004`）是 Isaac Lab 的物理步长，
直接当 MuJoCo 积分步长会让接触求解欠采样。运行端以 `MUJOCO_MAX_PHYSICS_TIMESTEP=0.002` 为上
限——比它更细的配置值仍生效，更粗的被截到 0.002，实际值与配置请求值分别记入 `result.json` 的
`physics_dt` 与 `physics_dt_configured`。

以 `dance1_22_13`（`model_6999`）实测，其余设置完全相同：

| 设置 | `joint_rms_rad` | `foot_rms_m` | 首次`base_contact` |
| --- | --- | --- | --- |
| `training` + 0.004 s | 0.207 | 0.080 | 8.24 s（摔倒） |
| `training` + 0.002 s | **0.098** | **0.036** | 全程未触发 |
| `native`（阻尼2.0/摩擦0.2）+ 0.002 s | 0.223 | 0.088 | 6.26 s（摔倒） |

也就是说：步长修正后同源模型不再摔倒；`native` 仍会摔倒，那是它自身的被动阻尼/摩擦差异
（文档上述"保留其动力学差异"），不是步长问题——需要严格可比时用 `--dynamics-model training`。

## 首次结果（2026-09-09）

`model_3900`：ONNX最大绝对误差约1.31e-6；初始足端FK差异约2mm；首次测试在0.54秒触发足端位置阈值并停止。此后已按用户要求改为仅记录越界、继续运行。脚本及推理链路通过检查，不代表模型通过sim2sim稳定性验证。不能据此直接判断真实机器人表现；后续需要核对动力学差异。
