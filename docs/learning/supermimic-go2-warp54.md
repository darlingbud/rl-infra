# Go2 Warp SuperMimic 配置与验证

> 本文保留早期源码快照的配置与物理验收历史，其中旧的 `supermimic_go2_warp54` / 原生接触中心入口已删除。当前使用 `supermimic_go2_warp54_mimic`、`ppo_go2_warp54_mimic` 和 `supermimic_go2_warp54_mimic_smoke`，统一标准足端与公共任务。当前配置规则见 [核心清理记录](core-cleanup-20261104.md)，物理证据按其原始提交读取。

`supermimic_go2_warp54` 将已核对 HoloMotion 的 G1 学习流程适配到 Go2，使用用户确认的 Board54 参考轨迹、MuJoCo Warp、10 帧历史和 10 帧未来参考。旧的 `supermimic_go2_expert54` 仍是 Isaac Lab 单帧配置。

## 配置与数据

- 正式入口：`configs/experiment/supermimic_go2_warp54.yaml`。
- 有界 smoke：`configs/experiment/supermimic_go2_warp54_smoke.yaml`。
- 数据：`assets/motions/board_actions54/dataset_manifest.json`，54 条完整动作、18,477 帧、50 Hz。
- 机器人：`assets/robots/go2/mujoco_grounded/asset_manifest.json`，加载已校验的原生 `model/scene.xml`；保留MJCF的惯性、关节限位、碰撞、接触参数、16个外观网格和材质。

参考库按关节名从原始 FR/FL/RR/RL 顺序重排到模型的 FL/FR/RL/RR。保留原始关节位置、关节速度和基座速度；仅进行配置声明的初始 XY 与 yaw 归一化，同时旋转世界系速度。参考刚体位姿与速度使用同一机器人 FK 计算。没有拼接、插值、裁帧或循环跨越片段；四足接触估计不作为实测接触力监督。世界模型的动作和状态转移来自真实物理 rollout。

## 网络与更新

| 项目 | Go2 配置 |
| --- | --- |
| Actor 单帧观测 | 42 维：q−q_default−offset、qd、机体系角速度、投影重力、上一执行动作 |
| 历史 | 10×42＝420 维，reset 重复首帧 |
| 未来参考 | 10×39＝390 维；每帧 dp3、旋转6、线速度3、角速度3、q12、qd12 |
| 编码器 | 390 → 2048 → 1024 → 512 → 256 → 32，latent 用 tanh |
| 解码器 | 452 → 2048 → 1024 → 512 → 256 → 12 |
| 世界模型 | 65 → 2048 → 2048 → 2048 → 36，LayerNorm＋SiLU |
| 世界模型输入 | 不变状态37＋动作12＋物理上下文16 |
| 世界模型输出 | dp3、d旋转3、dv3、dw3、dq12、dqd12 |
| Critic | 479 → 256 → 128 → 1，包含基座／四足跟踪误差与未来参考 |

其余网络宽度、归一化、优化器和学习节奏继承 `supermimic_g1_holomotion`：4096 环境，Replay 1000 向量步，先采样64步，再500次仅世界模型事件；UTD 0.4，每事件10批×2048段×8步；Actor4096起点×32步、microbatch512、每事件更新一次；Critic5epoch×4minibatch。LR0.0002、gamma0.99、lambda0.95。BF16 MLP、torch.compile 和 Warp 图捕获均启用。默认训练预算7200秒，checkpoint每900秒、完整片段评测每1800秒。

## 2026年11月3日旧快照的物理与奖励选择

名义 PD 按 hip/thigh/calf 分别为 Kp20/20/40、Kd1/1/2；力矩上限23.5/23.5/45 Nm，armature0.01/0.01/0.02。库仑摩擦力矩0.25/0.15/0.90 Nm，与 `go2_default.yaml` 的 MuJoCo 参数一致。

默认关节姿态每腿为0/0.8/−1.5 rad；残差尺度0.125/0.25/0.25 rad，与旧 Go2 默认姿态残差配置的尺度一致。执行公式为 `q_default + offset + scale * clip(raw_action, -20, 20)`，沿用 G1 的原始动作语义，不施加旧配置的 tanh。想象动作保持源实现的无裁剪路径。

跟踪刚体为 base 与四足。考虑 Go2 尺寸，身体位置奖励尺度从 G1 的0.3m改为0.1m，根位置尺度从0.3m改为0.15m，高度误差终止阈值从0.25m改为0.15m。其他奖励项、动作变化和软关节限位正则保持源公式。当前继承源实现的 reset 噪声、摩擦／关节零偏／COM 随机化范围，尚未用 Go2 长训练校准。

## 运行

```bash
.venv-tracking/bin/python -m rl_infra.cli.train --preflight experiment=supermimic_go2_warp54
.venv-tracking/bin/python -m rl_infra.cli.train --run-name go2-warp54-smoke experiment=supermimic_go2_warp54_smoke
.venv-tracking/bin/python -m rl_infra.cli.train --run-name go2-warp54-2h experiment=supermimic_go2_warp54
```

smoke 保留完整网络、BF16、图捕获、历史10、未来10和H32；仅将环境数／WM批量／Actor批量减为8，microbatch4、Replay64、预热12、仅WM事件2，总算法事件4。默认关闭 torch.compile；覆盖 `execution.compile=true` 可验证编译路径。

## 2026年11月3日验证

本地 RTX4060 8GB 使用54条真实参考完成非编译物理 smoke：22向量步、176真实transition、40次WM优化、2次Actor优化、40次Critic优化。物理容量溢出和求解迭代限制计数均为0；初始与最终54片段评测完成，checkpoint、世界模型诊断、TensorBoard及TorchScript导出均生成。Torch峰值分配约1.19GiB，不含Warp独立分配。

初始随机策略即有100%片段完成率、归一化回报约0.608，说明这套Go2动作在当前高度／倾斜终止条件下可以靠站立运行到片段结束。完成率不能作为动作跟踪成功率；应结合归一化回报、基座／足端误差和回放判断。两次Actor更新不构成收敛验证。正式4096环境规模和长期收敛尚未验收。

CPU 配置、算法、数据与独立 HoloMotion 源码对照共166项通过，22项 opt-in 测试跳过；另显式执行 G1 SuperMimic／PPO 两项真实 GPU 生命周期回归，均通过。启用 torch.compile 的 Go2 smoke 同样完成40次WM、2次Actor、40次Critic更新，物理容量溢出与求解迭代限制均为0，TorchScript CPU 对齐最大误差为0。episode-boundary 恢复后继续5向量步，新增20次WM、2次Actor、40次Critic更新；Replay旧尾部切断标记和Actor观测归一化计数216均核验通过。首次WM编译更新36.5秒、首次Actor／Critic编译更新43.2秒；该小规模测试不能作为4096环境吞吐基准。既有服务器 G1 长训练使用独立源码快照，不受本地修改影响。新导出仍是双输入 TorchScript 推理接口，尚非 lowlevel-runtime 的 Go2 动作部署包。

## 2026年11月4日 Go2 Mimic 奖励实验

新入口为 `supermimic_go2_warp54_mimic`，smoke 为 `supermimic_go2_warp54_mimic_smoke`。嵌套 `reward.mimic` 直接组合 `configs/task/reward/mimic.yaml`，计算复用 `learning/reward/tracking.py`；此前的 G1 和 Go2 原配方保持原默认行为。

恢复基座位置3、姿态3、关节位置1.5、四足局部位置3、存活1；恢复动作差L2、加速度L2、90%执行器软力矩限位和软关节位置限位惩罚。有效指数尺度分别为位置0.1m、姿态0.2rad、关节RMS0.2rad、四足四次方均值0.02m。关闭的基座速度、关节速度、动作幅度和接触惩罚仍为0。正奖励上限为每步0.23，完整片段评测和课程归一化使用这一分母，不能直接与旧配方0.1分母下的回报比较。

真实仿真与想象奖励共用前后状态：加速度为控制步关节速度差除以0.02秒；computed torque 为控制步末状态重建的未饱和PD需求，包含实际关节零偏上下文。这与旧 PhysX 的末物理子步缓存量存在时序差异，不宣称逐数值完全复现。没有将零接触力当作监督；缺少接触力时禁止开启接触惩罚。

本实验仍使用默认姿态残差动作，不改为旧 Mimic 的参考关节残差。想象动作也裁剪到执行端的±20，使模型输入、历史上一动作和重建PD一致。这是显式的Go2实验变化，HoloMotion原实现仍使用无裁剪想象动作。

`algorithm.bound_bootstrap=true` 仅限制 Actor 末端 bootstrap 和 Critic lambda-return 中的价值输入上界，不限制 Critic 回归预测，不截断负价值。上界来自 `max_step_reward/(1-gamma)=23`。HoloMotion源 `imagination.py` 原本直接使用未限制的Critic值；本实验针对旧运行出现的上千价值过估计加入保护，默认关闭以保留源对照。日志新增原始价值均值／最大值／越界比例，并记录各奖励分项。保存间隔1800秒，评测仍1800秒，训练预算7200秒；旧运行与checkpoint保留。

新配方验证：CPU回归167项通过、27项可选测试跳过；显式指定固定HoloMotion源码的独立对照3项通过。本地RTX4060编译版完整网络smoke完成22向量步、176真实transition、40次WM、2次Actor和40次Critic更新；初始／最终54片段评测、完整checkpoint和TorchScript导出均完成，物理容量溢出及求解迭代限制为0。该短测验证执行链路与有限数值，不代表新配方已收敛。


## 当前 Go2 原生 MuJoCo 模型配置

从本次修改起，Go2 Warp默认要求 `robot.mjcf_manifest`，拒绝以Isaac Lab URDF回退。`configs/robot/go2_reference.yaml` 明确声明MuJoCo模型、PD、力矩上限、armature、库仑摩擦、默认姿态和动作尺度；仿真、奖励的PD需求重建与动作映射读取同一份配置。模型的原生质量、惯量、关节限位及接触几何不从Isaac Lab导入。

`configs/sim/mujoco/go2_warp.yaml` 使用2ms物理步长、10个子步构成20ms控制步、implicitfast、pyramidal、20次求解和10次线搜索。原生模型含1mm接触margin；Warp3.16对启用NATIVECCD/MULTICCD的部分几何对不支持非零margin，所以本配方显式关闭这两项，保留margin。已有G1 HoloMotion源对照入口仍独立保留，不将其宣称为新的Go2原生配方。

原生足端接触坐标位于各calf的 `[-0.002,0,-0.213]`，与历史URDF足端原点有2mm偏移。载入时添加无质量的命名足端坐标体，参考与实际FK统一使用此坐标；测试显式转换原始轨迹足端坐标后进行严格对照，并与MuJoCo自身FK核验。单动作入口使用Board54目录内的独立单片段manifest，无需复制原始轨迹。

checkpoint记录原生MJCF、包含的XML、网格、资产manifest及控制／求解器配置的身份。旧URDF运行的checkpoint与新物理配方不同，不作无检查的断点续训。已启动的服务器任务继续使用各自固定源码快照。

原生模型验证：最终CPU跟踪回归（显式启用固定HoloMotion源码对照）183项通过、22项可选测试跳过。编译版完整网络GPU smoke完成22向量步／176真实transition、40次WM／2次Actor／40次Critic更新，初始与最终54片段评测、checkpoint、TorchScript导出成功，容量溢出为0。8个训练环境中5个曾记录普通线搜索迭代上限（bit1024），没有非有限值或容量溢出；仍需正式规模和长期稳定性验证。

## 当前 Go2 参考姿态残差动作

Go2各Warp配方默认组合 `configs/model/action/reference_tracking_residual.yaml`，`action.kind=reference_pose_scaled_residual`。按原Mimic的 `_pre_physics_step` 时序，动作作用于 `[t,t+dt]`，使用下一控制帧参考作为PD基线：`q_target=q_ref(t+dt)+context_dq+scale*clip(raw_residual,-20,20)`。零残差跟随参考姿态，不回到默认站姿；动作尺度、硬裁剪、PD和其余网络／更新参数沿用当前Go2配置，没有引入tanh或目标角投影。

策略仍输出12维原始残差，执行残差被记录进Replay及历史上一动作；动作平滑惩罚只作用于残差差值。世界模型原本的65维输入宽度保持不变，但其控制特征改为 `a_wm=executed_residual+(q_ref(t+dt)-q_default)/scale`，因此 `q_default+context_dq+scale*a_wm` 与真实PD目标完全相同。Replay采样拟合时显式携带原始帧索引；输入归一化、拟合、想象及误差诊断共用相同转换，不能将残差直接传入世界模型而省略参考基线。

奖励在物理步末重建PD需求时使用同一目标参考帧。导出接口将输出标记为 `raw_reference_residual`，声明 `reference_frame_offset=1` 和目标公式；调用者必须拥有对应下一帧参考。G1历史源对照仍保持默认姿态残差；正在运行的旧服务器快照不会被本地动作协议改动隐式切换。旧动作含义的世界模型／Replay不作无校验续训。

参考残差协议验证：CPU回归（含固定HoloMotion源对照）187项通过、23项可选测试跳过；另单独启用真实Warp单步验收1项通过，验证下一帧PD目标、奖励力矩与世界模型等效控制相同。完整网络编译版smoke完成40次WM、2次Actor、40次Critic更新，初始／最终54片段评测与导出成功；容量溢出0，8个环境中5个仍记录普通线搜索迭代上限。短测不代表长期收敛。

## 4096 环境接触稳定性修复

首次原生MJCF单动作正式启动，在第一个带随机重置的采样步出现非有限物理状态，尚未进行优化。保留失败运行及初始评测记录。4096环境固定种子对照复现：原生 `impratio=100` 首步18个环境非有限；增加求解迭代仍失败，改变CCD也失败。仅改为 `impratio=1` 后，同一重置与初始策略连续256向量步（1,048,576个真实transition）均有限且无容量溢出。接触维数、原生几何、摩擦和自碰撞保留；普通线搜索迭代上限仍有记录。此配置修复针对Warp批量接触求解的数值稳定性，不构成长训练收敛证明。
