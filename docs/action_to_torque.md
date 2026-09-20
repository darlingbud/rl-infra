# 动作到力矩（2026-09-18）

新默认动作配置为 `learning/action/residual_direct.yaml`。仅影响后续按默认配置启动的任务；
已经运行的任务、旧检查点的配置快照不被修改。

## 训练链路

1. Actor 给出高斯分布均值和标准差，PPO 使用 `a ~ Normal(mu, std)` 的采样。
2. 不做 tanh、不裁剪动作、不裁剪目标关节角：`q_target = q_ref(t+dt) + scale * a`。
3. 显式 PD 计算未限幅的需求力矩。当前只设置位置目标，速度目标保持零，
   因此为 `tau_computed = Kp*(q_target-q) - Kd*dq`，不是跟踪参考关节速度的 PD。
4. `ideal_pd` 执行器按 `robot.effort_limit` 静态限幅，得到 applied 力矩，不使用力矩—转速包络。
5. 仿真仍有模型的物理关节约束；去除目标角裁剪不等于删除物理限位。

默认 scale=0.25，PD 为 hip/thigh 20/1、calf 40/2。
关节 armature 为 hip/thigh 0.01、calf 0.02 kg·m²，由 Isaac Lab 执行器写入仿真。
这是附加关节惯量，不改连杆质量、PD 或力矩上限；同动力学 MuJoCo 验证也读取此配置。
原生 MuJoCo 模型验证保留自身 armature，不强行对齐。
默认关节静摩擦/库伦摩擦系数为0，Isaac Lab执行器的动摩擦、黏性摩擦也显式设为0，
不继承资产中的非零值。同动力学MuJoCo模型的frictionloss原本为0。
原生MuJoCo模型保留自身动力学；足地接触摩擦、摩擦域随机化和PD的Kd不变。
scale 是增益，不是残差角上限。例如 scale=0.25、a=4，残差为 1 rad。
支持 scalar 或 hip_joint/thigh_joint/calf_joint 的映射，按 joint_names 解析。
训练时 scale 张量只在初始化构造一次。

验证/导出依旧使用确定性均值 mu，而不是主动增加探索采样。
旧的 residual_tanh 配置和旧模型的动作语义保留，不能拿新链路直接替换旧模型的后处理。

## 当前越界正则化

- **实际关节角软限位惩罚**：`-1.0 * sum(max(q_soft_min-q,0)+max(q-q_soft_max,0)) * dt`。
  `center=(hard_min+hard_max)/2`，`half=(hard_max-hard_min)*0.9/2`，软范围为 `[center-half,center+half]`。
  `robot.soft_joint_limit_factor=0.9` 只决定新默认链路的惩罚边界，不裁剪 q_target，不改变物理硬限位。
  不是把上下限分别乘0.9（对于不对称范围那样会移动中心）。
- **目标角 q_target 越界惩罚：没有**；本项只读取实际 q。
- **原始动作幅度惩罚已停用（weight=0）**：保留 `mean(max(abs(a)-3,0)^2)` 定义，不贡献奖励。
  它是在乘 scale 前计算，不是角度限位，也不是硬裁剪。
- **力矩越界惩罚**：`-0.1 * sum(max(abs(tau_computed)-0.9*tau_available,0)) * dt`。
  `joint_torque_limit.parameters` 为 `{limit_source: actuator, soft_limit_factor: 0.9}`。
  当前读取 ideal_pd 执行器的静态 effort_limit，由 robot.effort_limit 覆盖模型 effort。
  dt=0.02，所以单个关节超过阈值 10 N·m 时，该项单步贡献为 -0.02。

新默认配置已去除动态包络参数，力矩上限不随速度和方向变化：
hip/thigh 静态上限23.5 N·m、惩罚阈值21.15 N·m；calf 静态上限45 N·m、惩罚阈值40.5 N·m。
`Control/torque_limit_fraction` 比较静态上限100%，用于记录需求力矩饱和比例。
模型的独立速度限值仍保留。旧导出模型仍按自身快照选择旧执行器，不追改旧模型动力学。

## 实机边界

本次不修改实机 `_safe_target` 的最终安全裁剪，也不移除通信/速度保护或执行器限制。
所以无裁剪训练链路与现有实机安全输出仍有区别；部署此类新模型前应单独核验，
不能把训练动作配置改变视作实机安全链也已修改。未启动实机测试。
