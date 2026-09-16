# Critic 域随机化特权观测

选择 `experiment=bst_cross_leg_wbto_dr_privileged`，并指定
`train.checkpoint=/完整路径/model_N.pt`。通用观测配置为
`observation=stepping_mimic_dr_privileged`。现有实验不会自动改用新接口。

Actor 仍为原来的 690 维；Critic 在原观测基础上增加 106 维当前信息，
不重复堆叠历史。原 Critic 的无噪声真实状态仍保留。

| 特征 | 内容 |
| --- | --- |
| dr_mass | 总质量/名义总质量、基座质量倍率 |
| dr_com | 基座局部质心 xyz 偏移，m |
| dr_material | 各碰撞形状实际静摩擦、动摩擦、恢复系数的平均值 |
| dr_kp / dr_kd / dr_strength | 各关节实际采样的增益与力矩上限倍率 |
| dr_encoder_offset / dr_target_bias | 各关节编码器偏置、目标偏置，rad |
| dr_delay / dr_tau | 量化后实际延迟、目标滤波时间常数，s |
| dr_filtered_target / dr_previous_target | 执行器命令滤波与延迟缓冲状态，rad |
| dr_push_remaining | 距下一次速度扰动的剩余时间，s |
| dr_noise_amplitude | 当前噪声幅度，顺序见 policy/privileged.py 的 NOISE_ORDER |
| dr_push_bounds | 当前 x_min、x_max、y_min、y_max 速度扰动范围，m/s |

质量和材质是汇总特征，不是所有刚体/碰撞形状的完整参数向量；
目前不包含随机扰动的未来采样结果。速度扰动采用现有实现：重设速度分量，
不是外力或速度增量。Critic 同时读取扰动后的真实基座速度。

物理参数在 reset 写入仿真时缓存；升级课程后，未重置环境继续报告自身旧参数。
关节向量按 policy joint_names 顺序排列。所有特征使用现有 Critic running normalization。
Actor 禁止选择 dr_* 特权项。无 DR 播放时特权槽置零，播放只使用 Actor 输出，
此时 Critic 输出不能作为有效价值诊断。

## 旧检查点迁移

`train.finetune_reset_critic=true` 仅在 finetune 分支生效：严格检查旧 Actor
与动作接口，继承 Actor、Actor normalization 和探索标准差，重新初始化 Critic
及其 normalization；不允许同时加载旧优化器。它不是保留旧价值函数的输入层扩展，
开始时需要重新学习价值估计。新实验默认开启该选项。

新接口训练后的同配置完整恢复使用 `train.resume_mode=full`，照常恢复 Critic。
BST 配置显式保留服务器第一阶段的目标限位语义 `clip_target_to_limits=true`。

验证包括 CPU DR 适配器（实际参数、关节映射、局部重置与课程升级后缓存）、
观测尺寸/Actor 隔离，以及使用本地 BST 第一阶段检查点确认迁移前后 Actor 输出逐值一致。
尚未进行新接口的 Isaac Lab GPU 训练验证，也未自动重启服务器任务。
