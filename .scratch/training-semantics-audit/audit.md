# 四组合任务语义审计

Status: needs-info

审计基线：f1902b3；2026-11-27。仅静态读取，未运行训练。本文结论不等于真实后端验收完成。

## 入口与已有工作

`cli/train.py:43` 的 go2_shared → `learning/runtime/go2/runner.py:12` → `composition.preflight_training` → Isaac JointReferenceEnv / Warp runner → `compose_training` → `go2_shared/learner.Learner` → `go2/lifecycle.run_lifecycle`。PPO 与 SuperMimic 通过 algorithm.name 分支选择更新，不是四套独立环境。

必须复用 6e826f8 的组合重构、894d387 的共同学习入口，以及 12b23b1、f1902b3 的 Warp 日志补齐。根 ADR 0001 和 `.scratch/composable-training/spec.md` 已规定共同任务语义。原 acceptance/report.md 的四组合每组首轮只有 4 transitions，验证更新、恢复与导出，不能证明完整回合 RSI、随机化和全部指标等价。

## 复用矩阵

I-P/I-S 分别为 Isaac PPO/SuperMimic；W-P/W-S 为 Warp PPO/SuperMimic。下表两列覆盖四组合，共同学习入口使同一后端两种路线共享真实交互实现。

| 项目 | I-P / I-S | W-P / W-S | 分类及证据调用路径 |
|---|---|---|---|
| 奖励配置、分项、权重 | config.reward | 同左 | 共享配置；config/reward.py:15 校验，tracking.py:evaluate 将每项乘 weight*dt；ZEST 校验强制 scale_by_dt |
| 真实奖励公式 | joint_env.py:410 → evaluate_transition / tracking.evaluate | go2.py:445 → 相同函数 | 共享实现、后端输入适配；control_transition.py:14 共同推导加速度、PD demand，backend_native 使用引擎测量 |
| 足端奖励输入 | 原生位置/速度 | 原生位置及控制步位置差分速度 | 后端适配、数值差异；joint_env.py:439 与 go2.py:672；不能仅凭共同公式宣称输入等价 |
| RSI 初始化和采样 | joint_env.py:672 | go2.py:591 | 共享配置/采样器，重复调度；两端 adaptive 使用 AdaptiveFrameSampler，random 在联合帧空间均匀采样，first 选择联合首帧 |
| RSI 步评分 | TrackingSimilarity | 相同类 | 共享实现；sampling.py:118 用选中正权重 tracking 分项除最大值，排除惩罚 |
| RSI 回合评分 | joint_env.py:498 → episode_similarity | go2.py:648 固定除 max_episode_steps | 行为不一致；Isaac 按可用时域、动作剩余时域归一化，Warp 短动作正常结束仍受长 horizon 惩罚 |
| RSI 分桶更新 | sampler.record | 同左 | 共享实现；sampling.py:69 按轨迹边界分桶，重复桶先平均再 EMA，未访问桶不变 |
| RSI 保存恢复 | lifecycle.py:55 / :116 | 同左 | 共享实现；保存 sampler、RNG 和 vector_steps，恢复后新回合，不恢复求解器状态 |
| 随机化启动支持 | 入口拒绝，存在底层实现 | 入口拒绝 | 不支持当前共同入口；composition.py:94 选择能力，:198 检查，:319 起注册均未声明 domain_randomization |
| 随机化采样和施加 | domain_randomization.py 调用 learning/dr/sampling.sample | go2 adapter 无对应施加流程 | 部分共享工具、后端耦合实现；Isaac reset 采质量/惯量、质心、增益，材料来自64色板；step 采推力/脉冲时序 |
| 观测噪声 | dr.actor_state → actor Gaussian，critic 保留真值和参数 | 无同等实现；禁用时 context 有零值 | 不支持启用 Warp 噪声；joint_env.py:655 / domain_randomization.py:actor_state。禁用参数零值不能作为启用能力证据 |
| 失败终止 | _get_dones → ReferenceTrackingTask | terms → ReferenceTrackingTask | 共享硬终止实现；task.py:122；超时/动作末尾在后端重复调度 |
| 超时/动作末尾 | joint_env.py:373，adapter.py:138 | go2.py:482 | 重复实现，均用 motion_end_mask 和控制步时钟；边界一致性仍须真实入口验收 |
| 回合重置 | DirectRLEnv 自动 reset，joint_env.py:672 | step 显式 _reset_ids，go2.py:695 | 后端适配/重复任务调度；均从参考写状态、清动作历史、设置新 PD target；终态在 reset 前捕获 |
| 想象足端状态 | control_task_adapter.py:bodies 从 s 做 FK | go2.py:401 bodies 忽略 state，读取 xpos/xquat/_foot_velocity | 行为不一致；learner.py:393 reward 与 observation 路径受影响，预测状态混用真实缓存 |
| 想象生存权重 | adapter.py:190 软权重、temperature | go2.py:479 硬 0/1 | 行为不一致；learner.py:394 消费 survival，改变想象目标及梯度 |
| 日志聚合 | RunLogger.emit + env.metrics | TransitionLogger.emit | 重复采集/指标不一致；logging.py:45 与 :140；共享 RolloutMetrics 按元素 mean/rms/sum/max |
| 回合日志命名 | Episode/return | Episode/return_mean | 行为不一致；joint_env.py:525 与 logging.py:175；Warp 还缺公共 Sampling/Termination/Tracking 等采集 |
| TensorBoard | RunLogger.write → add_scalar | 同左 | 共享实现；logging.py:103，横轴 vector_steps，JSONL 同时记 iteration 和 real_transitions；分组过滤由共同 groups.select |
| 保存恢复与学习更新 | lifecycle、Learner | 同左 | 共享实现；learner.py:490/526 分派真实采样和学习，SuperMimic imagine 额外调用 backend.reward/survival，因此后端中的任务差异会进入学习 |

## 已确认规则

随机化在仿真之前使用共同定义、共同采样实现和语义。两端消费相同采样结果；质量、增益用相对标称倍率，位移、力、冲量保留物理单位。后端转换单位/坐标并施加。引擎可产生不同结果，尽量对齐作用方向及强度；校准映射必须显式、有依据、有适用范围和误差记录，不使用隐藏补偿。无法实现声明语义的能力启动前逐项拒绝。此前笼统的“完整补齐所有 Isaac 能力”确认已撤回，不应作为实施范围依据。

## 后续设计确认

1. 已确认采用明确奖励输入来源契约，逐步取代宽泛 backend_native 分类；缺失预测能力启动前拒绝，本轮不扩展世界模型。最终规则见 design.md。
2. 已确认：统一采用现有 episode_similarity 及分桶规则（可用时域归一化，提前失败剩余时域计零；按轨迹边界分桶，重复桶先平均再 EMA）。
3. 已确认复用 Isaac 现有软生存权重，移入共同学习模块；两端共享，真实回合仍使用硬终止。本轮不改公式。

已形成 spec 和逐张 tickets；实现仍须用户最终批准。参数支持清单、数值容差和完整公共指标清单由对应票据产出，不能视为已验收。
