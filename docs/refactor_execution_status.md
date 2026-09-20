# 重构当前状态与验收缺口

更新：2026-09-16。**目标未完成，不以局部测试代替整体验收。**
补充（2026-09-17）：已删除足端姿态奖励；当前默认 13 项、6 个跟踪核。
RSI 与 Critic 按 reward.terms 顺序共用 tracking=true 且 weight>0 的选择规则；
Critic 维度和契约通道名从配置生成，环境初始化缓存选择。当前默认维度 64/272、
稀疏维度 704/912；下文 7 核、273/913 及旧 GPU 结果保留为此前测试记录，不代表本次修改已做 GPU 验收。
其他奖励权重保留用户本地修改，最新数值见《当前奖励配置与分数解释》。
旧的逐次实施记录归档至 `backups/deprecated/docs/refactor_execution_history_20260916.md`。

## 范围和顺序

当前配置是唯一依据，不兼容旧契约；不删除资产、训练数据或检查点。
用户最新要求先完成训练，SDK/实机与完整跨后端采集验收放入后续待办。
没有启动真机、长训练、改动服务器任务或提交推送。
参考轨迹固定 50 Hz；其他帧率在训练 preflight 拒绝，不自动重采样。

## 训练主链路

| 项目 | 当前实现/证据 | 未覆盖或限制 |
|---|---|---|
| 配置 | 单一 experiment/default；结构化校验；旧奖励/观测/分组 DR 配置归档 | 仍需最终扫描残留兼容字段及外围工具引用 |
| Reward | 7 个 ZEST 核、4 正则、存活、足滑、接触力，共 14 项；公式单测和 GPU rollout | 尚无收敛或实机效果结论 |
| RSI | bin_length指定每bin帧数（默认1）；bin内均匀选帧；累计tracking相似度按可执行时限归一化；EMA/温度/均匀混合；状态保存恢复 | 改变bin长度不完整恢复旧统计；不恢复RNG和物理现场 |
| DR | 统一强度；名义参数缓存；质量/材料/CoM/PD/基座推扰/足端外力/观测噪声 | 已修正名义模型质量；完整物理验收继续 |
| 课程 | 20 次 5%；GPU 原始计数窗口；升级后重置；没有额外评估 rollout | 放宽门槛的短测试不证明真实门槛可收敛 |
| 观测 | 合并后默认 64/273、稀疏 704/913，已跑 GPU 短测 | Critic 维度依赖实际拓扑；完整性能测试仍待完成 |
| PPO/恢复 | 维护的 RSL 路径显式加载；完整恢复要求契约、课程、RSI 状态齐全 | 历史检查点不迁移；finetune 等路径仍需最终审计 |
| 日志 | TB/JSONL/console 独立；关掉纯诊断计算；课程统计和检查点保留 | 大规模墙钟与吞吐尚未正式比较 |
| 文档 | 当前训练、配置、RSI、终止、日志说明已更新；旧版本归档 | 其他历史专题尚未全部迁移 |

## 不得偏离的语义

- 足端位置：实际/参考分别用各自完整基座旋转，比较 Rᵀ(p_foot−p_base)。
  不用世界足端位置、不只去 yaw、不把参考转换到实际基座。
- 足端位置 sigma=0.1√n；七项核输出供 Critic，tracking 标记决定 RSI 相似度。
- Critic 足端速度是绝对世界速度旋转到基座，不减基座速度。
- 奖励统一乘控制 dt；接触滑动用参考 0/1 contact，过力用实际四足 Fz 向量的 L2 超出 200N 部分。
- 默认控制 50 Hz，动作基线和随后奖励取 t+dt；未来参考先按 episode 夹取，再映射循环相位。
- 完整 episode 10s=500 步；启动计时错开可缩短首段，RSI 起始帧与超时计时相互独立。
- 足端最大局部误差终止 0.08m；不单独按基座高度终止。课程跟踪门槛由终止阈值×termination_ratio生成，默认0.5：足端4cm、基座三维位置5cm、相对姿态10°，各达标比例均须 >=95%，
  另要求成功率 >=95%，默认窗口 20 次 PPO 迭代。终止样本参与计数。
- 基座世界三维位置偏差超过 0.10m、相对参考 SO(3) 姿态偏差超过 20° 均失败；绝对 roll/pitch 限制保留。
- 初始化扰动未实现；辅助wrench已实现独立开关，默认关闭，见assistive_wrench.md。

## 已修正：模型质量

证据：`outputs/refactor_smoke/physics-audit-20260916.json`；
复现工具：`tests/learning/audit_isaac_physics.py`（显式启动本地 GPU，不训练）。

URDF 总质量 16.087 kg；PhysX 实际名义质量 19.361102 kg，约增加 20.4%。
front_camera、imu、radar 各由零变为 1kg，八个 calflower 附属链接合计多出约 0.274102kg。
修正前 merge_fixed_joints=false，零质量独立链接触发加载时的质量/惯量补入。
还存在部分 visual 引用警告；短训练成功不能据此宣称模型动力学正确。

用户已确认修复。对照本机 unitree_rl_lab，采用其继承的 merge_fixed_joints=true，
不自建折叠逻辑；源 URDF 四足 dont_collapse=true，资产哈希未变。
`outputs/refactor_smoke/physics-audit-merged-20260916.json` 实测总质量 16.087000187 kg，
31 个刚体、27 个形状，四足均保留；加载惯量有限且正定。
补充 `physics-audit-merged-fk-20260916.json`：首帧 reset 后四足位置与参考的最大偏差
为 1.21e-7 m，FK/足端标识检查通过。
默认 Actor 64 / Critic 273；旧拓扑检查点不能直接 full 恢复。
`runs/default/merged-physics-smoke-20260916/` 完成 16 环境、4 步/轮、2 轮 GPU 训练，
测试覆盖关闭课程直接使用满强度 DR，三种日志关闭，检查点正常保存。
短测不证明策略收敛；仍有视觉引用警告，完整碰撞/渲染验收尚未完成。
视觉警告已单独对照：直接加载本机旧项目 UNITREE_GO2_CFG、使用新转换缓存，
同样出现 14 个 unresolved visuals 节点（12 个 rotor、Head_upper/Head_lower）；
这些节点在同一源 URDF 中均没有 visual 元素，并非重构新增的丢失网格。
对照日志 `/tmp/rl-infra-original-visual-audit.log` 是临时诊断证据；不代表已做完整渲染验收。

## 本地短测试产物

当前代码回归：env_isaaclab 中运行 tests（仅把需要 MuJoCo 的 training_mjcf 文件留给
m2kdr），238 passed、20 skipped、57 subtests passed；m2kdr 中 training_mjcf 此前 2 项通过。
跳过项不是完成证据，不以该结果宣称延期的 SDK/实机/采集链路已经验收。

以下均为少量环境、极少迭代，不是长训练或策略收敛证据：

- 合并后当前配置：`merged-sparse-course-20260916` 使用 4 环境、4 步/轮、2 轮，
  Actor 704 / Critic 913；仅测试覆盖 episode 0.04s、统计窗口 1、通过比例 0，
  课程由 0 升至 2。仅 JSONL 开启，课程事件记录每轮 16 个环境步、8 个 episode。
- `merged-sparse-resume-20260916` 从该 model_1 新进程 full 恢复，追加 1 轮保存 model_2，
  completed_iterations=3、课程第 3 级、契约 hash 完全一致；检查点包含 RSI 状态。
  前一次非零 RSI 帧在新检查点中全部保留。正式门槛和 10s 默认时长未改动。

下面是修正模型拓扑/清理配置之前的历史短测记录，不作为当前恢复输入：

- `runs/default/ppo-diagnostics-off-smoke-20260916/`：当前 schema，16 环境、4 步/轮、2 轮，
  三日志关闭，model_1 正常保存。循环含保存约 0.604s，关闭前总计约 6.796s。
- `runs/default/course-upgrade-smoke-20260916/`：4 环境、4 步/轮、2 轮；测试覆盖将 episode
  改为 0.04s、窗口改为 1、通过比例改为 0，model_1 保存第 2 级及 14 个已更新 RSI 帧。
- `runs/default/course-resume-smoke-20260916/`：新进程完整恢复，追加 1 轮后 model_2 为第 3 级；
  原 14 个 RSI 帧保留，已更新帧增至 22，恢复前后契约 hash 相同。
- `runs/default/finetune-course-smoke-20260916/`：新进程 finetune 加载第 2 级课程，
  重新初始化环境后追加 1 轮，model_0 保存第 3 级；新阶段 completed_iterations=1。
  只验证课程加载/reset/保存路径，通过门槛仍为短测覆盖值，不证明默认门槛可收敛。
- `runs/default/sparse-full-dr-pulse-smoke-20260916/`：当前 schema 稀疏观测，Actor=704、Critic=924，
  4 环境、4 步/轮、2 轮满强度 DR。仅测试覆盖关闭课程（直接满强度）并将基座/足端外扰间隔
  缩至 0.02s，默认配置不变。Critic 保存的归一化统计显示强度均值为 1、基座推扰和足端外力
  维度存在非零统计，证明短测试中确实出现扰动观测；不代表动力学模型已修正或收敛。
- `runs/default/sparse-full-dr-resume-smoke-20260916/`：上述当前稀疏检查点在新进程 full
  恢复后完成第 3 轮、保存 model_2，契约 hash 一致；包含关闭诊断缓存后的 reset 路径。
  本轮训练/配置回归 144 passed、33 subtests passed。
- 早期短测产物可能含已删除字段；保留为历史证据，不兼容修补，不作为当前可用发布包。

## 耗时原则及已实现优化

配置/FK/模型检查只在启动阶段；无逐步物理参数读回。
零级初始 DR reset 跳过 CPU 编号搬运、随机采样和脉冲初始化；仍保留降回零级的恢复路径。
奖励与 RSI 选择在初始化解析；空 RSI 更新不分配统计直方图。
完整恢复只读检查点一次。数值检查按设备汇总，失败时再定位具体张量。
恢复文件存在性/非空、finetune 接口及必要配置的轻量预检已前移至 FK 和仿真启动之前；
不重复反序列化张量。实际拓扑和检查点状态仍须 restore 验证。
日志关闭跳过环境诊断、振幅缓存、PPO explained variance、日志 KL/clip fraction、
裁剪后梯度范数及日志标量回传；保留自适应 KL、归一化、损失、裁剪和 NaN/Inf 检查。
固定随机种子 CPU 测试要求日志开关前后模型、优化器和学习率零容差相同。
`training_result.json.wall_clock` 使用阶段边界 CPU 单调时钟，不加入额外 CUDA 同步。
CPU 奖励微基准曾测得 0.9207→0.4630ms，不能外推整轮或大规模训练速度。
已从环境计算入口删除被精简输出丢弃的冗余统计：重复 episode RMS/周期计数、逐足达标率、
力矩/原始动作绝对值均值、EMA 快照等；不再先归约/读回 CPU 后过滤。
全部日志及采集关闭时也不分配或重置 episode 回报/最差足端误差诊断缓存。

## 剩余工作

最近恢复路径修正：finetune 加载课程后立即重置环境，使新 episode 的物理参数与恢复等级一致；
不加载课程则不额外 reset。配置前置拒绝无效 finetune 开关组合；校验采用当前轨迹关节顺序。
已删除未使用的 base_contact_use_history 开关；接触终止固定读取当前接触力。
已删除旧世界基座位置、相对姿态、重力投影和单独足高终止字段，配置覆盖这些字段会报错，
不再出现训练接受参数却忽略的情况。MuJoCo 诊断移除对应旧分支，改用当前接触、绝对
roll/pitch、基座速度及各自完整基座局部足端误差，参考采样对齐 t+dt；仍不因超阈值终止。
该配套修改不等于完整 sim2sim 验收，最终导出包和闭环验证仍在后续待办。
roll/pitch 和基座速度阈值改为必填正数，空值/非有限值在启动前拒绝；
配置及终止相关回归 22 passed、29 subtests passed。

1. 模型合并后的进一步物理/碰撞与视觉引用核验。
2. 训练最终逐项审计：残留配置字段、统计计时、异常路径、当前稀疏观测与恢复短测。
3. 在最终模型确定后进行有代表性的短性能检查；不把微型测试当作服务器吞吐结论。
4. 训练优先部分完成后，再按用户安排迁移/验收导出、Isaac 播放、MuJoCo、SDK 与采集接口。
   实机只审查代码和离线验证，不启动真实运动。
5. 同步剩余文档与脚本，最终按完整需求验收，不能仅凭 pytest 全绿结束目标。
