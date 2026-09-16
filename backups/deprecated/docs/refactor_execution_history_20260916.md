# 新契约重构历史实施记录（2026-09-16 归档）

## 当前工作顺序（用户最新确认）

参考轨迹帧率固定为 50 Hz。训练 preflight 在模型检查/物理启动之前拒绝
其他帧率，不自动重采样、不改写现有资产。控制步长仍由 sim 配置决定。

优先完成训练主链路：配置、奖励、RSI、DR/课程、观测、PPO、检查点恢复、
日志计算开关及墙钟性能验证。训练验收前不继续优化 SDK 或实机链路。

后续待办：SDK 验证、实机部署和跨后端采集/离线复算的完整验收。
已做的局部修改保留，但不将这些链路宣称为已完成。
最近的本地 Isaac 短采集播放已正常退出（6 步、0.12 秒）；
尚未完成其离线数值复算，不代表 SDK/真机验收。

## 最新核验：2026-09-16（仍未完成全链路验收）

- 实际 GPU 课程升级/恢复短测完成：`course-upgrade-smoke-20260916` 使用
  4 环境、4 步/轮、2 轮，临时设 episode=0.04s、窗口=1、通过比例=0，
  验证控制流而非学习能力；默认配置未改。model_1 保存第 2 级和 14 个已更新 RSI 帧。
  新进程 `course-resume-smoke-20260916` full resume 后再运行 1 轮，model_2 保存
  第 3 级；原 14 个 RSI 帧状态均保留，已更新帧增至 22，前后契约 hash 相同。
  三种日志关闭仍正常升级/保存；本测试不证明正常门槛下能收敛，模型质量问题仍未修正。
- 课程 JSONL/console 现在每次判定都可见，包括未升级时的窗口、成功率及两个
  门槛通过比例；不依赖 TensorBoard。复用训练已算出的事件，不新增统计归约。
  课程控制器/窗口/恢复拒绝测试 14 项通过。
- 清理已过时的“仅配置/待实现”注释；辅助 wrench 仍明确标为未实现。

- PPO 纯诊断开关已接通：由任一日志输出是否启用决定，全部关闭时不算
  explained variance、日志用 approximate KL/clip fraction、裁剪后梯度范数，
  不把各 minibatch 的日志损失/熵等读回 CPU。仍执行损失、观测归一化、
  自适应学习率所需的 KL、梯度裁剪及数值有效性检查。
- 固定随机种子的 CPU PPO 测试比较日志开/关后的全部参数、优化器状态与
  学习率，要求零容差相同；并拦截关闭状态下的纯诊断计算。
  JSONL 单独开启时现在包含 PPO/Loss 指标；TensorBoard 不重复写入这些标量。
- `runs/default/ppo-diagnostics-off-smoke-20260916/training_result.json`：16 环境、
  4 步/轮、2 轮全部日志关闭的 GPU 短训练完成，model_1 正常保存。
  循环含检查点 0.604s；短测受预热/保存影响，不据此声称吞吐提升。

- `training_result.json.wall_clock` 新增阶段计时：配置/资源检查、快照及运行库导入、
  SimulationApp、环境、runner、恢复、含检查点的训练循环及关闭前总时长。
  仅阶段边界 CPU 单调时钟，无逐步计时和额外 CUDA 同步。
- 当前 schema 的 `training-wallclock-smoke-20260916` 完成 16 环境、每轮 4 步、
  2 次迭代（三种日志关闭）：启动检查 0.761s、App 2.613s、环境 2.933s、
  训练循环含保存 0.549s，总计关闭前 7.072s。微型短测不能外推 10240 环境吞吐。
- 维护的 RSL 数值检查按设备汇总：同设备观察字段、参数和梯度不再逐张量
  同步回 CPU；仍拒绝 NaN/Inf，失败时保留具体张量、索引、上下文诊断。
- 新发现尚待处理：PPO 内 explained variance、clip fraction、梯度裁剪后范数
  等诊断仍在日志关闭时计算。环境统计已门控不代表算法侧也已全部门控；
  后续应单独关闭纯日志计算，保留自适应学习率必须使用的 KL 与数值检查。

- 完整恢复要求 checkpoint metadata schema 2.0；若当前启用课程或自适应 RSI，
  缺失对应状态时在加载权重之前拒绝，不能静默恢复成初始课程。
  `test_resume_required_state.py` 覆盖缺失版本、课程、RSI 三条拒绝路径，
  保证仍只读取一次文件且不会重置环境或改动模型。
- `test_unified_controller.py` 验证 PPO 边界上的集成行为：窗口通过后先设置
  新 DR 强度再 reset；清空新窗口和回报缓存；日志关闭不落盘；恢复部分窗口
  后升级时机与未中断情况相同。以上为 CPU 集成测试，不等同真实动力学验收。

- 当前配置清理：五套旧观测、旧 zest 终止配置、六套旧 DR/课程配置和两套
  重力课程移至 `backups/deprecated/configs/`，没有删除资产、日志或检查点。
  活动观测仅 default/history10_future10，活动 DR 与课程各仅 default。
- 删除无运行时用途的 twist_mimic、keybody_position_sigma_start、
  joint_position_offsets schema 字段及偏置缓存；旧字段显式拒绝，不做兼容。
  清理前中间快照若含上述字段，不应再用于当前契约验收，需重新生成短测快照。
- 重写 `configs/README.md`，原目录规划说明归档。模型质量修正未获确认，仍未实施。

### 已确认的训练模型偏差，待用户确认修正方式

`tests/learning/audit_isaac_physics.py` 在 DR 关闭时读取加载后的名义 PhysX
质量/惯量，结果保存在 `outputs/refactor_smoke/physics-audit-20260916.json`。
源 URDF 合计 16.087 kg，实际 42 个刚体合计 19.361102 kg（约 +20.4%）。
front_camera、imu、radar 均由源零质量变为 1 kg；四腿各两个零质量
calflower 附属链接合计增加约 0.274102 kg。其他链接未发现超过 1e-5 kg 的质量偏差。

当前 `merge_fixed_joints=false`，独立零质量链接被导入器/物理引擎补入质量。
不能把这种模型当作与 URDF 动力学一致的训练模型，也不能用 DR 掩盖名义值偏差。
建议在运行时模型副本中折叠固定的零质量附属链接到父链接，保留几何及变换，
保留有质量的足端关键刚体；源资产不改动。该方案会改变刚体拓扑、Critic 维度
和名义动力学，必须重新核验 FK、碰撞、总质量/惯量以及接口；目前尚未实施，待确认。

- 训练热路径：reward 在初始化时转为已解析 dataclass，RSI 跟踪项选择及分母
  在初始化时固化；没有 episode 结束时不创建 RSI 统计直方图。
  日志/采集均关闭时不创建和重置 FootAmplitude 缓存。
- 奖励各项/原始核一致性、RSI 与日志 21 项测试通过。
  `runs/default/training-hotpath-smoke-20260916/training_result.json`
  证明本地 4 环境、每轮 4 步、2 次 PPO 迭代完成，三种日志均关闭，model_1 保存。
- CPU 单线程两样本奖励微基准（20 次预热，5 组各 100 次，中位数）：
  每步读取 Hydra 0.9207 ms，初始化解析后 0.4630 ms。
  这不是整轮训练或大规模 GPU 加速结论，尚需分阶段墙钟测量。
- 模型启动仍报告 imu/radar 无效惯量/负质量回退和部分 visual 引用警告；
  物理参数一致性需继续核实，短训练成功不能排除该问题。

- 旧 `tasks/joint_tracking.py` 已无运行时引用，移至 deprecated 备份；
  终止边界与指标测试改为验证当前 full-base-local 足端误差、绝对倾角及当前接触力。
- env_isaaclab 全套测试：205 passed、20 skipped、31 subtests passed；
  唯一失败是该环境缺少 MuJoCo。对应 training_mjcf 两项已在 m2kdr 补测通过。
- 墙钟优化：课程初始零级 reset 不搬运编号至 CPU、不采样、不初始化足端脉冲；
  曾施加过 DR 后降回零级仍恢复物理参数。DR 与日志开关 8 项测试通过。
- full resume 使用同一次读取的 checkpoint 完成契约检查和恢复，不重复读取文件；
  测试断言 torch.load 只调用一次。恢复、终止、指标 17 项测试通过。
- 尚未测量上述优化的实际墙钟提速，不以单元测试代替性能测量。
- 采集仍待迁移：IsaacCollector 的 DR 对象判断、整帧参考读取以及
  collection/verify.py 的旧观测构造接口均未适配完毕。不能视为采集链路可用。

以下为历次实施记录，其中早期“尚未接入”描述不是当前完成度结论。

## 已确认的行为

- 唯一 experiment/default，只组合子配置。
- 足端 sigma=0.1；基座推扰采用水平角度均匀随机、固定模长速度增量。
- 重力观测为单位方向；10s 内轨迹循环，不在单段末帧终止。
- 终止足端/高度阈值均 0.15m；课程分别统计 5cm 内比例 >=95%，另需成功率 >=95%。
- 统一 DR 20 次 5% 升级，不再分组。
- TensorBoard、JSONL、console 独立开关；无消费者的诊断在计算前跳过。

## 已完成的局部实现（不代表集成验收）

- `curricula/unified.py`：GPU 计数器、原始计数加权窗口、无额外评估的统一升级、
  窗口清空、满级与恢复状态验证。8 项单元测试通过，尚未替换环境/runner 旧控制器。
- Logging 配置及 runner 输出开关；关闭 TensorBoard 不清空 log_dir，不禁止保存模型。
- 部分高开销环境诊断已加计算入口开关。完整无诊断计算验证仍待后续集成。
- 四项已确认参数已写回配置。
- ZEST 已实现 14 项公式、参考 contact_state 足滑、四足竖直力 L2 惩罚、原始七项核输出。
  RSI 已读取 tracking 标记；旧 motion 内 RSI 字段/回退已删除。
  新奖励、RSI、日志和统一课程的 25 项测试通过；整套旧测试尚未迁移。
- `policy/observations.py` 已实现显式维度/排列校验、稀疏环形历史缓存、
  episode 时间夹取后循环相位映射、不同帧率插值（姿态 SLERP、接触离散保持）。
  9 项新观测测试通过；默认 Actor 64、可选 Actor 704，Critic 保留逐模型尺寸。
  尚未替换旧 tensor/interface 和训练/部署的状态构造，不能视为端到端已接入。

## 主要未完成项

离线导出/归一化/覆盖保护/错误接口测试和 CPU PPO 保存、full resume、
weights-only 测试已迁移当前契约，8 项通过。保留物理力矩包络测试，移除
其旧实验选择假设。旧双核/TWIST/stepping 奖励和旧特权维度/历史拼接测试
归档，旧奖励及 privileged 模块归档，tensor.py 仅保留动作与当前契约接口。
新覆盖在 reward_contract、observation_contract、numpy_observation_parity、
policy_contract、physics_dr_contract；仍需继续运行全量测试及采集验收。

旧分组 DR、CommandRandomization 延迟/滤波、初始化碰撞/IK 扰动、重力课程
模块及专用测试已归档；均匀插值移至 tasks/random_sampling.py。
足端外力测试迁移并保留持续时间、部分重置、强度和施力坐标检查；当前 DR/
足端外力/统一课程共 18 项通过。移除 play 采集元数据对旧 reset/gravity 字段引用。
历史资产别名测试也已归档，继续全量验证，不将历史测试移除当作新功能验收。

已迁移基座速度回归检查（执行真实环境状态拼接代码，验证 link 而非 COM
速度）、实际轨迹限幅和可视化 payload 测试，6 项通过。旧 TWIST 配置测试与
pipeline CLI/测试归档，移除 console entry。历史资产路径别名模块及调用归档，
新契约只接受配置中的确切路径。全套测试第三轮到 73 passed 后遇到旧 DR
delay/filter/IK/C1–C4 测试 8 项失败，下一步以新 DR 语义迁移有效覆盖。

纯校验已移到 config/reward.py、config/rsi.py、policy/observation_spec.py，
配置组合和接口元数据不再导入 Torch；unified 调度器的 GPU 计数依赖仅在
创建计数器时加载。相关 42 项契约测试通过，配置/采集配置/SDK 动作测试
迁移当前默认入口后 17 项及 20 个子测试通过，不恢复任何旧配置别名。

恢复测试完成：`contract-smoke-20260916-resume-source`（DR 5%、4 环境、1 轮）
生成带 RSI 状态的新检查点；`contract-smoke-20260916-resumed/training_result.json`
确认 full resume 后 completed_iterations=2，输出 model_1.pt，contract hash 一致。
环境已完全移除旧 TWIST/stepping 初始化分支，接触传感器仅存当前帧；play
采集不再调用已删除的重力课程 setter。
历史 `test_zest.py`（旧双核/世界接触坐标/旧实验）归档到 backups/deprecated/tests，
当前覆盖在 test_reward_contract.py。全量测试初轮：28 passed、16 skipped，
8 failures 后停止；包含旧实验配置测试及有效回归“配置组合不应导入 Torch”，
后者必须修复而不是归档。尚未达到全套测试通过。

新增集成证据（本地短测试，不是收敛测试）：
- `runs/default/contract-smoke-20260916-dr-sparse/training_result.json` completed：
  4 环境、4 步、1 轮 PPO，DR 初始 20 级，Actor 704 / Critic 924；全部日志关闭，
  无 metrics.jsonl/TensorBoard event 文件，检查点正常生成。
- `outputs/refactor_smoke/export-default` TorchScript 导出对齐误差 0。
- `/tmp/rl-infra-play-smoke.log` 默认导出 Isaac Lab 0.1 秒播放 completed。
- `outputs/refactor_smoke/mujoco-default/result.json` ONNX/MuJoCo 5 步 completed，
  ONNX 最大对齐误差 2.1458e-6；诊断仍需迁移新参考时间和终止误差口径。
RSI checkpoint 新增 frame-rsi-v1 EMA 保存/严格恢复；full resume 恢复课程后
重新 reset 环境以应用恢复的物理强度。该新恢复路径尚需真实续训测试。

本地 GPU 集成进展：沙箱内 nvidia-smi 失败，获准沙箱外只读检查正常
（RTX 4060 Laptop，空闲 7710 MiB）。获准执行 4 环境、4 步、1 次 PPO：
`runs/default/contract-smoke-20260916-a/training_result.json` 为 completed，
`model_0.pt` 已生成；默认观测、0 级 DR、奖励、课程计数、PPO 路径实际运行通过。
尚未覆盖非零 DR、升级/恢复、稀疏历史、导出播放和墙钟对比；Kit 存在视觉引用
缺失及 imu/radar 惯量警告，需要后续核查，不等价于所有模型/渲染验收通过。
真机/SDK 采集构造调用已切换新 API，保留启动、安全检查和速度滤波；未启动真机。

SDK/MuJoCo 主入口已切换新 ActorObservation API 和终点动作参考；SDK
准备阶段保存 runtime_reference.npz（与训练使用相同循环/周期导数处理），
加载校验哈希。采集 load 删除重复参考加载；动作后处理共享配置含 clip。
连续验证使用虚拟 horizon 分段：参考持续前进、未来预览在每段末端截断，
不重置机器人或历史缓存。相关 NumPy/接口 5 项测试通过。
待完成：真机/采集 build 调用、验证 CSV 的连续时间参考及终止诊断口径、
完整运行测试；未运行 DDS/真机。

实际运行 `cli.train --preflight motion.bundle=assets/motions/kaihe0915` 通过，
维护分支 RSL 3.0.1+ad.v1 确认加载；未启动仿真。未指定轨迹现在报明确配置错误。
NumPy ActorObservation 已替换为当前观测/稀疏历史/控制时钟实现，不依赖 Torch。
默认及 704 维稀疏观测各运行 75 步 NumPy/Torch 对齐测试通过，覆盖周期跨越、
非整数帧率比例、历史窗口和 episode 边界。其新构造/build API 的 SDK/MuJoCo/
采集调用者尚待迁移，因此这些脚本目前不能视为可运行。

新 `policy/contract.py` 为 schema 2.0，仅支持当前观测和端点参考时序；
未加载物理模型时 Critic 明确未解析，不能导出。训练加载后按实际 link_names
及 PhysX max_shapes 完成接口并重新计算 contract hash。旧 metadata 兼容
分支已移除。preflight 删除旧初始化碰撞检查与重复整段 FK 校验，hash 纳入 RSI。
接口/观测 17 项测试通过；实际导出回放与部署消费者仍待验收。

参考时钟已接入环境动作/奖励/终止：step_reference 一次采样物理步终点，
动作残差基线和结束状态比较共享该快照，不再每控制步加一参考帧。
默认 next-step 观测与下一控制目标相同；支持不同参考/控制帧率和非循环
末帧保持。10s 超时修正为真正 500 个 20ms 步（未错开计时的完整 episode）。
观测/终止/奖励 26 项测试通过。采集与 rerun 的旧离散 frames 消费者、
部署时钟和接口清单仍需同步，不能认为整个验证链已对齐。

新增 `tasks/mimic.py` 当前终止计算，使用当前接触力、完整局部足端误差、
高度偏差、绝对倾角和速度。终止/课程/诊断复用足端向量；移除逐步 Python
有限值判断导致的 GPU 同步，非有限状态作为失败标记。环境奖励主计算已
删去旧 stepping/TWIST/joint fallback；旧初始化分支及模块引用仍需清理。
终止、奖励、课程合计 20 项测试通过。非有限状态对后续奖励/观测的传播
仍须在集成验收中处理，不能仅有终止标记就认为训练容错已完成。

Isaac 环境现已调用新 ObservationAssembler/reference_state，删除旧历史与
actor FK 构造；Gym Critic 维度在 PhysX 初始化后按 body_names/max_shapes
解析。Critic 足端位置/绝对速度/接触力使用完整基座坐标，task_phase 使用
RSI 起帧加实际进度映射到轨迹周期。课程 GPU 计数已在重置前接入，独立于日志。
相关 27 项纯计算测试通过，环境文件语法检查通过；尚未进行 Kit 运行验证。
待消除：参考奖励/动作仍使用旧逐帧推进，与新控制时间采样需统一；课程与
终止当前重复计算足端误差，需复用；导出接口仍待升级，不能宣称端到端完成。

`policy/observations.py` 新增统一 ObservationAssembler 与 reference_state：
Actor/干净 Critic 独立历史、无历史时不分配缓存、同一步重复读取缓存，
部分环境重置同一步重算不推进其他环境历史；参考速度旋转到参考基座、
未来字段按时间优先拼接并保留 episode-clamp 后周期取样语义。
观测契约测试 12 项通过；训练环境及部署消费者尚待切换到此接口。

训练环境已移除旧 reset/initial_state 扰动及动作延迟 command 接口，使用新 DR
step/reset 接口；标称模式也保留真实物理参数缓存用于 Critic。
播放关闭 DR 总开关和课程，保留 episode 时长以保持未来参考边界契约，
删除旧 level/ramp/reset/gravity 字段覆盖。环境观测构造仍待迁移，尚不可运行验收。

DR 执行器接口测试已新增：`tests/learning/test_physics_dr_contract.py`。
覆盖关闭时无重复读写、子集重置、质量/惯量比例、仅基座 x 质心偏移、
PD 范围、恢复标称、固定模长速度增量和 Actor 噪声；与日志测试合计 7 项通过。
噪声标准差与零力矩缓存复用，关闭 DR 不创建材料随机表、不做重置采样。
此证据来自物理接口替身，尚不证明 Isaac Lab 集成或墙钟性能已通过。

1. schema/runtime 对齐全部新配置，删除旧字段和旧资产/导出兼容回退。
2. 奖励局部实现已完成；环境中的其他旧奖励分支、旧测试/工具需进一步清理并集成验证。
3. 新 Actor/Critic、DR 参数完整维度及时间采样、稀疏历史/10s 未来参考。
4. 新 DR 执行器及统一课程接入，替换旧分组/重力/初始化课程代码。
5. 训练、play、导出、MuJoCo、SDK 和真机工具的新契约一致性。
6. 全量日志需求分析：关闭全部日志时跳过纯诊断；独立保留训练必需计数。
7. 旧实现引用清理、旧测试迁移、文档/脚本更新和实际短训练验证。

## 验证约束

墙钟性能约束：配置、模型映射校验在启动时进行；DR 不在每个控制步读回
物理参数做重复确认。重置只更新必要环境，持续外力与定时推力仍按步执行。
纯日志计算在入口按消费者开关跳过，不能先计算再丢弃；课程保留独立 GPU
计数，按 PPO 迭代汇总，不增加评估 rollout。最终需分别测量启动、采样、
PPO 更新耗时及日志开关前后墙钟差异，不以单元测试代替性能验证。

不删除资产、日志、检查点或备份；不运行真机、不动服务器任务、不提交推送。
旧配置/旧模型不作为兼容目标。单元测试通过不等于训练与部署已完成。
