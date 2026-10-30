# SuperMimic / PPO 统一训练框架接入 Spec

状态：用户已同意方案；已实现共享 G1 / HDF5 / MuJoCo Warp 生命周期并通过合成 GPU 测试；已补充公开真实 G1 数据短闭环；已新增 Go2/Isaac Lab 单帧共享任务有界闭环；G1 PhysX、DR、训练质量与平台验收未完成。更新：2026-10-30。
实际能力与剩余工作见 [实现进度](supermimic-implementation.md)。

本文的目录、字段、接口和命令为设计目标，具体已落地字段以配置和实现进度为准。
实施不自动授权长训练、部署协议变更或服务器环境变更。

## 1. 目标与已确认原则

目标是统一任务计算和实验管理，使 PPO 与 SuperMimic 的比较能够归因到学习方法，而非两套环境的隐含差异。

1. 以本机 HoloMotion 中整理后的 SuperMimic 为迁移基线；supermimic_vibed 用于上游追溯。
2. 以新实现为基线对齐 PPO，而非要求 SuperMimic 迁就原有 PPO 的接口和技巧。
3. 同一组对照实验共用机器人、物理、轨迹、观测、动作、奖励、策略/价值网络和评测定义；尽量共用同一份代码。
4. 学习循环分别实现：不把 SuperMimic 包装成 PPO Runner，也不要求 PPO 使用世界模型。
5. 先保留来源 G1 任务及奖励，验证迁移一致性；之后接入本项目 Go2 任务及奖励，两算法一起切换。
6. 现有 Mimic / AMP 实验保持可运行、可复现，不原地覆盖旧字段语义和训练快照。
7. 配置能组合不等于组合有效。未知字段、语义冲突和不支持的组合在启动仿真前报错。

第一阶段优先迁移来源轻量模型，不宣称实现论文全部规模或达到来源文档中的训练成绩。
跨机器人通用化、部署可用、训练收敛和仿真通过是不同验收项。

## 2. 现状与来源审计

### 2.1 来源固定

本次只读核对来源：

- HoloMotion：`/home/donquiheto/Zotero/supermimic/HoloMotion`。
- 核对时 HEAD：`f52dd81ae935a828b0296f5ee0f833beb7378bf0`，工作区干净。
- 算法：`holomotion/src/algo/supermimic/` 与 `holomotion/src/algo/reference_ppo/`。
- 共享任务：`holomotion/src/env/reference_tracking/`。
- 上游参考：`/home/donquiheto/Zotero/supermimic/supermimic_vibed`；来源文件标注上游提交
  `a1508d42c9d1699a52e8233ab16d08c488441ab9`。

实现时记录实际迁移文件、来源哈希、许可证和本地修改，不依赖该绝对路径在服务器运行。
保留源文件版权及 LICENSE.vibed；另外审计 HoloMotion 代码和数据资产的许可，不能用算法许可证替代数据授权。

### 2.2 已核实的共享与差异

| 内容 | 来源实际实现 | 迁移要求 |
| --- | --- | --- |
| 任务 | 两算法使用相同 load_task、MDP、后端选择器 | 保持共享，不在学习器内分叉任务 |
| Actor | reference_ppo 直接引用 SuperMimic Policy | 共用参考编码器、历史编码输入及动作解码器 |
| Critic | 同一 Critic 类、同一特权特征定义 | 输入及网络架构在对照中保持一致 |
| 本体观测 | paper 为 93 维；vibed 增加 6 维相对姿态 | 数字是来源 G1 特例，不能推广成 Go2 固定维度 |
| 时序 | 默认 10 帧历史、10 帧未来参考 | 明确时间偏移、顺序、初始化、末端处理 |
| 参考编码 | G1 每个未来帧 73 维 | 按已命名特征生成布局，不直接移植数字 73 |
| 归一化 | 同一 RunningNorm；来源 eps=1e-2、max_count=2e8 | 共用实现和数据语义，显式记录更新时间差异 |
| 更新时机 | SuperMimic 每真实向量步更新 Actor 统计；PPO 在 rollout 边界更新 | 来源复现保留；统一实验可另选明确规则，不能悄悄修改 |
| Critic 统计来源 | SuperMimic 从包含想象展开的 Critic 输入更新；PPO 从真实 rollout 更新 | 配置按统计域声明数据源，不统一写 real_only |
| 奖励 | MDP.reward 用可微 FK 构造刚体量并计算 | 真实与想象调用同一奖励公式 |
| 终止 | 真实环境硬终止；想象使用 soft_termination | 阈值语义共享；软化是 SuperMimic 的优化机制 |
| 探索 | SuperMimic 确定性均值加噪声；PPO 学习高斯标准差 | 算法专属，动作执行变换共享 |
| 数值计算 | MLP 可用 BF16，物理状态、FK、奖励保留 FP32 | 精度配置与编译配置和算法逻辑分离 |
| 机器人 | G1 29 关节、14 个跟踪刚体等常量 | 参数化前明确仅支持来源 G1，不虚报通用能力 |
| profile | paper/vibed 同时影响观测及部分后端自碰撞 | 拆成独立配置；来源 recipe 固定原组合 |

PPO 来源代码还通过消耗一次 WorldModel 初始化随机序列，对齐 Actor/Critic 的初始权重。
迁移复现保留该行为；新统一运行时改为独立命名 RNG 流或显式初始权重文件，不能依赖构造无用模型这一副作用。
修改初始化方法需独立验收，不能与第一轮忠实迁移混在一起。

### 2.3 初始审计时的本项目限制（当前落实情况见实现进度）

当前 `config/runtime.py` 主要按旧 Experiment schema 校验，仅对 ohmyamp 使用独立分支；
`cli/train.py` 的普通路径直接创建 RSL Runner。现有校验还包含 Go2、MLP、算法名称的限定。
因此新增 YAML 本身不能完成接入，必须新增结构化配置和运行时分派。

当前 Go2 跟踪奖励已是 Torch 张量函数，核心没有主动断梯度；不需要另写一套同名奖励。
但它依赖的力矩、加速度、接触等输入必须在想象状态中可构造，不能因为没有输入就删项或补零。

现有部署包导出器限定 64 维无记忆 Mimic 子集。来源策略包含历史与未来参考，不能自动复用该部署通路。

## 3. Hydra 配置结构

### 3.1 原则：一处定义，多处引用

继续采用 `configs/config.yaml → experiment → 配置组 → CLI override`。
配置分类沿用现有 environment / learning / validation / infrastructure，不另建平行配置根目录。

每个字段只有一个语义所有者。algorithm 不重复定义机器人、观测历史、数据路径、环境数量或输出目录。
学习器接收完成校验的配置对象，不读原始 YAML、不修改全局配置、不私自补充默认值。
schema 定义类型和约束，YAML 定义可调默认数值；必要数学常数与格式常数不必强行变成实验参数。

```text
configs/
├── experiment/
│   ├── mimic.yaml                         # 现有入口不动
│   ├── supermimic_g1_reference.yaml        # 来源基线，默认 SuperMimic
│   ├── ppo_g1_reference.yaml               # 同一共享基线，仅选择 PPO
│   └── supermimic_go2.yaml                 # 第二阶段
├── environment/
│   ├── robot/g1_reference.yaml
│   ├── sim/{reference_warp,reference_physx}.yaml
│   ├── motion/g1_reference.yaml
│   └── task/reference_tracking.yaml
├── learning/
│   ├── algorithm/{supermimic,reference_ppo}.yaml
│   ├── network/reference_tracking.yaml
│   ├── observation/reference_tracking.yaml
│   ├── normalization/reference_running.yaml
│   ├── action/reference_tracking.yaml
│   ├── reward/reference_tracking.yaml
│   ├── initialization/reference_return_sampling.yaml
│   ├── dr/randomization/reference_tracking.yaml
│   └── train/{reference_budget,reference_30min}.yaml
├── validation/evaluation/reference_tracking.yaml
└── infrastructure/
    ├── execution/reference_gpu.yaml
    ├── machine/...
    └── logging/reference_tracking.yaml
```

文件只在实现对应能力时创建，不提前建立空目录。两个算法入口继承一份共享 recipe，
而非复制十几份 defaults；共享 recipe 可以放在 `experiment/_base/reference_g1.yaml`。
禁止 algorithm 配置通过 global package 越权覆盖 task、sim、reward 等共享字段。

### 3.2 顶层字段与代码归属

| 顶层字段 | 负责什么 | 实现消费方 |
| --- | --- | --- |
| schema_version / runtime / name | 配置版本、执行器族、实验名 | config 与运行时注册表 |
| robot | 资产、关节/刚体名称、默认姿态、执行器参数 | 资产与后端适配器 |
| sim | 后端、物理 dt、控制子步、自碰撞、求解器 | backends |
| motion | 数据格式、资产路径、重采样与坐标归一化 | motion loader |
| task | 跟踪对象、参考锚定、硬终止条件 | 共享 task |
| observation | Actor/Critic 特征、噪声、历史、未来参考编码 | 共享 observation |
| action | 输出语义、基准姿态、缩放、裁剪、上一动作定义 | 共享 action |
| reward | 公式选择、项、权重、单位及 dt 缩放 | 共享 reward |
| normalization | 各输入统计规则、eps、冻结阈值与更新边界 | normalizer coordinator |
| network | Actor/Critic 架构；世界模型架构单独命名 | network factory |
| initialization / randomization | reset、轨迹采样课程、DR | 共享环境生命周期 |
| algorithm | 各学习方法专属更新参数 | 对应 learner |
| train | 预算、seed、环境数、保存、恢复、评测周期 | runner |
| execution | 混合精度、compile、CUDA graph、微批执行和缓存策略 | 执行层 |
| evaluation | 完整片段评测、失败及得分规则 | 独立 evaluator |
| machine / logging | 路径、设备、日志输出 | 基础设施 |

任务控制 dt 由 sim.physics_dt × sim.control_substeps 派生，不允许 task/action/algorithm 各自配置一个 dt。
历史长度在 observation 声明，network 引用推导宽度；世界模型预测窗口在 algorithm 声明，两者不能混为一谈。
网络维度由机器人与特征布局推导，不让使用者同步填写 obs_dim / goal_dim / action_dim。

### 3.3 组合示例

以下为拟议字段与配置组示例，不是当前可运行命令。

```yaml
# experiment/supermimic_g1_reference.yaml
# @package _global_
defaults:
  - /experiment/_base@_global_: reference_g1
  - /learning/algorithm@algorithm: supermimic
  - _self_
schema_version: "3.0"
runtime: tracking_shared
name: supermimic_g1_reference
```

这里的配置 schema_version 与部署包 motion/runtime/schema 版本互不相关。
共享 base 不包含算法选择；PPO 入口只换 algorithm 和 name。
实际实现要通过 Hydra compose 测试验证上述 package 路径和覆盖顺序，不能把样例当已验证接口。

```yaml
# learning/algorithm/supermimic.yaml
name: supermimic
world_model:
  rollout_window: 8
  batches_per_update: 10
  batch_size: 2048
  learning_rate: 0.0002
replay:
  capacity_vector_steps: 1000
imagination:
  horizon: 32
  batch_size: 4096
  use_critic: true  # 来源开关同时影响价值训练和末端 bootstrap
  termination: soft
  height_temperature: 0.02
  tilt_temperature: 0.04
schedule:
  updates_per_vector_step: "0.4"
  warmup_vector_steps: 64
  world_only_updates: 500
policy_optimizer:
  learning_rate: 0.0002
  betas: [0.9, 0.95]
exploration:
  kind: additive_gaussian
  std: 0.1
```

示例是部分字段，不是完整默认配置。价值更新、gamma/lambda、学习率衰减、梯度裁剪等也必须从来源逐项迁移。
`updates_per_vector_step` 保留十进制/有理数精确调度，不能用浮点累计造成更新次数漂移；
源码 schedule.ratios() 的计数定义和边界必须用测试固定。

```yaml
# learning/normalization/reference_running.yaml：部分示例
kind: running_mean_variance
epsilon: 0.01
max_count: 200000000
actor_observation: {enabled: true, statistics_source: real_only}
actor_goal: {enabled: true, statistics_source: real_only}
critic: {enabled: true, statistics_source: algorithm_reference}
update_boundary: algorithm_reference
```

`algorithm_reference` 由显式能力表解析为 SuperMimic 的真实采样步 / PPO 的 rollout 边界，
解析后的实际边界必须写入冻结配置，不能在训练过程中隐式判断。
世界模型输入/输出的 normalizer 由独立配置项声明；来源输出 eps=1e-4，不能误用 Actor 的 eps。
若将来做归一化时机消融，提供共享 rollout 边界方案，但必须明确窗口长度及对探索/采样的影响。

### 3.4 配置校验与能力矩阵

新增 `config/tracking/` 下的结构化 schema 和跨字段校验，不持续扩大旧 validate() 的 Go2/PPO 条件分支。
runtime 字段只选择运行时家族，algorithm.name 选择学习器，sim.backend 选择物理；三者不重复表达同一信息。
固定名称注册表决定可加载实现，不接受来自任务请求的任意 Python import / `_target_`。

启动前至少校验：

- robot 的名称列表唯一、资产和轨迹名称集合匹配，显式按名称转换；四元数顺序、旋转方向和坐标单位明确。
- 特征声明、历史长度、未来偏移及网络维度一致；profile 名不代替实际布局。
- 所有奖励输入有真实来源；SuperMimic 想象分支还有对应的可微构造来源。
- 可用片段长度满足历史、未来参考、想象时域及采样边界；不能照搬来源固定的 44 帧检查替代动态推导。
- 微批不能改变逻辑 batch、优势归一化范围、梯度裁剪/optimizer step 次数；末批处理规则明确。
- num_envs、回放容量、网络规模及物理缓冲有资源估算，物理溢出不得视为训练成功。
- 后端与 Python/依赖版本满足支持矩阵；不兼容时提前失败，不静默换求解器。
- 来源版本的 Isaac 分支不支持 resume / 周期评测等能力，不因统一接口就自动宣布支持。
- 不支持的恢复模式、精度/设备组合、导出接口在 preflight 拒绝。

## 4. 配置分离与代码分离

### 4.1 建议代码落点

```text
rl_infra/
├── config/tracking/
│   ├── schema.py                  # 共享配置及算法专属结构
│   ├── validate.py                # 跨字段语义与能力校验
│   └── resolve.py                 # 名称映射、维度、时钟、布局
├── environment/
│   ├── task/reference_tracking/   # 状态契约、transition、终止与 task 装配
│   ├── motion/                   # 原格式与 HDF5 输入适配，共享参考查询
│   └── robot/                    # 机器人描述、可微 FK、执行器计算
├── learning/
│   ├── observation/              # state → Actor/Critic 特征及历史
│   ├── action/                   # raw_action → executed_action → PD target
│   ├── reward/                   # 来源奖励和 Go2 奖励，按配置选择
│   ├── normalization/            # RunningNorm 与更新协调器
│   ├── network/                  # reference Policy/Critic 与 WorldModel
│   ├── algorithm/
│   │   ├── reference_ppo/         # rollout、GAE、PPO loss、优化与算法状态
│   │   └── supermimic/            # replay、拟合、imagination、schedule
│   └── runtime/tracking/          # 调度、保存、恢复、计时与共享生命周期
├── backends/
│   ├── mujoco_warp/               # 物理批量执行、接触与状态读取
│   └── isaaclab/reference_tracking/ # PhysX 适配，不改写奖励与观测
├── validation/evaluation/reference_tracking/ # 完整片段评测
└── policy/                       # 推理 wrapper、接口描述及模型导出
```

这不是要求每个配置文件对应一个 Python 文件。实现可以合并小模块；职责与依赖方向不可反转。
迁入源码不在运行时 import 外部 HoloMotion 工作目录，也不长期维持两份相同任务实现。
第一阶段允许机器人相关实现仍为 G1 专用，但名称和 capability 必须明确；第二阶段再抽取经过测试的公共部分。

### 4.2 依赖约束

- task / reward / observation / action / normalization / network 不 import 学习器或 CLI。
- 学习器可以调用共享张量函数，不直接读取 PhysX、MuJoCo 或 ROS 数据对象。
- 后端只负责物理执行和规定的状态适配，不拥有算法名称判断、不定义独立奖励版本。
- runner 负责组合与生命周期，不实现 PPO loss 或世界模型训练公式。
- CLI 只做参数、运行时选择及错误出口；服务器 adapter 调用同一入口，不复制另一套训练逻辑。
- evaluator 使用共享任务但拥有独立随机流和物理实例，不消耗训练的随机序列、不更新训练统计量。

### 4.3 三种状态与两个适配器

不要为了统一，把物理引擎状态、世界模型状态和 Actor 输入合成同一向量。

1. `PhysicalState`：命名后的原始物理读数及实际时间戳。
2. `TrackingState`：任务需要的基座位姿、线角速度、关节状态等，保持单位和坐标明确。
3. `PolicyInput`：经过特征构造、噪声、历史、参考编码和归一化的输入。

真实路径：后端 → PhysicalState → TrackingState → 共享任务函数。
想象路径：WorldModel → TrackingState → 同一共享任务函数。
两条路径通过相同 FK/特征接口获得派生量。不能想象时用预测 q 的 FK，真实时却悄悄采用另一套关节序。
物理引擎刚体读数可做 FK 一致性诊断；来源奖励使用 FK 的行为在迁移复现时保留。

共享接口至少覆盖以下语义，最终签名在实现前用类型测试定稿：

| 接口 | 输入与输出职责 |
| --- | --- |
| motion.sample | clip、时间 → 参考状态；规定末端夹持/拒绝和插值 |
| task.observe | 当前状态、参考、上一动作、DR context → 干净特征 |
| observation.corrupt | 干净特征、显式 RNG → 带噪输入 |
| history.update | reset mask、当前观测 → 历史；首帧重复填满 |
| action.transform | raw action、上下文 → 执行动作与 PD 目标 |
| reward.evaluate | 当前/前一状态、动作、参考及附加量 → 总奖励与逐项奖励 |
| termination.hard | 当前状态、参考 → terminated；与 timeout/clip_end 分开 |
| termination.soft | 相同误差、阈值与温度 → 想象失败概率 |
| backend.step | 执行动作 → reset 前 transition、reset 后状态及独立边界标记 |

Transition 必须区分 raw_action、executed_action、PD target、terminated、truncated、clip_end、reset、
reset 前 next_state 和实际奖励。PPO 用未裁剪采样动作计算 log_prob，物理执行裁剪后的动作；
世界模型拟合使用真实执行的动作。上一动作进入奖励/观测的具体选择在 action 配置中固定。

### 4.4 奖励与终止的落实

来源奖励新增命名实现，例如 `learning/reward/reference_tracking.py`，由两算法共同调用。
现有 `learning/reward/tracking.py` 保留为 Go2 奖励方案，不复制成 supermimic_reward。
共享配置控制奖励项与权重，不在算法切换时自动换奖励。

第二阶段使用 Go2 奖励前，建立每项输入的真实/想象来源表：

- 关节和基座状态：世界模型预测；足端/刚体位置及速度：可微 FK。
- 关节加速度：按共同时间语义从相邻速度构造，并核对是否等价于原物理输入。
- computed PD torque：共用 PD 和执行器公式；动态限值所需状态必须可获得。
- applied torque / 接触力：不能默认等于 computed torque 或从 q 直接读出；需要额外预测或明确限制支持范围。
- 离散存活/硬接触门控：不要求处处可微；对想象优化是否提供梯度必须明确，不擅自以光滑函数替换原奖励。

补充预测或重新构造若改变奖励数值，必须登记为新任务版本，不能声称与旧任务完全等价。
软终止是 SuperMimic 专属优化配置，真实采样、完整片段评测仍使用统一硬终止。

## 5. 运行时、归一化和技巧开关

### 5.1 统一外壳，不统一优化循环

运行时注册表在配置校验后分派旧 native / ohmyamp / tracking_shared，保持旧入口行为。
tracking_shared 构建相同 task、network、normalizer、evaluator，再选择学习器。

- PPO：真实 rollout → 固定旧概率/价值 → GAE → PPO 多轮更新。
- SuperMimic：真实 transition → replay → 多步世界模型拟合 → 可微想象更新策略 → 价值更新。

共享协议是 lifecycle（preflight、train、save、restore、evaluate、export），不是要求两算法提供同一种 minibatch。
保存 train_result 前检查真实完成状态；SDK shutdown 退出码不能掩盖内部失败。

### 5.2 归一化和随机性

共享 RunningNorm 实现；Actor、目标、Critic、世界模型各自拥有明确统计域和更新阶段。
来源 Actor/目标及世界模型统计来自真实数据，SuperMimic Critic 的统计使用包含想象展开的输入，
PPO Critic 则使用真实 rollout。来源复现必须保留该区别，不能全局指定 real_only。
评测和各次梯度优化期间统计固定，在规定阶段边界更新；统计更新不参与梯度，归一化 forward 对输入保留梯度。
不同实验因采样不同产生不同统计值是正常现象，不要求在线统计数值相同。

来源复现保留两算法不同更新边界；任何统一更新边界作为单独 recipe，不隐含在算法选择中。
PPO 必须保证采样和旧/新概率比较使用一致统计量；中途更新则必须保存版本或归一化输入，不允许概率比失真。
统计量、count、eps、冻结状态随 checkpoint 和导出推理模型保存。

seed 派生 network / reset / motion / observation_noise / exploration / replay / evaluation 独立随机流。
来源复现先保留来源随机顺序；切换独立 RNG 流作为后续显式变更。
同 seed 不等于两算法全程状态相同，比较要求共享输入定义和受控初始化，不要求错误地同步物理轨迹。

### 5.3 技巧清单与消融约束

| 技巧 | 配置归属 | 比较方式 |
| --- | --- | --- |
| 历史、未来帧、参考编码 | observation | 两算法同时切换 |
| 噪声、DR、轨迹采样课程 | observation / randomization / initialization | 同一任务定义，记录算法依赖采样结果 |
| 编码器潜变量、网络宽度 | network | 两算法共享；变更需新实验 |
| RunningNorm、eps、冻结阈值 | normalization | 共享公式，统计来源与更新时间记录实际值 |
| BF16 / FP32、TF32、compile、CUDA graph | execution | 配对开启；分别检查数值和吞吐 |
| 策略微批 | execution | 保持逻辑批统计、噪声样本和一次全局裁剪语义 |
| 世界模型窗口、输出归一化、误差下限 | algorithm / normalization | SuperMimic 专属 |
| warmup、world-only、UTD、想象时域 | algorithm | SuperMimic 专属，记录各自时钟 |
| soft termination、末端 bootstrap、lambda-return | algorithm | 显式关闭/切换，记录目标差异 |
| PPO clip、GAE、熵、KL 学习率调节 | algorithm | PPO 专属，不伪装成可共享技巧 |
| cache release、allocator | execution / 环境记录 | 不应改变优化目标，但需记录性能与实际时长 |

不把所有配置都变成 bool；能用明确枚举和参数描述的，避免 enabled 与数值同时冲突。
首次迁移只暴露来源已支持且测试覆盖的开关，不承诺任意网络、任意后端或任意算法混搭。

## 6. 实验身份、预算与产物

### 6.1 预算与比较口径

train.budget 分别支持 wall_time_s、real_vector_steps、algorithm_updates 上限，定义为先到即停止；
不同算法 update 不是同一单位，不能仅对齐 iterations 宣称公平。
报告分别记录 real_vector_steps、real_transitions、world_updates、policy_optimizer_steps、critic_optimizer_steps、
想象转移数、准备/编译时间、采样/优化/评测时间及峰值显存。
物理样本效率按真实转移比较，计算效率按相同硬件的墙钟比较；两者同时提供。
来源复现保留其预算计时和评测排除规则，新口径不得静默替换旧曲线。

### 6.2 指纹和文件

```text
runs/<experiment>/<run_id>/
├── resolved_config.yaml
├── config_manifest.json
├── task_contract.json            # 共享任务、资产、顺序、时序与奖励定义
├── policy_interface.json         # 名称、维度、布局、归一化和历史约定
├── source_manifest.json          # 来源与迁移代码摘要、许可证索引
├── runtime_manifest.json         # 环境、设备、精度、编译和 capability
├── checkpoints/
├── tensorboard/
├── evaluation/
└── training_result.json          # 或保留失败原因的 training_error.json
```

共享任务摘要不包含算法专属超参，但包含生效的观测/奖励/物理/资产配置与任务实现代码摘要。
另存完整运行摘要和算法实现摘要；执行设置单独比较，不能从任务摘要相等推出算力公平。
对照工具输出 whitelist 差异；不允许因两配置 name 不同就掩盖其他共享字段差异。

保留现有平台要求的结果与事件 adapter；不硬性要求 SuperMimic checkpoint 改叫 model_N.pt。
TensorBoard 和网页分别显示采样步、真实转移、更新步、耗时，不能把世界模型更新数冒充 PPO epoch。

### 6.3 检查点和恢复

公共外层保存配置/资产/源码摘要、时钟、RNG、normalizer 与能力版本；内部算法 payload 分别定义。
SuperMimic 包含策略、价值、世界模型、优化器、replay、课程和调度状态；PPO 保存相应学习状态。
明确 full_resume / weights_only；来源尚不支持的 full_resume 组合先拒绝。
恢复学习状态不代表恢复物理接触求解器状态。重启回合后按边界元数据屏蔽 replay 跨界窗口，
保留原 transition 奖励及终止标签，不能为了拼接窗口改写历史。
只有可信来源 checkpoint 可加载，版本不匹配不靠 strict=False 静默跳过。

## 7. 导出、仿真和训练服务边界

部署只需要推理策略，不携带世界模型、Critic、replay 或优化器。
推理 wrapper 固定 Actor、参考编码器及归一化；历史由 wrapper 还是 runtime 维护必须在接口中二选一写清楚。
保存特征布局、关节/刚体顺序、参考采样、动作公式、时序、噪声关闭规则及测试样本。

第一阶段验收训练和策略推理一致性，不自动扩展 Go2 部署协议。
导出 TorchScript / ONNX 的实际算子支持需测试；当前部署包导出器遇到新接口明确报不支持，不能伪装成 64D。
增加部署能力作为后续独立 spec，与 lowlevel-runtime 协同评审；G1 不得生成标成 Go2 的包。

训练服务默认仍走旧实验；新增实验通过显式 allowlist 和 capability 提交。
旧任务重试按保存的配置/代码版本运行，不自动切到 SuperMimic 或升级奖励。
“训练成功但部署不支持”应准确分开记录，不假报整条交付成功。

## 8. 迁移计划与验收门槛

| 阶段 | 实施范围 | 验收 |
| --- | --- | --- |
| P0 来源冻结 | 固定提交、许可证、数据/机器人、完整实际配置与来源输出 | 无外部工作目录隐式依赖；逐项技巧清单 |
| P1 配置和任务 | 新 schema、共享配置、来源 G1 状态/观测/动作/FK/奖励 | CPU 离线 golden tests；Hydra compose/错误组合测试 |
| P2 来源 SuperMimic | 迁移网络、replay、世界模型、想象及 schedule | 固定批次的输出、loss、梯度、更新计数与来源对比 |
| P3 统一 PPO 对照 | 共用任务/网络，迁移 reference_ppo 更新 | 初始权重、GAE、timeout、log_prob、微批与共享配置一致性 |
| P4 GPU 闭环 | 先一个物理后端的两算法，再扩第二后端 | 短训练、finite 检查、产物、计时、独立完整片段评测 |
| P5 Go2 | 名称化维度、Go2 FK/资产/动作/奖励适配 | 两算法同任务；每项奖励输入来源和梯度测试 |
| P6 平台与导出 | 服务 adapter、TensorBoard、推理及后续部署扩展 | 状态不误报、推理 parity、明确部署能力；不代替实机验收 |

拟建议 P4 首选 MuJoCo Warp 忠实迁移来源路径；PhysX 独立验收。
这是评审建议，不授权安装依赖或更换现有训练环境。来源 PhysX 文档使用的版本与本项目服务器不同，
需实际核对 API/物理行为后再选依赖，不重引本次已撤回的全局 5.1 兼容补丁。

测试要求：

- 配置：compose 两算法、只允许预期差异、非法字段、机器人错配、时间及维度推导、依赖缺失。
- 任务：坐标与关节序、FK、各观测维度、reset 首帧填历史、未来末端、动作及奖励逐项 golden。
- 梯度：真实/想象输入相同时数值一致；选定状态与动作的 autograd、有限差分及有限性；非光滑点单独定义。
- 算法：世界模型窗口 mask、replay 恢复边界、UTD 精确计数、世界模型冻结但保留输入梯度、value bootstrap。
- PPO：terminated 不 bootstrap、timeout 从 reset 前状态 bootstrap、每次边界截断 GAE、概率对应原始采样动作。
- 执行：同批完整更新与微批更新的 loss/梯度/参数一致；固定同一噪声与归一化总体，不仅检查最终 reward。
- 复现：先固定批次逐步 parity，再多 seed 学习曲线；同 GPU/软件环境设实测容差，不要求不同后端逐位相同。
- 回归：旧 Mimic/AMP compose、preflight、导出及现有测试不被新默认值改变。

每个阶段记录已验证/未验证，不把短训练完成等同于收敛，不把来源性能数字当本项目成绩。

## 9. 初始评审记录与后续权限边界

用户已确认总体方案，无需重复请求总体实施许可。已确认：来源选择、共享框架、PPO 对齐新方案、先来源任务后 Go2、奖励不按算法复制。

建议本轮评审重点：

1. 是否接受新增 tracking_shared 运行时与独立 schema，旧 native 路径不动。
2. 是否接受第一阶段先保持来源任务及必要算法差异，再逐项统一/消融，而非一次改完来源实现。
3. 是否接受先 MuJoCo Warp 再 PhysX，具体依赖隔离方案在执行前确认。
4. Go2 任务优先级、第一组轨迹、训练预算与最终部署范围在对应阶段前确认。

评审通过后先产出来源字段到新字段的完整映射表、逐文件迁移清单和测试用 golden 样本，
再按 P1–P6 小步实施。本文不授权自动启动长训练、推送 Git、同步服务器或下发实机动作。

## 10. 2026-10-30 实施对照

实际字段映射、恢复模式、HDF5 契约与命令见 [实现进度](supermimic-implementation.md)。
最终命令、测试计数及物理/跟踪表现的区别见 [本机验收记录](supermimic-validation-20261030.md)。

- P1–P3：新增严格配置、独立来源 reader / FK / MDP / 网络 oracle 与现有离线算法测试。
- P4：MuJoCo Warp 的真实物理采样、有界两算法训练、FP32/BF16、compile/graph、独立评测、
  checkpoint 保存及回合边界学习状态恢复已通过合成 GPU 测试。两个合成片段仍提前硬终止，
  不代表动作跟踪成功。缺真实 G1 数据，PhysX 未实现，不解除 CLI gate。
- P5：Go2 尚未实现，继续拒绝改 robot.name 冒充通用化。
- P6：TensorBoard 与两输入 TorchScript 已实现；原 Go2 exporter 明确拒绝。
  任务服务、ONNX、部署协议和实机验收未完成。
- 当前 budget 在完整逻辑更新边界检查，包含准备、排除评测；未实现任意时刻硬墙钟中断。
- 来源随机顺序仍保留；命名独立 RNG 流尚未作为新 recipe 推进。

本轮新增代码及既有未提交改动都保留在工作区，未自动提交或同步服务器。

公开 G1 数据获取及后续数值/物理验证已完成，不再要求用户提供数据路径，见 [真实数据补充验收](supermimic-lafan1-validation-20261030.md)。
