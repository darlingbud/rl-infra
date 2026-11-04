# SuperMimic 接入实现进度

> 本文为接入阶段历史记录。当前配置与接口已清理，旧 URI 字段与导入转发不再支持；使用 `sim.robot.urdf`。当前入口和验证见 [核心清理记录](core-cleanup-20261104.md)。

更新：2026-11-03。对应 [接入 Spec](supermimic-integration-spec.md)。

## 当前状态

已实现配置、共享 G1 张量任务、完整 HDF5 reader、MuJoCo Warp 物理后端及独立的
SuperMimic / PPO 有界运行器，并执行了本机 GPU 的合成轨迹闭环。
已新增 [Go2 + Isaac Lab 共享任务入口](go2-shared-isaaclab.md)，完成有界物理训练、独立评测、
checkpoint 恢复和单帧 Actor 导出。**整体任务尚未完成**：来源 G1 PhysX、DR、跟踪收敛和训练服务 adapter 仍未验收。
G1 MuJoCo Warp CLI 已接通；Go2 使用独立 `go2_shared` 入口。短闭环通过不表示策略已学会。

两个 Hydra 入口 `supermimic_g1_reference` / `ppo_g1_reference` 继承同一份
`configs/experiment/_base/reference_g1.yaml`。旧 Mimic / AMP 组合保持原语义。

2026-11-03 新增两套显式 HoloMotion G1 配方，对照源为 `f52dd81`，均使用 29 自由度
G1、10 帧本体历史、10 帧未来参考、32 维轨迹 latent、原版 Encoder/Decoder/Critic/WM：

| 配置入口 | 学习率 | 想象长度 | Actor microbatch | 训练预算 |
| --- | --- | --- | --- | --- |
| `supermimic_g1_holomotion` | 0.0002 | 32 | 512 | 2 小时 |
| `supermimic_g1_holomotion_30min` | 0.0004 | 24 | 4096 | 30 分钟 |

二者均为 4096 环境、1000 向量步 Replay、64 步收集预热、UTD=0.4、
500 次世界模型逻辑预训练（每次 10 批）、WM batch=2048/window=8、
Actor batch=4096、Critic 5 轮×4 minibatch、BF16 MLP、compile 与 Warp 图捕获。
默认配方每 15 分钟保存、每 30 分钟评测；30 分钟配方按来源每 60 分钟触发周期任务，
结束时仍有 final checkpoint/完整片段评测。任务、奖励和动作映射继承原 G1 共享契约。

配置检查（不启动训练）：

```bash
.venv-tracking/bin/python -m rl_infra.cli.config experiment=supermimic_g1_holomotion
.venv-tracking/bin/python -m rl_infra.cli.config experiment=supermimic_g1_holomotion_30min
```

`robot.urdf` 与 `motion.manifest` 必须显式选择真实 G1 URDF/网格和 HDF5 manifest；
不绑定本机外部 checkout，不用 Go2 54 条轨迹替代。G1 CLI 已支持 MuJoCo Warp；
PhysX 继续明确拒绝，不自动切换后端。没有启动长训练或修改正在运行的 Go2 配置。

```bash
.venv-tracking/bin/python -m rl_infra.cli.config experiment=supermimic_g1_reference
.venv-tracking/bin/python -m rl_infra.cli.config experiment=ppo_g1_reference
```

`train --preflight` 只检查配置、URDF/网格和 manifest 元数据，不启动 GPU，也不宣称
验证 HDF5 数值、运行时或收敛，`resources().training_ready` 仍为 false。
`train` 使用真实运行器，检查固定依赖版本、CUDA、HDF5 数组，再启动物理训练。
G1 入口、来源采样/更新核对和真实数据 CLI 验收见 [G1 补齐记录](supermimic-g1-audit-20261103.md)。

## 实际字段与实现消费方

| 所有者 | 实现与实际行为 |
| --- | --- |
| runtime / schema_version | config/runtime.py 分派 TrackingExperiment；CLI 调用 G1 Warp 运行器，拒绝 PhysX |
| robot | model.py 从显式 URDF 编译来源 G1；29 SDK 关节 / 14 跟踪刚体顺序严格检查 |
| sim | MuJoCo Warp 消费 physics_dt / control_substeps / self_collisions；不替换后端 |
| motion | reference_hdf5.py 读取全片段；初始 XY/yaw 开关实际生效；manifest 顺序保留 |
| task / reward | factory.make_task 传入阈值与奖励配置；真实/想象调用同一 MDP 与可微 FK |
| observation | 历史重复首帧、未来帧末端夹持、显式来源布局及噪声；关闭噪声不污染其他实例 |
| action | transform 保留 raw/executed/PD target；物理后端内部执行配置裁剪 |
| network / normalization | 宽度、latent、eps/max_count/output eps 到达实际网络；MLP 精度按实例持有 |
| algorithm=supermimic | replay、WM 拟合、想象、价值、精确 schedule 与来源学习率衰减 |
| algorithm=reference_ppo | rollout、GAE、原始动作 log_prob、多轮/微批更新；timeout 使用 reset 前 next state |
| train | seed、环境数、预算与周期 checkpoint；支持 weights_only / episode_boundary 的内部运行器恢复 |
| execution | FP32/BF16、compile、CUDA graph、phase cache release、policy_microbatch |
| evaluation | 独立物理实例与 RNG fork；完整计划片段作为评分分母；失败尾部不被删除 |
| machine / 日志 | 显式 CUDA device；输出目录不覆盖；metrics.jsonl、TensorBoard、结果或失败报告 |

SuperMimic Actor 在真实向量步更新统计，Critic 使用真实起点与想象展开；PPO 在 rollout
边界更新并在采样/更新期间冻结。来源初始化的 WorldModel RNG 前缀仍保留。
来源想象动作不增加裁剪；物理执行使用共享 transform。

## HDF5 契约与来源对比

生产 reader 不 import 外部 HoloMotion，也不引入其整个训练框架。

- 必须显式给出 SDK `dof_names`、`root_quaternion_order=xyzw`、顶层及每片段 50 Hz。
- 每片段显式声明 `shard/start/length`；检查重复 JSON 键、片段重叠、负索引和 shard 越界。
- shard 限于 manifest bundle 内；数组宽度为 3/4/29，长度一致、数据有限且四元数为单位长度。
- 若存在 frame_flag，则必须表示完整片段；不拆窗、不填充，不跨片段计算速度。
- HDF5 路径保持来源 50 Hz，不暗中重采样；CSV 路径保留来源的插值与 SLERP。
- 最小长度同时考虑历史、未来、想象和 WM window，不照搬固定 44 帧。
- 与原 `Hdf5RootDofDataset` / 原 MotionLib 独立比较位置、姿态、速度、FK、goal 及边界。
- 真实 G1 FK 与 MuJoCo 的刚体位置、姿态、线/角速度比较；两种观测布局与原 MDP
  比较观测、Critic 特征、奖励各项、终止与梯度。有限差分避开 clamp / 关节限位折点，使用 FP64。

来源 HEAD 复核仍为 `f52dd81ae935a828b0296f5ee0f833beb7378bf0`，工作区干净。
来源 G1 meshes 软链接指向未填充的 HoloMotion_assets 子仓库。
**测试显式重写临时 URDF 的 mesh 文件名，使用同一来源仓库 holoretarget 的网格**；
未改关节、惯性、执行器或其他属性。生产路径不提供静默 mesh fallback。
初轮测试使用两个明确构造的 64 帧片段。后续已自行下载来源指定的 40 个公开 G1 LAFAN1 片段，
转换为 441,140 帧 HDF5，并通过原 reader 全数据 golden 与两算法实际 GPU 短闭环。
详见 [真实数据补充验收](supermimic-lafan1-validation-20261030.md)。

## GPU 生命周期与恢复

运行器输出冻结配置、任务契约、输入/代码哈希、运行环境、checkpoint、事件、评测与推理导出。
`training_result.json` 仅在确实完成策略更新、保存及所选评测后写入；异常记录 training_error.json。
计数区分真实向量步/转移、世界模型事件/优化器步、Actor/Critic 优化器步与想象转移。
预算在完整逻辑更新边界检查；PPO 不为预算切碎逻辑 rollout，schedule 不切碎同一步的事件组。
准备时间、采样、优化、评测分别记录；墙钟包含准备时间，排除独立评测。

checkpoint 包含网络、normalizer、优化器、RNG、时钟、来源/输入/配置契约及 SuperMimic replay/课程。
`weights_only` 恢复 Actor；`episode_boundary` 恢复学习状态并重新 reset 所有物理回合/历史。
PPO 保留下一 rollout 边界要消费的统计输入；SuperMimic 使用独立 break_after 防止 replay 跨重启窗口。
两者都不宣称恢复原生物理接触求解器或精确延续原轨迹。PhysX 恢复继续拒绝。

TorchScript 推理导出为 **history + goal 两输入**，包含冻结归一化并验证重载输出。
编译后的网络先重建 eager 结构，再严格加载权重导出。
`tracking_torchscript` / `tracking_two_input_v1` 与原 Go2 64D 接口不同，标记
`lowlevel_runtime_compatible=false`。没有新增 lowlevel-runtime 协议，没有实机验收。

## 环境与可复核测试

项目内 `.venv-tracking` 通过 `--system-site-packages` 复用原 env_isaaclab 的 Torch，
在项目虚拟环境内安装物理及 oracle 依赖，未改写原环境。
依赖清单见 `environments/requirements_tracking_warp.txt`。

- 本机 RTX 4060 Laptop，8 GiB；驱动 580.178.04；Torch 2.7.0+cu128。
- 固定来源物理 ABI：MuJoCo 3.16.0、MuJoCo Warp 3.16.0、Warp 1.18.0。
- 沙箱内看不到 GPU；GPU 测试通过权限流程在沙箱外运行。
- 本机继承的 Isaac Sim 为 5.1.0.0，来源 recipe 使用 5.0 / Lab 2.2；明确报不兼容/未验收。
- 该虚拟环境继承了其他项目的包，`pip check` 存在 Isaac click/websockets 及 transformers
  的依赖冲突；不宣称其是合格的 PhysX 环境，也未修改原 env_isaaclab。

CPU / 来源 golden / 旧训练和导出核心回归：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
HOLOMOTION_SOURCE=/home/donquiheto/Zotero/supermimic/HoloMotion \
.venv-tracking/bin/python -m pytest \
  tests/config tests/tracking tests/deployment_export tests/policy \
  tests/infrastructure tests/learning -q -p no:cacheprovider
```

GPU 矩阵（需要沙箱外 GPU 权限；TRACKING_GPU_OUTPUT 必须是新的产物目录）：

```bash
TRACKING_GPU_TESTS=1 \
HOLOMOTION_SOURCE=/home/donquiheto/Zotero/supermimic/HoloMotion \
TRACKING_GPU_OUTPUT=runs/tracking-validation-new \
WARP_CACHE_PATH="$PWD/runs/tracking-validation-20261030/warp-cache" \
TORCHINDUCTOR_CACHE_DIR="$PWD/runs/tracking-validation-20261030/torch-cache" \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
.venv-tracking/bin/python -m pytest tests/tracking/test_gpu_lifecycle.py -q -p no:cacheprovider
```

当前日志和 JUnit：`runs/tracking-validation-20261030/`。
最终 GPU 输入、输出与 checkpoint：`runs/tracking-validation-20261030-delivery/`。
每算法每个 fresh 测试最多 24 个向量步 / 4 次算法更新；eager 恢复测试继续到累计 6 次。
结果计数与最终验收表见 `docs/learning/supermimic-validation-20261030.md`。
短测试模型不用于实机，也不表示收敛或复现论文成绩。

## 未完成工作与资源缺口

1. 公开 G1 LAFAN1 数据已自行获取，真实片段短训练/评测链路已通过；默认 H32/microbatch512 的4096环境训练闭环已通过[服务器验收](supermimic-g1-server-validation-20261103.md)；跟踪收敛、其他规模配方和完整资产 bundle 验收仍未完成。
2. PhysX 状态/动作适配与独立 runner/evaluator 仍需实现；需独立来源兼容环境，不能覆盖现有 5.1。
3. Go2 名称化/维度通用化、真实/想象奖励输入与梯度表仍需实现。接触力、applied torque 等缺项不得补零。
4. 现有任务服务与结果页面 adapter 尚未接入；当前仅有运行器产物/TensorBoard。
5. ONNX、Go2 部署包与 lowlevel-runtime 协议不在已验证能力内，外部协议扩展仍需用户确认。
6. G1 Warp CLI 已接通且通过有界真实数据闭环；默认 H32/microbatch512 的4096环境训练闭环已实测通过；长训练收敛仍需独立验收，不能由有界测试推断。
