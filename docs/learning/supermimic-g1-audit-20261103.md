# G1 来源核对与入口补齐

日期：2026-11-03。对照 HoloMotion `f52dd81ae935a828b0296f5ee0f833beb7378bf0`。
本次完成 G1 MuJoCo Warp 训练入口和日志补齐，并复核已有学习循环；没有修改 Go2 在跑任务。

## 来源核对

| 环节 | HoloMotion 原实现 | rl-infra 核对结果 |
| --- | --- | --- |
| 入口 | `holomotion/scripts/training/train_supermimic.py` 调用实际训练生命周期 | 原 G1 CLI 无条件拒绝；现接入 `learning/runtime/tracking/runner.py` |
| 真实采样 | 向量环境交互，更新 real-data normalizer，写入时间×环境 Replay | 已实现；不是从参考轨迹直接当作真实转移 |
| 有效起点 | `src/algo/supermimic/learner.py::sample_valid_starts` 每批取 `2B` 候选，筛选 `f+H<=clip_end` | 已一致；新增 4096 起点测试，覆盖重复抽样、参考末端排除、重置历史填充及无可用起点报错 |
| Actor | `learner.py::policy_update` / `imagination.py`，完整逻辑 batch 一次 optimizer step | 已一致；验证完整 batch 与 microbatch 两条路径均为一次 |
| Critic | 固定本批想象状态/λ-return，5 epoch 各 4 minibatch | 已一致；拦截真实 optimizer.step 验证 20 次，不仅检查统计计数 |
| 完整片段评分 | `src/evaluation/reference_tracking/evaluation.py`，0.1×完整计划步数为分母，失败尾部不删除 | 保留 G1 分母；增加整段无失败完成率，并将评测写入 TensorBoard |

本次没有改写已对齐的 Actor/Critic 方程。G1 默认动作仍为 default pose + context offset + scaled residual。
物理动作执行裁剪，想象动作遵循原实现。两套来源配置仍为：
`supermimic_g1_holomotion`、`supermimic_g1_holomotion_30min`。

## 入口和指标

```bash
# 必须提供实际 URDF（含可用网格路径）和 G1 HDF5 manifest。
.venv-tracking/bin/python -m rl_infra.cli.train --preflight \
  experiment=supermimic_g1_holomotion \
  robot.urdf=/absolute/path/g1.urdf motion.manifest=/absolute/path/manifest.json

# 以下会启动完整来源配方，4096 环境，需要足够显存；本次没有执行这个长训练命令。
.venv-tracking/bin/python -m rl_infra.cli.train --run-name g1-holomotion \
  experiment=supermimic_g1_holomotion \
  robot.urdf=/absolute/path/g1.urdf motion.manifest=/absolute/path/manifest.json
```

`--preflight` 明确仅验证资源元数据和配置；不 import Torch/物理 SDK，不声称 GPU、HDF5
数组或训练质量已验证。实际训练才验证固定依赖版本、CUDA 和完整数组。输出目录不覆盖；
未实现的 PhysX、GUI/Rerun 请求明确报错，不自动替换后端。

G1 TensorBoard 保留 `clock/*`、`reward/real_mean_step_reward`、`optimization/*`，新增：

- `Evaluation/normalized_return`、`Evaluation/completed_clip_fraction`：周期/最终真实物理完整片段评测。
- `optimization/world_last_step_normalized_mse`：有效窗口末步归一化状态预测误差；不是回报预测准确率。
- `optimization/world_gradient_norm_before_clipping`：最近一批世界模型裁剪前梯度。
- `optimization/actor_gradient_norm_before_clipping`、`imagined_normalized_step_reward`、`imagined_survival`。

想象存活率不能当作完整片段完成率；Critic loss 目前为最近 minibatch loss。

## 实际验证

配置和 tracking 回归：190 passed、21 skipped。跳过项需要显式 GPU/数据开关；另行执行了下面的真实 GPU CLI 测试。
来源 YAML oracle 使用上述本地 HoloMotion checkout，核对两套命名配方。

本机 NVIDIA RTX 4060 Laptop GPU，MuJoCo 3.16.0 / mujoco-warp 3.16.0 / warp-lang 1.18.0。
使用公开 LAFAN1 全部 40 个 G1 片段（441,140 帧）作为真实输入；网络缩为隐藏层 16、
2 个物理环境、FP32 eager，保留 10 帧历史、10 帧未来参考、24 步想象和 Critic 5×4。
为限制验证范围，WM batch/window 和预热也显式缩小；不代表验证了默认规模或预热预算。

实际 CLI 完成：10 个真实向量步、20 个 transition、2 次世界模型优化、2 次 Actor 优化、
40 次 Critic 优化、384 个想象 transition；物理 capacity overflow 和 solver limit 均为 0。
模型权重、完整 40 片段评测、TensorBoard 标量和 TorchScript 推理（输入 `[2,10,93]`、
`[2,730]`，输出 `[2,29]`）均已检查。运行器约 6.55 秒，pytest 共 10.28 秒。

产物：`runs/tracking-g1-cli-20261103/cli-supermimic/supermimic_g1_reference/smoke/`；
日志和 JUnit：`runs/tracking-g1-cli-20261103/cli-smoke.log`、`cli-smoke.xml`。
复跑需给 `TRACKING_REAL_OUTPUT` 新目录，避免覆盖旧结果：

```bash
TRACKING_REAL_LAFAN1=1 TRACKING_REAL_OUTPUT=runs/tracking-g1-cli-new \
HOLOMOTION_SOURCE=/home/donquiheto/Zotero/supermimic/HoloMotion \
WARP_CACHE_PATH="$PWD/runs/tracking-validation-20261030/warp-cache" \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
.venv-tracking/bin/python -m pytest \
  tests/tracking/test_real_lafan1.py::test_g1_cli_real_motion_history_and_source_critic_updates \
  -q -p no:cacheprovider
```

补充：默认 H32/microbatch512 的4096环境规模已通过服务器完整闭环，见[服务器验收](supermimic-g1-server-validation-20261103.md)。
未完成项：G1 PhysX 后端、H24/microbatch4096单独规模验收、完整来源 DR/评测协议对齐、长训练收敛和实机部署。
本次只是打通并验证训练链路，没有宣称论文复现或部署可用。

## 想象轨迹可信范围复核

后续核对 HoloMotion `src/algo/supermimic/training.py::save` 发现，其每次保存都会调用
`dynamics_diagnostics(seed+997, horizon=wm_window)`；rl-infra 已移植该函数，但此前 G1 runner
未调用。现补为 initial、周期和 final checkpoint 同步输出 `world_diagnostic_<label>.json`，
并记录 `WorldModelDiagnostics/step_<k>/*` TensorBoard 标量。仅 SuperMimic 启用，PPO 无 WM。
Replay 不足时明确输出 available=false，不用零误差代替。局部采样 Generator 不改变训练 RNG。

诊断以真实 Replay 起点和记录动作逐步展开，报告基座位置/姿态/速度、关节位置/速度物理误差，
及两种明确标注分母的归一化误差。默认仅覆盖 WM 训练窗口 8 步，不能证明 Actor 的 32 步可信；
样本可能参与过 WM 拟合，不是独立 holdout。完整片段真实评测验证策略表现，也不直接验证 WM。

两边均无模型 ensemble、不确定性门限或按模型误差动态截断想象。软终止只依赖预测高度和倾斜，
不是预测可信度。Actor 后续回报按存活概率衰减，Critic 仍等权拟合全部想象状态。
此次只补来源已有诊断输出，不改变 H、终止或 Critic 权重。

## 待办：验证想象动作的噪声与执行范围一致性

状态：未执行；先记录，不改变现有 HoloMotion 配方。

- [ ] 分别统计真实采样和想象动作的绝对值 P99、最大值、逐元素越过 ±20 的比例、裁剪前后差值，以及有任一关节越界的轨迹比例。
- [ ] 明确区分动作探索噪声（真实采样 std=0.1、想象不加）和观测噪声（两者均有）；检查两者引起的状态/动作分布差异。
- [ ] 从相同真实起点，比较 Actor 动作在 WM 与真实仿真中展开 1/8/24/32 步的状态和累计回报误差，报告有效窗口数；禁止把 Replay 训练误差当作独立 holdout。
- [ ] 用同种子、同预算对比原配方、真实与想象统一动作边界、想象增加动作噪声三个条件；分别检验，避免同时改变两个因素。统一边界时评估硬裁剪零梯度或平滑映射引入的变化。
- [ ] 以完整片段真实 normalized return、完成率、多种子差异和动作越界率评估；不能仅凭想象回报决定修改。
- [ ] 单独核对评测协议：HoloMotion 原生评测不裁剪动作，rl-infra 物理后端会裁剪。超出 ±20 时两者不等价。

## 重置与数据边界复核

对照 HoloMotion `src/env/reference_tracking/warp_backend.py::step/reset/sample_frames`，G1 当前：
先执行物理动作，捕获终止前 s1、奖励、执行动作、旧上下文和旧参考帧，之后才重置环境。
Replay 保留终止那一步，WM 窗口通过 done 屏蔽其后样本。新回合 ep_step=0、上一动作=0，
Actor 历史在下次采样时用新首帧重复填满；Replay 历史通过 ep_step 和可用缓存长度限制回溯。

训练从参考片段内部采样起点，不必从第零帧开始；按 50 帧 bin 做均匀/困难/平滑困难混合采样。
reset 从参考 p/R/v/w/q/qd 初始化，再加来源扰动；关节位置裁剪到硬限位。
摩擦和关节目标偏移每回合重采样，质心偏移在环境构建时采样并跨回合保持。
失败、到片段末尾或达到 500 控制步（10 秒）均结束训练回合；完整片段评测取消该 500 步限制。

## 优化器、数值处理与缓存释放复核

对照 HoloMotion `src/algo/supermimic/learner.py/networks.py/imagination.py/training.py`：
WM/Critic 为 Adam 默认 betas=(0.9,0.999)，Actor 为 Adam betas=(0.9,0.95)，均无 weight decay。
三者共用按 world_updates 逻辑计数计算的余弦学习率，250000 次衰减到初始值的 3%，不是按 WM
实际 optimizer.step 次数或真实向量步计数。默认初始 2e-4，30 分钟配置 4e-4。
WM/Critic 梯度范数裁剪 1.0；Actor 先跨 microbatch 累积，范数裁剪 1.0，再逐元素裁剪 ±0.1。

BF16 仅对 MLP autocast，参数/优化器状态以及状态更新、FK、奖励保留 FP32 路径，无 GradScaler。
compile 覆盖 world_loss、imag_step、reward_term、critic_input；不代表整个 runner 被编译。
Warp graph 捕获物理子步，不捕获完整 Actor/WM/Critic 学习循环。microbatch 旨在保持整批目标和
更新次数；已有梯度/RNG 对照与 GPU 开关矩阵验收，不声称跨精度/编译后逐位一致。

发现并修正来源差异：旧 G1 runner 每个采样/更新周期后无条件 empty_cache；HoloMotion
SuperMimic 使用 `PhysicsCachePressure.before_launch()`，只在下次物理执行前显存余量不足、
可回收 Torch 空闲缓存至少 256 MiB 时释放。现移植原策略，保留来源与哈希到迁移清单；
reference PPO 原有周期释放保持不变。metrics.jsonl 和 training_result.json 写入 cache_pressure
统计，包含检查/释放次数、检查/释放耗时。补记 optimization/learning_rate。
该改动未进行同预算性能基准，不能据此量化提速，也不解释此前 Go2 训练耗时。

本轮验证：配置/tracking 回归 195 passed、21 skipped（需要 opt-in）；另外执行真实 G1 CUDA
CLI smoke，2 环境、10 向量步、2 次 Actor/40 次 Critic 更新，通过。缓存检查 10 次、释放 0 次，
表明显存余量充足时不会强制清缓存；压力触发与指定设备释放由来源迁移的 5 项 CPU 测试覆盖。
GPU smoke 产物：`runs/tracking-g1-cache-20261103/`。本轮 smoke 为 FP32 eager，不替代默认
BF16/compile/graph 的规模与性能验收。

## 完整片段评测协议复核

对照 HoloMotion `src/evaluation/reference_tracking/evaluation.py::FullClipEvaluator` 的 native
协议（不声称对齐 canonical_gpu_v1）。双方各片段从参考首帧的完整状态开始，重复首帧建立历史，
上一动作=0；关闭观测噪声、动作探索噪声、重置扰动和域随机化，摩擦=1，关节目标/质心偏移=0。
每片段独立物理世界，取消训练 500 步回合限制；失败或到片段末尾才结束，不自动开始新回合。

片段长度 L 帧对应 L-1 次转移。累计奖励不折扣，分数为 reward_sum/[0.1*(L-1)]，包括终止
那一步，失败后未执行的尾部按零回报保留在分母。主指标为各片段分数等权平均；另补来源的
frame_weighted_normalized_return，避免混淆长片段加权口径。负奖励可能导致负分，不强行裁到0。
completed_clip_fraction 要求执行完整计划长度且未触发失败；complete 仅表示评测任务完成。
高度误差>0.25m 或 |R_ref[2,2]-R[2,2]|>0.8 触发失败；不等同于严格跟踪合格。

本轮补齐：训练前 initial（恢复时 resumed）评测及 step=0 的 TensorBoard 基线；周期/最终
评测共用同一入口、验证 complete；逐片段 total_reward、normalized_return、failed、计划/执行步数，
根部和全局跟踪刚体位置平均误差（mm），以及帧数加权回报。误差仅统计实际执行部分，不把未执行
尾部伪造为零误差。保留已有输出字段，同时添加噪声/随机化/控制周期/动作边界协议元数据。
独立评测使用 fork_rng 保持训练随机序列，耗时单独累计并从训练墙钟预算中排除。

保留的显式差异：当前物理后端裁剪动作到 ±execution_clip，HoloMotion native evaluator 不裁剪；
输出协议命名为 rl_infra_g1_warp_execution_clip_v1 并记录双方边界，不能冒充完全一致的 native
协议。原仓库完整逐步 rollout trace 尚未在 G1 评测输出中补齐；此处新增的是标量和逐片段汇总。

验证：真实数据 SuperMimic CLI（initial/final 40 片段）通过，真实数据 reference PPO 有界回归
通过，独立 GPU 评测隔离测试通过：同进程调用前后的 CPU/CUDA RNG、策略权重及统计量逐位不变。
跨独立 smoke 的最终权重仍有浮点差异，不宣称两次训练逐位等价。产物分别位于
`runs/tracking-g1-evaluation-20261103/` 和 `runs/tracking-g1-evaluation-ppo-20261103/`。
G1 当前评测与训练同步串行，片段在独立世界中并行；尚未实现 Go2 那种独立进程异步评测。

## 训练计数与耗时口径复核

来源 `src/algo/supermimic/training.py` 的 collection_seconds 是主机墙钟，world_update_seconds
覆盖一次 WM 逻辑事件的全部 wm_batches；actor_update_seconds 包括 Actor 和随后所有 Critic 更新，
不是纯 Actor 耗时。原 rl-infra 只累计 collection_s/optimization_s，不能独立定位 WM/Actor/Critic。

本轮补充每个采样/更新周期的 phase（replay_warmup/world_only/joint_learning，PPO 单独标记）和
phase_timings；TensorBoard 写入 Timing/collection_host_s、world_update_host_s、actor_host_s、
critic_host_s、actor_critic_update_host_s、optimization_host_s。结果保存 phase_host_totals、
first_call_host_s、checkpoint_and_diagnostics_s、export_s。Actor 阶段包含起点采样/历史准备、
想象、目标、反向传播及 Actor step；Critic 阶段含输入统计、目标构造及多轮拟合。
actor/critic 子阶段嵌套于 actor_critic_update_host_s，不能重复相加；PPO 使用联合优化器，不把
共享更新耗时伪装成独立 Actor/Critic 时间。checkpoint 计时包含伴随的 WM 诊断和序列化。

不额外 CUDA synchronize，避免每步计时改变执行流水线。计时为主机墙钟，CUDA 异步工作可能在
相邻阶段的同步点被计入，因此子阶段归因是近似值，不是 GPU kernel profiler。
first_call 包含首次执行、潜在懒编译和优化器初始化等，不称为精确编译耗时。比较稳定速度时应
排除首次调用，并按每次逻辑事件归一，不能将含零更新周期的平均值当作单次更新耗时。

training_wall_s 含准备、编译、checkpoint、日志和导出，排除完整评测（含评测 JSON/TensorBoard
输出）；process_wall_s 含这些评测。但两者起点在运行时检查、输入哈希和配置 snapshot 之后，
不含 Python/CLI 启动及上述前置检查，不代表 shell 端到端耗时。后者须外部计时。
preparation_s 覆盖模型/数据/学习器/物理实例准备，懒编译可能发生在首次更新而非该字段中。

比较时同时报告 num_envs、真实向量步/转移、WM 逻辑/优化器更新、Actor/Critic optimizer step、
想象 transition，以及所处预热阶段。默认 G1 到向量步300仅有94次WM逻辑事件（940次优化），
Actor/Critic 均为0；不能与已经进入联合学习的300步直接比速。

本轮验证：配置/tracking 回归 195 passed、22 skipped；另行执行真实数据 SuperMimic/PPO GPU
短闭环，两项通过。新增计时字段、阶段标签、计时累加与 TensorBoard 写入均已核验，Actor 2 次 /
Critic 40 次的原计数保持正确。产物：`runs/tracking-g1-timing-20261103/`。
本轮为小网络 FP32 eager smoke，不作为默认 BF16/4096环境的吞吐基准，也不据此判断正式训练瓶颈。

## 待办首轮执行：动作范围与配对物理预测诊断

新增可复用入口 `python -m rl_infra.cli.diagnose_g1`，对照来源 recorded-action diagnostic 扩展，
不改变训练算法。工具检查 checkpoint 格式、全部已记录源代码哈希和输入文件哈希；显式 URDF
可更换路径但必须内容相同。仅加载现有权重，不恢复 Replay/优化器训练；最多64个片段，每组32步。

两种模式：

- physical_policy_recorded_actions：Actor 读取真实观测，真实物理和 WM 使用同一执行动作序列。
- imagined_policy_open_loop：Actor 读取预测观测；WM 使用原始动作，真实物理使用同一动作的裁剪结果。

每个片段选择开始与可用范围中段，共4个条件。物理使用名义评测参数，无 reset/域随机化，
双方保留同一局部种子的观测噪声，不添加动作探索噪声，以隔离模型/反馈/裁剪的影响。
输出全 rollout 与真实有效前缀分别统计的动作 P99/最大值、越界元素/轨迹比例和裁剪差值，
以及1/8/24/32步状态误差和归一化累计回报 MAE。真实终止那一步保留，之后状态目标不计入误差；
有效配对为0时不伪造零误差。累计回报统一使用固定horizon分母，真实失败尾部为0，预测回报按
软存活率衰减，不折扣。本工具并不验证动作梯度，也不代表添加动作噪声的对照实验已完成。

本次使用的是 `tracking-g1-timing-20261103` 的小网络FP32 checkpoint：真实采样20条、WM优化
2次、Actor优化2次、Critic优化40次。它不是经过充分训练的G1策略，不能据此判断正式模型收敛、
最佳horizon、噪声或边界映射的优劣。

40个真实LAFAN1片段，4条件×40世界×32步，全部完成，无优化器更新。
想象策略模式的动作范围：开始点最大绝对值0.02793、P99=0.01709；中段最大0.04477、
P99=0.02670；越过±20比例均为0，裁剪差值均为0。仅说明这个早期模型未触及边界。

| 想象策略位置 | 预测步数 | 有效状态配对 | 基座位置分量RMSE | 姿态角RMSE | 归一化回报MAE |
| --- | --- | --- | --- | --- | --- |
| 片段开始 | 8 | 40 | 4.90 cm | 11.17° | 24.28个百分点 |
| 片段开始 | 24 | 40 | 10.74 cm | 30.49° | 31.19个百分点 |
| 片段开始 | 32 | 40 | 13.66 cm | 39.73° | 64.05个百分点 |
| 中段 | 8 | 39 | 8.44 cm | 19.35° | 9.83个百分点 |
| 中段 | 24 | 34 | 21.13 cm | 45.67° | 18.34个百分点 |
| 中段 | 32 | 27 | 23.47 cm | 51.37° | 31.54个百分点 |

位置数值是XYZ分量平方平均再开根，不是欧氏距离RMSE；状态误差仅对真实有效前缀计算，回报MAE
对全部40条固定时长窗口计算，不能混淆两者样本口径。晚期状态误差还存在存活样本选择效应。

新增2项CPU测试覆盖动作边界（恰好20不算越界）、按轨迹/元素统计、空有效集和失败后状态排除，
均通过。最终真实GPU报告：`runs/tracking-g1-action-validation-20261103-final/diagnostic.json`。
记录的动作范围/长时误差均来自这个smoke模型；原待办的正式checkpoint验收、多种子噪声对照、
边界映射对照和动作梯度验证保持未完成。

```bash
WARP_CACHE_PATH="$PWD/runs/tracking-validation-20261030/warp-cache" \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
.venv-tracking/bin/python -m rl_infra.cli.diagnose_g1 \
  --checkpoint runs/tracking-g1-timing-20261103/cli-supermimic/supermimic_g1_reference/smoke/checkpoints/final.pt \
  --robot-urdf runs/tracking-lafan1-20261030/supermimic-inputs/g1.urdf \
  --output runs/tracking-g1-action-validation-new
```

## 服务器正式规模验收补充

server2已完成4096环境、大网络、BF16/compile/CUDA graph、原版预热下的完整有界训练、恢复、评测和导出，
并补做求解器数值敏感性检查。详细计数、显存、耗时和边界见[服务器验收报告](supermimic-g1-server-validation-20261103.md)。
