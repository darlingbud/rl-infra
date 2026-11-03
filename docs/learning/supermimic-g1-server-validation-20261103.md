# G1 正式配置服务器完整闭环验收

日期：2026-11-03。结论：**默认 G1 MuJoCo Warp 正式配置的有界训练、恢复、评测和导出链路通过，可以进入长训练收敛验证。**

## 环境与范围

- server2，NVIDIA RTX PRO 5000 Blackwell，48935 MiB；测试前 GPU 空闲。
- 独立目录：`/home/xiaoyang/work/rl-infra-g1-validation-20261103`。
- 代码快照：`48900b28be38be68ef1f26d457240ce953d02dd9`，记录源归档和输入 SHA256。独立快照无 `.git`，commit 由 deployment_manifest.json 记录，运行器另记录逐文件源码哈希。
- Python 3.11.16，Torch 2.7.0+cu128，MuJoCo 3.16.0，mujoco-warp 3.16.0，warp-lang 1.18.0。
- `.venv-tracking` 隔离安装固定依赖，复用原 Torch；外网下载慢时使用本机原始缓存 wheel 离线安装。
- 原 Isaac 环境仍为 MuJoCo 3.13.0 / Warp 1.17.0 / websockets 12.0；没有升级。G1 venv 使用 websockets 17.4，与继承的 Isaac 包元数据版本要求冲突，因此该 venv 专用于 MuJoCo Warp，不用于启动 Isaac。
- 40 个公开 LAFAN1 G1 片段，441,140 帧，50 Hz；显式网格齐全。仅重写 URDF mesh 路径，未修改物理参数。
- server3 原 Go2 进程 PID 177263 在测试结束后仍存活，未改动其 checkout 或服务。

## 正式参数与预算

实际保存配置与 `supermimic_g1_holomotion` 逐组核对：sim/task/observation/action/reward/network/normalization/algorithm/execution/evaluation 全部一致。

| 参数 | 实际值 |
| --- | --- |
| 环境数 | 4096 |
| Actor 历史 / 未来参考 | 10 / 10 帧 |
| Encoder、Decoder / WM / Critic | [2048,1024,512,256] / [2048,2048,2048] / [256,128] |
| 轨迹 latent | 32 |
| Replay | 1000 向量步，4,096,000 条经验 |
| WM | batch2048、window8、每逻辑更新10批 |
| Actor | batch4096、horizon32、microbatch512 |
| Critic | 5 epoch × 4 minibatch |
| 预热 | 64个向量步；500次WM单独逻辑更新 |
| 更新频率 | 0.4次逻辑更新/真实向量步 |
| BF16 / compile / CUDA graph | 全部开启 |

只覆盖资源路径与训练预算：主测试最多1800秒、1400向量步、510次逻辑更新，实际达到更新上限后结束。
恢复测试预算为累计512次逻辑更新、最多300秒；其余配方保持一致。30分钟配方的 H24/microbatch4096 未单独做规模验收。

## 实际结果

| 检查 | 结果 |
| --- | --- |
| 服务器配置/核心算法测试 | 初轮49 passed、2 skipped；补传原始 HoloMotion YAML 后补跑2 passed，51个选中测试均完成 |
| 来源配置对照 | 两套命名配方与 HoloMotion f52dd81 原始 YAML 核对通过 |
| 资源预检 | 通过 |
| 主测试真实向量步 / transition | 1339 / 5,484,544 |
| WM 逻辑更新 / optimizer step | 510 / 5100 |
| Actor / Critic optimizer step | 10 / 200 |
| 想象 transition | 1,310,720 |
| Replay 环形容量与恢复 | 满1000向量步；恢复后仍为4096环境、1000向量步 |
| 回合边界恢复新增更新 | WM20次、Actor2次、Critic40次；累计向量步1344 |
| 模型权重与统计量有限性 | 通过 |
| initial / final完整片段评测 | 各40片段完成评分 |
| checkpoint哈希 / TorchScript保存及加载后parity | 主测试与恢复测试均通过 |
| TensorBoard | 回报、完成率、更新计数、分阶段耗时均存在 |
| 主测试容量溢出 | 0 |
| 服务退出 | exit0，GPU已释放 |

主 checkpoint：`runs/supermimic_g1_holomotion/full-4096-bf16/checkpoints/final.pt`，SHA256：
`a5081c9c0a8cb8aaf3ae7c26d046136bdfce0137a934b2daa347e654e343bbf5`。
恢复 checkpoint SHA256：`9c16fcb949f436e5548f36f67ad595b6adbf104eac9df1d2cb2c009e171dba88`。
策略为 G1 两输入 TorchScript，不是 Go2 lowlevel-runtime 动作包，也没有实机验证。

## 显存与耗时

- 每5秒采样观测到GPU总显存峰值18386 MiB，约17.96 GiB；可能遗漏更短的瞬时峰值。
- 主测试 Torch 记录的峰值 allocated 为7,452,538,368 bytes，约6.94 GiB；不包括独立 Warp 分配器，与GPU总占用口径不同。
- 主训练运行器计时292.94秒，其中准备74.04秒、采样55.91秒、WM阶段87.45秒、Actor+Critic阶段64.15秒、独立评测3.22秒。
- 首次WM逻辑更新33.29秒，首次Actor+Critic56.35秒，包含懒编译等首次开销。
- 排除首次调用后，WM每逻辑事件平均0.1064秒（10批）；Actor+Critic每逻辑事件平均0.8671秒。
- 主进程外部计时301.09秒；恢复外部计时33.51秒，配对诊断16.03秒。基础验收流水线约368秒，环境准备和后续求解器检查另计。
- 第300向量步 training_wall_s=129.77秒，减去74.04秒准备后约55.73秒，仍包含首次WM编译；此时WM逻辑94次、Actor0次。

阶段计时未额外同步CUDA，属于主机墙钟近似归因；这里的短窗口均值不是长期吞吐或跨仓库严格性能基准。

## 求解器迭代上限检查

主测试4096个世界中4056个曾记录 solver/linesearch 迭代触顶，恢复测试117个；它们是全程累计“曾发生”的世界数，不是每一步的发生比例。
默认模型遵循来源 iterations=10、ls_iterations=10。MuJoCo Warp 将求解迭代触顶与接触/约束容量溢出放在同一bitset，当前分别记录，不把它们混为一类。

额外进行了固定动作的10/20/50迭代对照，没有修改正式配方：

- 80个名义开始/中段窗口、32步：未触发迭代上限，32步末物理位置分量差异小于0.04 mm，姿态角差异小于0.04°。
- 从真实Replay固定抽取2048个起点，恢复执行动作和域随机化上下文，重建物理状态并清空求解缓存；只比较一步数值敏感性，不宣称精确恢复旧接触缓存。
- 10/20/50迭代分别有7/2/0个起点触顶，容量溢出均为0。
- 10与50迭代相比：最大一步奖励差3.80e-7，平均绝对差2.60e-9，终止判断全部一致，均为46个终止。

抽样对照未发现明显状态/回报影响，保留来源10/10设置。该结果不替代长期接触质量或实机精度验收。

## 跟踪质量与模型预测边界

只完成10次主Actor更新（恢复另2次），完整片段完成率为0；主评测 normalized_return 从0.00185485到0.00181488，不作为收敛结果。

额外用当前正式大小模型做配对诊断：40片段×开始/中段×两种动作反馈×32步，无优化器更新。
想象动作最大绝对值分别0.4473/0.4863，越过±20比例为0。
想象策略模式32步归一化累计回报MAE为开始2.49个百分点、中段2.21个百分点；基座位置分量RMSE约4.92/6.80 cm，姿态角RMSE约10.43°/14.83°。
后两类状态误差仅统计有效物理前缀（40/28个32步有效配对），回报MAE保留全部40个窗口和失败尾部。
这些为训练集名义参数诊断，不是未见动作泛化或动作梯度有效性验收。动作噪声/边界映射对照、方向梯度验证仍为待办。

## 产物

本地完整摘要：`runs/server-g1-fulltest-20261103/summary.json`。
原始报告/日志/配置/TensorBoard：`runs/server-g1-fulltest-20261103/evidence/`；完整checkpoint保留在服务器独立目录。
额外求解器报告：同目录 `solver-sensitivity.json`、`solver-replay-sensitivity.json`。
服务器服务：`rlinfra-g1-formalcheck-20261103.service`，已结束。可复用执行脚本保存在本地 `runs/server-g1-fulltest-20261103/supervise.py`。
