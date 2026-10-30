# SuperMimic / PPO 本机验收记录：2026-10-30

**补充：公开 G1 LAFAN1 数据已自行下载并通过真实数据短闭环；见 [补充报告](supermimic-lafan1-validation-20261030.md)。以下保留首轮合成测试记录。**

整体任务未完成。本次完成的是独立来源数值核对、共享 G1 HDF5 / FK / 任务、
MuJoCo Warp 有界合成轨迹生命周期与推理导出验证。CLI gate 保留。

## 最终测试结果

| 验证 | 最终结果 | 证据 |
| --- | --- | --- |
| CPU、来源 oracle、旧配置/训练/导出核心回归 | 208 passed，17 skipped；23.01 s | runs/tracking-validation-20261030/cpu-delivery.log、cpu-delivery.xml |
| 实际 GPU 测试 | 17 passed，2 warnings；50.37 s | runs/tracking-validation-20261030/gpu-delivery.log；runs/tracking-validation-20261030-delivery/gpu.xml |
| 已保存产物一致性 | 18 份运行的源码/输入/checkpoint/推理文件哈希通过 | runs/tracking-validation-20261030-delivery/validation_summary.json |
| wheel 构建 | 通过；新模块和两份许可证入包 | runs/tracking-validation-20261030/wheel.log |

CPU 命令中的 17 项 skip 均为单独 opt-in 的 GPU 测试；随后已通过沙箱外 GPU 命令执行。
独立来源 oracle 通过 HOLOMOTION_SOURCE 显式开启，包含真实源 reader、真实 G1 FK、两种观测布局
与源 MDP/梯度比较，以及源网络初始化/输出比较。未将复制后的测试当成唯一 oracle。

命令见 [实现说明](supermimic-implementation.md#环境与可复核测试)。
本次 GPU 命令另设 `TRACKING_GPU_OUTPUT=runs/tracking-validation-20261030-delivery`。

## 真实执行的更新与评测

16 个 fresh 训练运行覆盖：
两算法 × FP32/BF16 × eager / CUDA graph / compile / compile+graph。
另外两个 eager 测试各包含一次回合边界恢复；另有一个专门测试 reset 前 next_state、动作裁剪与边界。

| 运行类型 | 向量步 | 真实转移 | WM 事件/优化器步 | 策略优化器步 | Critic 优化器步 | 想象转移 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 每个 SuperMimic fresh | 12 | 24 | 4 / 4 | 4 | 8 | 16 |
| SuperMimic 恢复后累计 | 14 | 28 | 6 / 6 | 6 | 12 | 24 |
| 每个 PPO fresh | 16 | 32 | 0 / 0 | 8 | 8 | 0 |
| PPO 恢复后累计 | 24 | 48 | 0 / 0 | 12 | 12 | 0 |

恢复运行的 `run_increments` 单独记录本次新增的向量步和更新，不把累计计数冒充新增训练。
SuperMimic replay 恢复测试还检查 break_after 存在；原奖励与 done 标签不被改写。
恢复语义是学习状态继续、物理回合重启，未宣称恢复接触求解器状态。

所有 18 个最终训练结果的物理 capacity overflow / solver limit 位均为 0。
Warp 初始化期间有两条 `overflow encountered in cast` NumPy 警告，保留在日志中，未隐藏；
运行器的实际物理状态/容量位检查与 finite 检查均通过。

**动作跟踪表现未通过验收。** 每次评测两个合成片段都提前硬终止。
计划每片段 63 个转移；PPO 实际为 42 / 43，SuperMimic 为 42 / 44。
`complete=true` 表示所有评测试验已结束；不表示执行满全长或未失败。
得分按完整计划分母计算，失败尾部保留在分母里。
这些短测试不能证明收敛、真实动作能力或论文结果复现。

## 可复核产物

最终目录：`runs/tracking-validation-20261030-delivery/`。

- `{ppo,supermimic}-{fp32,bf16}-compile{False,True}-graph{False,True}/`：16 组 fresh 运行。
- `{ppo,supermimic}-episode-boundary-resume/`：2 组学习状态恢复。
- 同目录下 `*-inputs/` 保留对应 URDF、manifest 与合成 HDF5，避免依赖 pytest 临时文件保留周期。
- 每组包含 resolved_config、source_manifest、task_contract、runtime_manifest、metrics.jsonl、
  TensorBoard、checkpoints/final.pt、latest_checkpoint、evaluation/final.json、training_result.json。
- `policy_export/` 为 history + goal 两输入的 TorchScript、冻结归一化、接口和 parity 样本。
  验证基准为重建的 FP32 Actor；不宣称与 BF16 训练算术逐位相等。
- `validation_summary.json` 汇总每组计数、恢复增量、物理状态、评测失败及 checkpoint 哈希。

未生成兼容原 Go2 64D lowlevel-runtime 的部署包。旧 exporter 对新 runtime 明确拒绝。
没有实机指令、服务器同步、提交或推送。

## 来源、环境与差异

来源 HEAD：`f52dd81ae935a828b0296f5ee0f833beb7378bf0`，执行前后 Git 工作区均干净。
源 G1 资产软链接缺失，因此测试明确使用源仓库 holoretarget 网格并仅重写临时 URDF mesh 路径。
该差异记录在迁移清单中；生产路径仍严格检查缺失资产。
没有找到真实 G1 HDF5 数据，两个 64 帧输入都是合成测试数据。

GPU：本机 RTX 4060 Laptop / 8 GiB；驱动 580.178.04。
Torch 2.7.0+cu128、MuJoCo 3.16.0、MuJoCo Warp 3.16.0、Warp 1.18.0。
首次 uncached Warp 准备约 75 s；最终测试复用了编译缓存，不据此报告算法吞吐优势。
测试网络宽度为 16、num_envs=2；不宣称默认大规模 recipe 在本机 8 GiB 上已验收。

`.venv-tracking` 复用现有 Torch 的只读安装，在项目环境安装依赖；未覆盖原 env_isaaclab。
继承包的 pip check 存在 Isaac click/websockets 与 transformers 冲突，不宣称全环境依赖检查通过。
Isaac Sim 5.1.0.0 与来源 5.0 / Lab 2.2 组合不同；PhysX 路径明确拒绝，不做静默替代。

## 尚需完成

1. 用户提供或选择真实 G1 HDF5 与完整资产 bundle，进行真实数据验收。
2. PhysX 后端/lifecycle/evaluator 实现与来源兼容独立环境验收。
3. Go2 名称/维度/FK 与共享奖励接入；接触力、applied torque 等输入须有真实及想象来源。
4. 任务服务/结果页面 adapter；当前仅完成文件和 TensorBoard 产物。
5. ONNX、Go2 部署接口、默认大规模配置资源估算与验收未完成。
6. 当前预算在完整逻辑更新组边界检查；不是任意时刻硬中断优化器的墙钟上限。

不以本报告宣称整个用户目标完成。
