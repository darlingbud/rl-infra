# 导出与验证

## 检查点 → TorchScript → ONNX

导出读取检查点旁的训练快照，不用当前实验配置替换已训练的观测、动作或归一化。
需要 `resolved_config.yaml`、`policy_interface.json` 和有效检查点状态；已有输出拒绝覆盖。

```bash
python -m rl_infra.cli.export /path/model_6999.pt --output /path/export
python -m rl_infra.cli.export_onnx /path/export --output /path/export_onnx
```

TorchScript 导出在 CPU 执行，不启动 Isaac Lab；ONNX 转换需要安装 ONNX。
ONNX 目录含模型、解析配置、策略接口、`parity_samples.npz` 和 `export_manifest.json`。
启动验证时检查哈希并用样本核对实际 ONNX 推理，不能通过修改接口 JSON 强行加载不兼容模型。

ONNX 与源模型输出的一致性检查统一使用 `rtol=1e-4, atol=1e-4`，
即逐元素允许 `|实际值−参考值| ≤ 0.0001 + 0.0001×|参考值|`。
绝对容差由原来的 `1e-5` 调整为 `1e-4`，用于容纳 float32 推理后端的微小数值差异；
MuJoCo 验证和部署包导出共享此规则，验证报告记录实际最大绝对误差及采用的容差。
形状不匹配、空输出、NaN/Inf 仍拒绝通过。该容差只针对模型原始输出，
不是关节角度限位，也不放宽物理仿真验收标准。

## Isaac Lab 策略播放

在配置好的 Isaac Lab 环境中：

```bash
python -m rl_infra.cli.play /path/export --preflight
python -m rl_infra.cli.play /path/export --headless --duration 10
```

这里执行真实 Actor 推理，不是纯参考播放。`--motion` 只能选择训练契约中存在的参考。
若要记录单环境数据，使用 `--record-csv outputs/collection/my_play`；采集模式要求单环境、首帧开始、
使用保存的参考，不接受同时覆盖轨迹。采集运行遵循播放入口设置的名义条件，具体以输出 metadata 为准。

## MuJoCo sim2sim

```bash
SIM2REAL_MUJOCO_PYTHON=/home/donquiheto/miniconda3/envs/m2kdr/bin/python \
bash scripts/sim2sim.sh /path/export_onnx --headless --duration 10
```

去掉 `--headless` 可显示窗口，`--show-reference` 显示参考幽灵。
`--dynamics-model training` 使用训练 URDF 同源惯量模型；它仍是 MuJoCo，不能保证等价于 PhysX。
控制周期取模型训练契约，物理子步使用 MuJoCo 适配器的接触精度限制。

默认结果在 `outputs/sim2sim/<实验名>-<时间>/`，包含 `metrics.csv` 和 `result.json`。
追加 `--headless --video` 可离屏录制 `sim2sim.mp4`；无桌面环境可设置 `MUJOCO_GL=egl`。
需要 ffmpeg 和 Pillow，输出为 960×720、每个策略周期一帧、正常速度播放。
视频来自真实 ONNX 闭环物理状态，不是参考轨迹的运动学播放；视频帧数和时长记入 `result.json`。
角速度使用 `mjOBJ_XBODY` 的 link-local 轴，与机身四元数和 SDK 的 base-aligned IMU 一致。
不能换成 `mjOBJ_BODY` 的 local 速度：它采用惯性/质心主轴，Go2 的惯性姿态不等于 link 姿态，
会把错误轴向的角速度送进策略。被动动力学显式零值必须覆盖 MJCF 默认值；仅缺失/None 才保留默认。
2026-10-23 修复上述两项；当天早期 `outputs/sim2sim/dstudio12-20261023/` 的视频/诊断受影响，
修正版位于 `outputs/sim2sim/dstudio12-fixed-20261023/`，旧结果保留作 A/B 对照。
直接入口的 `execution_backend=direct_mujoco_onnx` 不经过 DDS/C++ 服务、起身或 0.5 秒服务过渡，
其 MJCF 脚底接触参数也可能与 SDK 镜像不同；不能将它标成“镜像 SDK/实机等价验收”。
超出训练阈值会记录到结果，当前默认不因此提前终止；`status=completed` 只表示跑完。
应查看失败项、足端/关节误差、力矩饱和及阈值超限比例，不能仅凭退出码判断效果。

此入口支持轨迹跟踪 Actor，不支持 AMP 指令转向。`--loop-mode` 等显示/回放覆盖不修改训练模型，
但结果不能再当成原训练契约下的严格验证。

## 本机 Unitree SDK 播放

```bash
bash scripts/onnxplay.sh /absolute/path/export_onnx --dry-run
bash scripts/onnxplay.sh /absolute/path/export_onnx
```

不指定 `--duration` 时读取训练契约的完整时长，一次性轨迹不强制循环；也可显式指定秒数。
输入是训练侧 `export_onnx`（带 export_manifest.json），不是服务部署包目录。
复用当前 `prepare_runtime` 的观测、采样和动作公式，不额外裁剪 PD 目标。
默认 6 秒固定 PD 起身、0.5 秒保持、0.5 秒到参考首帧；支持 `--stand-time` 和 `--stand-hold`。
进入策略阶段后，默认用 0.5 秒 smoothstep 将 RL 残差贡献从 0 加载到 100%；
只缩放动作残差（在 tanh 等动作处理之后的贡献），不缩放参考、不减慢轨迹时钟，
last_action 仍使用模型原始输出。可用 `--rl-ramp SECONDS` 配置，0 表示关闭。
同时默认用 0.5 秒平滑切换参考目标基线、Kp、Kd（`--handoff-time`），
首个策略指令延续最后一个起身指令，结束时达到策略增益；残差只加载一次，不叠乘两次斜坡。
起身/保持/首帧对齐之间也延续上一条目标指令，不在每个阶段把目标重置为实际角度。
这是本机播放侧的加载过渡，不修改训练契约或已导出的服务部署包。
SDK 下发为 500 Hz，策略频率取训练契约；固定 `lo/domain 77`，没有实机网卡或 domain 参数。
同时存在另一个本机 Unitree MuJoCo 时拒绝启动，避免两个状态流混入。

默认仿真路径为 `~/work/unitree_mujoco/simulate/build/unitree_mujoco`，可通过
`SIM2REAL_UNITREE_MUJOCO` 指定。默认使用 deploy 环境收发 SDK，m2kdr 准备数据。
`--headless` 需要宿主机安装 xvfb-run；当前未安装时请用桌面窗口。
仅保留 Unitree MuJoCo 主窗口；旧命令的 `--show-reference` 被兼容忽略，不再启动影子进程。
日志在 `outputs/sdk/onnxplay_*/`，含 runtime.json、sdk_metrics.csv、simulator.log 和 result.json。
`physical_trace.csv` 覆盖起身、保持、参考对齐、接管和策略阶段，记录模拟器
SportModeState 的 base 高度、竖直速度、状态年龄，以及实际关节和下发目标/增益。
当前外部仿真桥没有填充有效足端接触力；因此另存 URDF FK 足底球到 z=0 地面的间隙及
1cm 阈值几何接触估计。这不是 MuJoCo 求解器的真实接触/接触力，在楼梯或非平地上不适用；
缺失/陈旧机身位置时标记 NaN/未知，不把零值当作离地。
播放成功不等于部署服务/C++或实机验收；底层使用本机外部 Unitree MuJoCo 的场景与动力学配置。

## 单次实机入口

```bash
# 完全离线：不建立 DDS，不发送命令
bash scripts/onnxreal.sh /path/export_onnx eth0 --dry-run
```

`eth0` 是示例，实际接口须由操作者确认。脚本先准备本次 `runtime.json` 和 `runtime_reference.npz`，
再启动 Unitree 控制器；结果目录为 `outputs/real/onnxreal_<随机标识>/`。
如果输入不是 ONNX，脚本会先调用训练环境完成转换。

| 环境变量 | 用途 |
| --- | --- |
| `SIM2REAL_EXPORT_PYTHON` | 必要时转换 ONNX，默认 env_isaaclab |
| `SIM2REAL_MUJOCO_PYTHON` | 模型检查和运行参数准备，默认 m2kdr |
| `SIM2REAL_SDK_PYTHON` | 单次 Unitree 执行器，默认 deploy |

以上默认解释器位于 `~/miniconda3/envs/`，其他机器须覆盖，不能假定环境名称相同。
不带 `--execute` 的默认模式会建立通信并做只读预检，但不发布 LowCmd；它不同于完全离线的 `--dry-run`。
真实运动需要显式 `--execute` 并输入 `MOVE`。执行前核对目标机器人、有线接口、吊装/隔离测试区域和急停。
异常、Ctrl+C 和正常结束均由会话负责阻尼收尾；这不是经过完整实机验收的安全保证。

当前默认 LowCmd 目标频率为 500 Hz、RL 残差渐入 0.5 秒。
状态超时、方向偏差和重复 deadline miss 等安全处理以 `onnx_real --help` 及控制器代码为准，
不能把历史服务中的“全部警告”设置推断为当前单次入口的默认行为。

实现位置：`validation/deployment/onnx.py` 管策略循环，`backends/unitree/session.py` 管通信和接管。
准备阶段仍复用 MuJoCo 验证模块的模型检查，观测组装复用 MuJoCo 目录内的 NumPy 实现；
实际执行阶段不运行 MuJoCo、Isaac Lab 或 PPO 训练器。

## 数据记录与离线核验

单次实机记录为运行目录中的 `real_metrics.csv`，含观测/动作、参考/目标/实测关节数据及循环时效性字段。
字段定义见 `validation/deployment/onnx.py` 的 `REAL_TIMING_FIELDS`，不要套用旧 SDK 采集列名。
长尾延迟应结合最大 LowCmd 间隔、状态年龄、GC、上下文切换和缺页记录分析，不能只看平均耗时。

Isaac Lab 采集使用 `validation/collection/` 的预分配内存记录器，结束时保存 raw 数组并转 CSV。
SIGKILL、崩溃或断电会丢失尚未落盘的 RAM 数据。校验入口：

```bash
python -m rl_infra.validation.collection.check outputs/collection/my_play
python -m rl_infra.validation.collection.verify outputs/collection/my_play \
  --model /path/export --project-root .
```

离线重放校验只支持它已适配的记录/策略契约，不是对任意 AMP、实机 CSV 或第三方部署包的通用验收。

## 从 Mimic 策略录制专家轨迹

在 Isaac Lab 环境中录制确定性策略的实际关节和连杆状态，而不是直接复制参考轨迹：

```bash
python -m rl_infra.cli.record_expert /path/export \
  --reference-rate 0.8 --output outputs/expert/my_motion/rate_0p8
```

分别用 `0.8`、`1.0`、`1.2` 和不同的新输出目录执行即可比较多个参考节奏。
当前支持单条、非循环、没有未来参考观测的 Mimic TorchScript 导出。
速度指参考动作节奏倍率，不是机身平移速度，也不是 GUI 播放速度。
参考在原采样率上显式重采样并缩放速度字段，时长取采样网格上的最近值，报告实际倍率。
保存的 PD、物理步长、控制周期、网络和归一化不变；慢速参考会明确延长评估 horizon。
关闭随机扰动与观测噪声，从第一帧执行；不保证旧策略能泛化到其他节奏。

每次输出包括新 `reference/`、`rollout_raw.npz`、`report.json`；只有完整无失败的 rollout
才尝试生成 `expert/` 下的 `motion.npz`、`motion_manifest.json` 和 `validation.json`。
必须以 `report.json` 的 `status=accepted` 为交付依据，错误时残留文件不能当作通过。
终止帧在自动 reset 前记录，不跨 episode 拼接，不将参考/FK 位姿冒充实测轨迹。
首帧接触标签标为未知，后续使用 PhysX 足端接触力模长大于 5 N 的标签。
专家包通过结构、资产限位及 FK 一致性检查后，可用其目录作为 `motion.bundle` 或 `motion.bundles` 输入。
这不代表真实机器人或其他速度的安全、风格和抗扰验收通过。

## 服务部署交付

[deployment_export/](../../deployment_export/README.md) 生成服务接受的 `go2.policy.package.v2`，
只覆盖已适配的 64 维无记忆 Mimic 子集。它不包含常驻服务，也不上传安装或执行真实动作。
Python `onnxreal` 的 runtime 文件与该协议不是同一种格式。
文件完整性、源模型数值、native runtime 数值、动力学效果和实机验收必须分别记录。
