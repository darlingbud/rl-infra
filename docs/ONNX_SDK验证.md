# 新框架 ONNX + SDK 验证

入口：`bash scripts/onnxplay.sh EXPORT_DIRECTORY --duration 60`。
`--dry-run` 仅检查模型、资产哈希、ONNX/TorchScript 一致性与观测构建，不启动仿真或 DDS。

脚本自动将 TorchScript 导出为旁边的 `export_onnx`（不改写原导出），由 m2kdr
读取 Hydra 配置准备 runtime.json，再由 deploy 环境用 ONNX Runtime + unitree_sdk2py
接入原有编译版 Unitree MuJoCo。不是 Isaac Lab play，也不用于真机。
无需安装新依赖；仿真使用已有 Unitree MuJoCo 二进制及其原生 Go2 模型。

固定本机 lo、DDS domain 77，自动启动并在结束时关闭本次启动的仿真进程。
一次只运行一个验证实例。启动前关闭使用同一 domain 的其他控制器。
不因摔倒、姿态误差或跟随失败自动重置/终止；通信过期、无效数值、窗口关闭仍停止。
默认 3 秒平滑插值到首帧，再运行策略 30 秒。Ctrl+C 可以停止。

读取导出配置中的观测历史、未来参考、关节偏置、PD、残差幅度、软限位。
normalizer 已在 ONNX 内，外部不再归一化。
原始动作经 tanh 后叠加参考角，按关节名称转换为 SDK FR/FL/RR/RL 顺序。
启动时对齐参考朝向的 yaw，不移除参考倾斜。策略按训练控制 dt 运行，SDK 发布目标间隔 4ms。
只支持闭合 repeat 轨迹及不需要基座位置/线速度的 actor；不支持的配置会明确报错。
不能将未知基座位置/线速度假装成测量值供策略使用。

记录存放 `outputs/sdk/onnxplay_XXXXXXXX/`：runtime.json 保存模型与轨迹来源、哈希、PD；
sdk_metrics.csv 逐帧记录观测、原始动作、参考角、目标角、实际角/速度、关节 RMS、状态年龄和超时量。
CSV 是 SDK 闭环诊断，不等于训练奖励或世界坐标足端误差。

## 参考影子（`--show-reference`）

```bash
bash scripts/onnxplay.sh EXPORT_DIRECTORY --show-reference --duration 30
```

额外开一个**只读**窗口，把 DDS 收到的策略机器人和参考幽灵画在同一个 MuJoCo 场景、同一个控制步上，
直接看出策略"慢了、偏了、落地姿势不对"。该窗口不发布 LowCmd、不参与 unitree_mujoco 的物理，
关掉它不影响正在运行的策略；unitree_mujoco 自己那个窗口照旧。

- 运行端在此模式下增加 `--shadow-state`：每个控制步原子写出 `<run 目录>/shadow_state.json`，含策略
  关节角（策略顺序）、四元数、陀螺、基座位置与运行端实际使用的参考航向对齐角。基座位置来自
  `rt/sportmodestate`——本地仿真器发布该话题，实机退出运动服务后没有，缺失时策略机器人按参考位置
  摆放（窗口会打印提示），此时只能看姿态与关节差异。
- 查看端 `sim2real.cli.shadow_view` 复用 prepare 写出的 `runtime_reference.npz`，并用**同一个**对齐角
  旋转参考，因此幽灵与策略机器人在同一世界坐标系、同一时刻上对齐；参考相位直接取记录里的 `frame`。
- 参考自带的世界原点与仿真不同（观测只用体坐标速度与相对高度，绝对 XY 不在策略契约内），所以镜像会按
  首帧做一次**常值 XY 平移**（输出里的 `xy_anchor_m`），保留参考自己的 XY 运动；Z 不平移，高度差照旧可见。
  `--no-anchor-xy` 可关闭，关闭后足端指标会含这份常值基差（实测该例为 0.185 m）。
- 只读状态流停止（RL 结束）后窗口会自行退出，也可直接关窗。
- 无窗口量化：

```bash
python -m sim2real.cli.shadow_view outputs/sdk/onnxplay_XXXXXXXX --headless-check 10
```

  输出 `joint_rms_rad`（与 `sdk_metrics.csv` 同名同口径）、`foot_proxy_rms_m`、`worst_foot_m`、
  `all_feet_within_2cm_fraction` 与 `position_source`。足端指标是显示模型接触点与参考足端 body 原点的
  偏差，与已归档的 MuJoCo 直连入口同口径，只用于看趋势，不作为验收阈值。
- `--dry-run` 不驱动仿真，会跳过影子窗口。

## 查看用循环 override（不改训练契约）

闭环录制即使按一次性片段训练，也可以在查看时连续重放：

```bash
bash scripts/onnxplay.sh EXPORT_DIRECTORY --loop-mode repeat --duration 60
```

`--loop-mode`（manifest/none/repeat）与 `--loop-stationary-s` 只改变被重放的参考与运行时钟：
导出包、保存的 `resolved_config.yaml` 和策略训练契约都不改动，偏离会写进 runtime.json 的
`viewing_override` 并在控制台回显。不合法或被拒绝的循环（例如要求 repeat 但录制不闭合）仍然报错。
实机入口 `scripts/onnxreal.sh` 不提供该 override。

可通过环境变量指定现有程序：SIM2REAL_EXPORT_PYTHON、SIM2REAL_MUJOCO_PYTHON、
SIM2REAL_SDK_PYTHON、SIM2REAL_UNITREE_MUJOCO；默认环境分别为 env_isaaclab、m2kdr、deploy。

已用新开合跳 WBTO DR model_1200 完成 5 秒本机闭环冒烟测试；690 维输入、12 维输出，
Kp=40、Kd=0.5、scale=0.5。此测试证明通信和推理链路运行，不代表跟随效果达标或实机可部署。

## 多段串播（`--sequence`）与相位对齐（`--segment-beat`）

位置参数是**第一段**，`--sequence` 里逗号分隔的条目依次接在后面；条目可以是 `runtime.json`
（其目录须已有 `runtime_reference.npz`），也可以是**普通 ONNX 导出目录**（会在子进程里用
MuJoCo 环境先 prepare 一次）。

```bash
# SDK 仿真；实机把入口换成 scripts/onnxreal.sh <seg1> enp12s0 --execute（仍需终端输入 MOVE）
bash scripts/onnxplay.sh <seg1 的 ONNX 导出目录> --segment-cycles 1 \
  --sequence <seg2>,<seg3>,<seg4>
```

- 开跑前**预加载并预热**全部模型（实测首段约 30 ms、其余每段约 3~4 ms），运行中切换退化为变量替换。
- 段间契约（`names/base/dt/horizon_s/scale/lower/upper/kp/kd/observation`）不一致会**直接报错**。
- 各段首末帧都精确等于标准站立，所以默认 `--segment-hold 0` 即位姿连续；实测偏离超过
  `--segment-tolerance`（默认 0.35 rad）才插入 `--segment-ramp` 秒的回站姿过渡。
- 记录写在 `<run dir>/switch_latency.csv`（`stance_deviation_rad`、`ramp_used_s`、`beat_wait_s`）。

**相位对齐**（`--segment-beat > 0`，默认 0 = 关闭）：各动作的"拍点"在片段内的位置不同
（实测 2 拍族首个动作峰在 0.12~1.00 s 不等），直接串播会抢拍/拖拍。给出节拍网格后，每段切换
时只多保持一小段站姿（≤1 拍），把该段首拍推到 `anchor + k×网格` 上：

```bash
--segment-cycles 1 --segment-beat 0.495      # 4 拍族拍长；2 拍族 = 2×0.495
```

- `--segment-beat-phase` 可逐段覆盖首拍相位（秒，逗号分隔，可少于段数）；留空或 `auto`
  表示从参考轨迹自动检测（12 关节活动强度峰；静止/连续动作判定为 0，该段不作等待）。
- 实测 14 段（2 拍族 10 + 4 拍族 4，网格 0.495 s）：13 个接缝的首拍间隔全部落在网格上
  （`interval/grid = 5.000 ± 0.028`），站姿偏差 0.009~0.045 rad（0 次触发过渡），逐段
  `joint_rms` 均值 0.0288（与不对齐的 0.0284 相当）；代价是每段多站 0.04~0.28 s。
- 对齐只增加"站姿保持"：不改段长、不改参考、不碰导出包与训练契约；`--segment-beat 0`
  时行为与改动前逐位一致。
