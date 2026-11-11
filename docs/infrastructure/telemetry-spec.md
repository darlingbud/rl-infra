# 统一遥测日志规范（go2.telemetry.v1）

> 状态：定稿。适用于 `lowlevel-runtime` 的采集实现，以及 `rl-infra` 的采集脚本与查看工具。
> 不兼容旧格式，旧目录不读、不迁移。

## 1. 三种产物

| 产物 | 文件 | 开关 | 职责 |
|---|---|---|---|
| 动作台账 | `executions.jsonl` | 常开 | 首行会话元数据；每个 goal 记录 ROS 指令、受理/结束时间、结果、日志路径 |
| 执行日志 | `executions/<goal_id>.csv` | 随每次执行 | 单次动作的 tick 与 policy 数据 |
| 连续日志 | `records.csv` / `records-<ns>.csv.zst` | 可开关 | 第一次使能到结束，只记与动作无关的 tick |

结果只在台账，数据日志里没有结果行。

## 2. 目录

```
<session_dir>/
├── executions.jsonl
├── executions/<goal_id>.csv
├── records.csv
├── records-<start_ns>.csv.zst
├── recorder.json
├── .incomplete
└── privileged/privileged.csv     # 仅仿真
```

目录识别：`executions.jsonl` 首行是 `event=session_start` 且 `schema=go2.telemetry.v1`。

## 3. 动作台账

### 3.1 session_start（首行，写一次）

```json
{"schema":"go2.telemetry.v1","event":"session_start","session_id":"20261111T104300-1a2b3c4d",
 "backend":"unitree_ros2","simulated":true,"runtime_version":"…",
 "started":{"monotonic_ns":0,"wall_unix_ns":0},"control_dt_s":0.02,
 "phase_enum":["IDLE","STAND_UP","STAND","PREPARE","ACTION","RETURN","STOPPING","FAULT"],
 "monitor":{"enabled":true,"rate_hz":50,"max_total_mib":8192},
 "slice":{"enabled":true},
 "privileged":{"enabled":true,"source":"mujoco_bridge"}}
```

| 字段 | 类型 | 含义 |
|---|---|---|
| `schema` | string | 固定 `go2.telemetry.v1` |
| `event` | string | 固定 `session_start` |
| `session_id` | string | 启动时间 + 包哈希短标识，目录内唯一 |
| `backend` | string | `unitree_ros2` |
| `simulated` | bool | 是否仿真；决定特权数据是否可用 |
| `runtime_version` | string | runtime 构建版本 |
| `started.monotonic_ns` | int | 会话启动的 steady 时钟 |
| `started.wall_unix_ns` | int | 同一时刻的 Unix 时间 |
| `control_dt_s` | float | 控制周期，秒 |
| `phase_enum` | string[] | phase 值到名称的映射，顺序即编号 |
| `monitor.enabled` | bool | 连续日志开关 |
| `monitor.rate_hz` | int | 连续日志采样率，默认 50 |
| `monitor.max_total_mib` | int | 连续日志总预算，默认 8192 |
| `slice.enabled` | bool | 执行日志开关 |
| `privileged.enabled` | bool | 是否生成特权数据 |
| `privileged.source` | string | 特权数据来源，如 `mujoco_bridge` |

### 3.2 goal（每次受理）

```json
{"event":"goal","goal_id":"ab12cd34","received_ns":123,"wall_unix_ns":456,
 "goal":{"action_id":"panda_walk_sway","action_version":"1.0","parameters":[…]},
 "package_sha256":"…","log":"executions/ab12cd34.csv"}
```

| 字段 | 含义 |
|---|---|
| `goal_id` | 8 位十六进制，进程内唯一 |
| `received_ns` | 受理时刻，steady 时钟 |
| `wall_unix_ns` | 同一时刻的 Unix 时间 |
| `goal` | 收到的 ROS 请求，原样保存 |
| `package_sha256` | 动作包目录哈希，复现依据 |
| `log` | 执行日志相对路径；`slice` 关闭时为 `null` |

### 3.3 result（每次结束）

```json
{"event":"result","goal_id":"ab12cd34","finished_ns":9000,"termination":"completed",
 "log":"executions/ab12cd34.csv"}
```

| 字段 | 含义 |
|---|---|
| `goal_id` | 与 goal 对应 |
| `finished_ns` | 结束时刻，steady 时钟；`finished_ns - received_ns` 为执行时长 |
| `termination` | 结果枚举，见 §5.3 |
| `log` | 执行日志相对路径 |

- 阶段时间不写台账：执行日志行里有 `phase` 和 `monotonic_ns`，按行重建。
- 崩溃可能缺 `result`，已写的 `goal` 和日志文件仍有效。

## 4. 数据日志

单表长格式，CSV 第一行是表头。只有两种行：

| kind | 名称 | 频率 | 内容 |
|---|---|---|---|
| 0 | `tick` | 500 Hz | 当拍实测 + 当拍下发 + 控制延迟 |
| 1 | `policy` | 50 Hz | 参考、观测、原始动作、推理延迟 |

连续日志只有 `tick`；执行日志有 `tick` 和 `policy`。

### 4.1 连续日志（127 列）

| 组 | 列 | 数量 |
|---|---|---|
| 标识 | `kind, phase, step, goal_id` | 4 |
| 序号 | `state_seq, command_seq` | 2 |
| 时间 | `monotonic_ns, elapsed_s` | 2 |
| 延迟 | 见 §4.3 | 8 |
| 状态 | `q/dq/tau_est/tau_applied` ×12、`quat` ×4、`gyro` ×3、`accel` ×3、`foot_force` ×4、`voltage`、`temperature` ×12 | 75 |
| 指令 | `target_q` ×12、`kp` ×12、`kd` ×12 | 36 |

不记参考、观测、原始动作。

### 4.2 执行日志（229 列）

连续日志的全部列，加上：

| 组 | 列 | 数量 |
|---|---|---|
| 参考 | `ref_q` ×12、`ref_dq` ×12、`ref_frame`、`loop_index` | 26 |
| 输入 | `in_<input_id>_<i>` | N |
| 输出 | `raw_0 … raw_<M-1>` | M |

Go2、64 维输入、12 维输出：127 + 26 + 64 + 12 = **229 列**。

记录窗口：进入 `PREPARE` 起，到 `RETURN` 或终止结束；不写 `IDLE/STAND_UP/STAND`。

### 4.3 列定义

**标识与时间**

| 列 | 单位 | 定义 |
|---|---|---|
| `kind` | — | 0 tick、1 policy |
| `phase` | — | 阶段编号，见 §5.2 |
| `step` | — | 本次使能后的控制迭代序号，tick 与 policy 共用 |
| `goal_id` | — | 所属执行；非执行期间为空 |
| `monotonic_ns` | ns | steady 时钟，同一进程内可相减 |
| `elapsed_s` | s | 距第一次使能的秒数 |
| `state_seq` | — | LowState 接收序号，缺口即丢状态 |
| `command_seq` | — | LowCmd 下发序号，缺口即丢指令 |

**延迟**（全部 µs，缺省 `nan`）

| 列 | 适用 kind | 测量区间 |
|---|---|---|
| `state_age_us` | tick / policy | 采样开始 − 所用 LowState 的本机接收时刻 |
| `build_obs_us` | policy | 参考采样 + 观测构造 |
| `onnx_infer_us` | policy | 输入准备 + ONNX Run 到取得输出 |
| `build_target_us` | policy | raw action 转 PD 目标 |
| `publish_call_us` | tick | ROS publish 调用本身 |
| `control_work_us` | tick | 指令迭代开始到 publish 返回 |
| `control_period_us` | tick | 相邻两次指令迭代开始时刻之差 |
| `deadline_lateness_us` | tick | 本次开始晚于计划 deadline 的时间，提前记 0 |

**实测状态**（仅 tick）

| 列 | 单位 | 来源与定义 |
|---|---|---|
| `q_<腿>_<关节>` | rad | 实测关节位置，SDK 顺序 FR→FL→RR→RL，每腿 hip→thigh→calf |
| `dq_*` | rad/s | 实测关节速度 |
| `tau_est_*` | N·m | 力矩估计：实机为 SDK 估计值，仿真为 `nan` |
| `tau_applied_*` | N·m | 物理引擎实际施加力矩：仿真有值，实机为 `nan` |
| `quat_w/x/y/z` | — | 机身姿态四元数，wxyz，base→world |
| `gyro_x/y/z` | rad/s | 机身角速度，body 系 |
| `accel_x/y/z` | m/s² | 加速度计原始读数，含重力 |
| `foot_force_<腿>` | N | 足底力原始读数，未标定 |
| `voltage` | V | 电池电压 |
| `temperature_*` | °C | 关节温度 |

**指令**（tick 为最终下发；policy 的 `target_q` 为模型目标）

| 列 | 单位 | 定义 |
|---|---|---|
| `target_q_*` | rad | tick：最终下发目标；policy：模型目标 |
| `kp_*` | N·m/rad | 当拍刚度 |
| `kd_*` | N·m·s/rad | 当拍阻尼 |

**参考**（仅 policy，`reference.kind != none` 时存在）

| 列 | 单位 | 定义 |
|---|---|---|
| `ref_q_*` | rad | 当前策略步所用参考帧的关节位置 |
| `ref_dq_*` | rad/s | 参考关节速度 |
| `ref_frame` | — | 当前整数参考帧 |
| `loop_index` | — | 第几次循环 |

**输入 / 输出**（仅 policy）

| 列 | 定义 |
|---|---|
| `in_<input_id>_<i>` | 模型输入按 `model.inputs` 顺序展平，已按模型契约归一化 |
| `raw_<i>` | 模型原始输出，未做缩放/裁剪 |

### 4.4 行序

- 写入时按入队顺序追加；不同生产者之间不保证时间戳严格递增。
- 连续日志每个滚动段在压缩前按 `(monotonic_ns, kind)` 稳定排序；当前文件在正常关闭时排序。
- 执行日志在写 `result` 之前排序。
- 崩溃或强杀时文件可能未排序；消费者必须按 `monotonic_ns` 排序后再使用。
- 排序只改变行顺序，`state_seq`/`command_seq` 的缺口检测按序号值本身计算，不受行序影响。

## 5. kind 与 phase

### 5.1 kind

| 值 | 名称 | 产生时刻 | 出现在 |
|---|---|---|---|
| 0 | `tick` | 每次控制迭代 | 连续日志、执行日志 |
| 1 | `policy` | 每个策略周期 | 仅执行日志 |

### 5.2 phase

按数据分段定义，不照搬内部状态机；顺序记录在 `session_start.phase_enum`。

| 值 | 名称 | 含义 | 产生数据 | 对应内部状态 |
|---|---|---|---|---|
| 0 | `IDLE` | 未使能或等待依赖 | 否 | DISABLED, WAIT |
| 1 | `STAND_UP` | 起身到站立 | 是 | RISING, HANDOFF |
| 2 | `STAND` | 站立保持，可接任务 | 是 | STAND |
| 3 | `PREPARE` | 加载动作包、准备首目标 | 是 | PREPARE |
| 4 | `ACTION` | 进入混合与策略执行 | 是 | ENTER, ACTION |
| 5 | `RETURN` | 返回站立 | 是 | RETURN_WAIT, RETURN |
| 6 | `STOPPING` | 正常停用的阻尼 | 是 | DISABLING, STOP |
| 7 | `FAULT` | 故障锁存后的阻尼 | 是 | FAULT |

- `SEQUENCE` 不是 phase：序列中的每个子动作各自走 `PREPARE → ACTION → RETURN`
- `IDLE` 不产生数据行

### 5.3 termination（仅台账）

| 值 | 含义 |
|---|---|
| `completed` | 正常到达执行终点 |
| `canceled` | 上层取消 |
| `fall` | 倾倒判定 |
| `timeout` | 达到执行时限 |
| `fault` | 故障（状态、通信、策略输出、恢复失败等） |
| `estop` | 急停或外部停机 |

## 6. 填充规则

| 列组 | kind=0 tick | kind=1 policy |
|---|---|---|
| 标识/序号/时间 | ✅ | ✅ |
| `state_age_us` | ✅ | ✅ |
| `build_obs_us` / `onnx_infer_us` / `build_target_us` | — | ✅ |
| `publish_call_us` / `control_work_us` / `control_period_us` / `deadline_lateness_us` | ✅ | — |
| 实测状态（q/dq/tau/IMU/足力/电压温度） | ✅ | — |
| `target_q` | 最终下发 | 模型目标 |
| `kp`, `kd` | ✅ | — |
| `ref_q`, `ref_dq`, `ref_frame`, `loop_index` | — | ✅ |
| `in_*`, `raw_*` | — | ✅ |

- 不适用的数值写 `nan`，字符串写空，不删列。
- 连续日志中只有 tick 行，`kind` 恒为 0。
- `goal_id` 在非执行期间为空。

## 7. 开关与速率

| 开关 | 关闭 | 开启 |
|---|---|---|
| `monitor.enabled` | 只有台账 | 使能全段，50 Hz tick |
| `slice.enabled` | 只写台账 | 每次执行一个文件，500 Hz tick + 50 Hz policy |

两者独立。

## 8. 存储

- 连续日志达到 64 MiB 后压缩为 `records-<start_ns>.csv.zst`，开新文件。
- 预算 8 GiB，只统计连续日志；超预算按修改时间删最旧。
- 台账、执行日志、`recorder.json` 永不自动删除。

## 9. 完整性

- 启动写 `.incomplete`，正常关闭删除。
- `recorder.json`：`enqueued / written / dropped / io_failed`。
- 任一成立即不完整：`.incomplete` 存在、`dropped > 0`、`io_failed`、台账缺 `result`。

## 10. 特权数据（仅仿真）

`privileged/privileged.csv`：

| 列 | 单位 | 定义 |
|---|---|---|
| `monotonic_ns` | ns | 关联主表 |
| `base_pos_w_x/y/z` | m | 机座世界位置 |
| `base_quat_w_w/x/y/z` | — | 机座姿态，wxyz |
| `base_lin_vel_w_*` | m/s | 世界线速度 |
| `base_ang_vel_w_*` | rad/s | 世界角速度 |
| `foot_pos_w_<腿>_*` | m | 足端世界位置 |
| `contact_<腿>` | bool | 接触状态 |
| `ground_height_m` | m | 地面高度 |

- 只有仿真且 `privileged.enabled=true` 时生成。
- 实机请求即报错，不生成零值或 NaN 冒充。

## 11. 消费与工具

1. 读 `executions.jsonl` 首行，取会话元数据。
2. 读 CSV 表头，按列名取数；数值缺失按 `nan`。
3. 无 `session_start` 的目录直接拒绝。

| 命令 | 输出 |
|---|---|
| `telemetry summary <session>` | 按 kind/phase 统计、`q - ref_q` 误差、序号缺口、丢样、SHA256 |
| `telemetry compare <a> <b> …` | 多会话按 `monotonic_ns` 对齐 |
| `telemetry plotjuggler <session>` | 直接打开数据日志，按 kind 过滤 |
| `telemetry export <session> [--goal ID]` | bundle + `SHA256SUMS` + `manifest.json` |

## 12. 验收

| 需求 | 验收 |
|---|---|
| FR-1 | 同包仿真/实机表头一致，仅取值不同 |
| FR-2 | 不同宽度模型生成并解析执行日志表头 |
| FR-3 | 实机可算 `q - ref_q` 的 RMS/max |
| FR-4 | 结果只写台账 `result`，数据日志无结果行 |
| FR-5 | 一次使能内多次动作产生多个独立执行日志，不含 IDLE/STAND_UP/STAND 行 |
| FR-6 | 关闭连续日志后无数据行 |
| FR-7 | 仅凭台账首行 + CSV 表头可确定解析方式 |
| FR-8 | 仿真输出特权数据；实机请求报错 |
| FR-10 | 四个工具可用 |
| FR-11 | 滚动、预算、执行日志免清理、异常标记 |
| FR-12 | 台账记录 `package_sha256` 与 runtime 版本 |

## 13. 非目标

- 不兼容旧 `session.csv` / 旧 `records.csv`。
- 连续日志不记录观测、原始动作、参考。
- 不记录奖励或训练相关信息。
