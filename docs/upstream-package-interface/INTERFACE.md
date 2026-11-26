> 已废弃：不作为当前导出依据。唯一权威是目标 runtime 的 contracts/action-package/v1；使用说明见 deployment_export/README.md。

# Go2 动作包接口文档（runtime.v3 / package.v4）

面向动作控制台、低层 runtime 与部署工具，描述 `go2.policy.package.v4` 的目录结构、
`runtime.json` 字段语义、观测与动作的数值约定，以及和旧版（runtime.v2）的差异。

示例：

- `examples/runtime-mimic.json`：单输入 64 维（Mimic）
- `examples/runtime-supermimic.json`：双输入（SuperMimic）
- `examples/motion.json`：动作元数据与完整性清单

---

## 1. 包结构

ZIP 内部前缀固定为 `<action_id>/<action_version>/`：

```
<action_id>/<action_version>/
├── motion.json
├── runtime.json
├── policy.onnx
└── assets/
    ├── base_pos_w.npy
    ├── base_quat_w.npy
    ├── base_lin_vel_w.npy
    ├── base_ang_vel_w.npy
    ├── joint_pos.npy
    └── joint_vel.npy
```

归档旁应有 `<action_id>-<action_version>.go2pkg.zip.sha256`。

参考数组：

| 数组 | 形状 | 说明 |
| --- | --- | --- |
| `base_pos_w.npy` | `[T,3]` | 世界系基座位置，m |
| `base_quat_w.npy` | `[T,4]` | `wxyz`，局部→世界 |
| `base_lin_vel_w.npy` | `[T,3]` | 世界系线速度，m/s |
| `base_ang_vel_w.npy` | `[T,3]` | 世界系角速度，rad/s |
| `joint_pos.npy` | `[T,12]` | **SDK 关节顺序**，rad |
| `joint_vel.npy` | `[T,12]` | **SDK 关节顺序**，rad/s |

- dtype 为 little-endian `float32`（`<f4`）
- 必须是 **C 顺序**；runtime 不接受 `fortran_order: True`
- 值为有限数
- `T` 与 `reference.playback.end_frame`、`reference.time.duration_s` 一致

SDK 顺序：

```
FR_hip_joint, FR_thigh_joint, FR_calf_joint,
FL_hip_joint, FL_thigh_joint, FL_calf_joint,
RR_hip_joint, RR_thigh_joint, RR_calf_joint,
RL_hip_joint, RL_thigh_joint, RL_calf_joint
```

---

## 2. motion.json

```json
{
  "schema_version": "go2.policy.motion.v3",
  "package_format": "go2.policy.package.v4",
  "identity": {"action_id": "go2_walk_mimic", "action_version": "v1",
               "display_name": "对脚向前走路·Mimic", "description": "rl-infra 导出", "role": "motion"},
  "parameters": [],
  "reference": {"fps": 50.0, "frame_count": 106},
  "files": [
    {"path": "policy.onnx", "size_bytes": 798144, "sha256": "..."},
    {"path": "runtime.json", "size_bytes": 12781, "sha256": "..."}
  ]
}
```

| 字段 | 必填 | 说明 |
| --- | --- | --- |
| `schema_version` | 是 | 固定 `go2.policy.motion.v3` |
| `package_format` | 是 | 固定 `go2.policy.package.v4` |
| `identity` | 是 | `action_id`、`action_version`、`role` 与 `runtime.json.identity` 一致 |
| `parameters` | 是 | 供上层动态填参；无绑定写 `[]` |
| `reference` | 是 | `fps`、`frame_count` |
| `files` | 是 | 完整性清单，登记除 `motion.json` 外的所有文件 |

完整性规则：

- 清单覆盖所有实际文件，逐项比对路径、大小、SHA256
- `motion.json` 不登记自身（无法在文件内写入自身哈希），由归档 `.sha256` 覆盖
- 清单不一致时报 `inventory or digest`

---

## 3. runtime.json

### 3.1 顶层白名单

```
schema_version, identity, policy_type, robot, model, observation, action,
reference, parameter_bindings, execution, startup_pose, commands, safety,
annotations, validation
```

| 字段 | 说明 |
| --- | --- |
| `schema_version` | `go2.policy.runtime.v3` |
| `policy_type` | `mimic` |
| `robot` | `unitree_go2` |
| `identity` | 与 `motion.json` 一致 |
| `parameter_bindings` | 与 `motion.json.parameters` 对应；字面量播放区间写 `[]` |
| `annotations` | 导出侧注释，运行时不消费 |

### 3.2 model

```json
"model": {
  "path": "policy.onnx",
  "inputs": [
    {"name": "obs_hist", "shape": [1, 10, 42], "dtype": "float32", "observation": "proprio_history"},
    {"name": "goal",     "shape": [1, 390],    "dtype": "float32", "observation": "future_goal"}
  ],
  "output": {"name": "raw_action_mean", "shape": [1, 12], "dtype": "float32"},
  "recurrent": false
}
```

- 每个输入通过 `observation` 绑定 `observation.inputs[].id`
- dtype 必须 `float32`，批维为 1
- 元素数 = 对应观测组 `帧数 × 每帧宽度`
- `output.name` 与 ONNX 实际输出名一致
- `recurrent` 目前只支持 `false`

### 3.3 observation

```json
"observation": {
  "source_conventions": {
    "robot_joint_order": ["FR_hip_joint", "..."],
    "robot_quaternion": {"component_order": "wxyz", "from_frame": "base", "to_frame": "world"},
    "world_unit_gravity": [0, 0, -1]
  },
  "normalization": "in_model",
  "inputs": [
    {"id": "proprio_history",
     "sampling": {"kind": "history", "offsets": [-9, "..."], "reset_fill": "repeat_first"},
     "layout": "frame_major",
     "terms": [{"id": "joint_vel", "source": "robot.joint_vel", "output_width": 12, "operations": []}]}
  ]
}
```

`source_conventions`：

- `robot_joint_order` 必须是 SDK 顺序，描述 LowState 实际到达的约定，runtime 会校验
- `robot_quaternion` 必须是 `wxyz`、`base → world`
- 不再声明 `model_input_joint_order`：runtime 不读取它，保留只会造成静默错位

`inputs[]`：

| 字段 | 说明 |
| --- | --- |
| `id` | 观测组标识，供模型输入引用 |
| `sampling.kind` | `history` 过去 N 帧；`reference_window` 未来 K 帧 |
| `sampling.offsets` | 相对当前控制步的帧偏移 |
| `sampling.reset_fill` | 仅 history，通常 `repeat_first` |
| `sampling.boundary` | 仅 window，必须 `clamp_segment_end` |
| `layout` | `frame_major`；单帧 history 可用 `term_major` |
| `terms[]` | 每帧的项 |

term：`id`、`source`、`output_width`、`operations[]`。

source：

- 机器人：`robot.joint_pos`、`robot.joint_vel`、`robot.base_ang_vel_b`、`robot.base_quat_w`
- 实例：`instance.last_raw_action`
- 参考：`reference.joint_pos`、`reference.joint_vel`、`reference.body_pos_w`、`reference.body_quat_w`、`reference.body_lin_vel_w`、`reference.body_ang_vel_w`
- 锚点：`anchor_reference.body_pos_w`、`anchor_reference.body_quat_w`

支持的 op：

| op | 参数 | 语义 |
| --- | --- | --- |
| `joint_reorder` | `source_order`、`target_order` | 双向唯一映射，输出按目标顺序 |
| `affine` | `offset`、`scale` | `y = (x - offset) * scale` |
| `clip` | `lower`、`upper` | 分量限幅 |
| `select` | `indices` | 取分量 |
| `quaternion_decode` | `component_order`、`normalization` | 四元数解码 |
| `rotate_vector` | `from_frame`、`to_frame`、`direction`，`quaternion_source` 或 `vector` | 坐标旋转 |
| `reference_heading_position_delta` | `anchor_position_source`、`anchor_quaternion_source`、`heading_method`、`epsilon` | 相对锚点朝向的平面位置差 |
| `reference_heading_rotation_6d` | `anchor_quaternion_source`、`component_order`、`normalization`、`heading_method`、`epsilon`、`flatten_order` | 相对朝向的 6D |

### 3.4 action

```json
"action": {
  "template": "reference_pose_residual",
  "joint_names": ["FR_hip_joint", "..."],
  "base": "same_tick_reference.joint_pos",
  "squash": "none",
  "scale": [0.25, "..."],
  "output_unit": "rad",
  "direction_sign": [1, "..."],
  "zero_offset": [0, "..."],
  "kp": [20, "..."],
  "kd": [1, "..."],
  "lower": [-0.94, "..."],
  "upper": [0.94, "..."],
  "target_limit_behavior": "none",
  "dq": {"constant": [0, "..."], "unit": "rad/s"},
  "tau": {"constant": [0, "..."], "unit": "N*m"}
}
```

- `joint_names` 必须是 SDK 顺序；runtime 按名字下发
- 目标 = `reference.joint_pos`（当前 tick）+ `scale × raw_action`，再经 `zero_offset`、`direction_sign`、`dq`、`tau`
- `target_limit_behavior`：`none` / `clip` / `reject`
- 执行侧不做饱和或压缩；训练时 raw action clip 不写进包
- `squash` 仅兼容旧包，必须 `none`

### 3.5 reference

```json
"reference": {
  "kind": "fixed_asset",
  "fields": [
    {"name": "body_pos_w", "path": "assets/base_pos_w.npy", "dtype": "<f4", "shape": [106, 3],
     "unit": "m", "frame": "world"},
    {"name": "joint_pos", "path": "assets/joint_pos.npy", "dtype": "<f4", "shape": [106, 12],
     "unit": "rad", "frame": "joint", "joint_names": ["FR_hip_joint", "..."]}
  ],
  "time": {"kind": "uniform", "fps": 50.0, "duration_s": 2.12},
  "sampling": {"vector": "linear", "rotation": "shortest_arc_slerp", "near_parallel_dot_threshold": 0.9995},
  "end_sampling": "clamp_last",
  "loop": "none",
  "playback": {"start_frame": 0, "end_frame": 106, "repeat_count": 1}
}
```

- `fields[].joint_names` 必须是 SDK 顺序；四元数标 `wxyz`、`ref_base → world`
- `playback` 对 `policy_type=mimic` 必填：字面量或 `parameter_bindings`
- `0 ≤ start < end ≤ frame_count`，`repeat_count ≥ 1`
- `loop` 必须 `none`
- `alignment` 可选，取 `none`（缺省）或 `start_pose`：`start_pose` 表示每次执行首步把整条参考轨迹绕世界 z 轴旋到实机当前朝向（绕参考首帧位置旋转，首帧位置不动，关节量与片段选择不变），使 `yaw_error` 在动作开始时恒为 0

### 3.6 execution

```json
"execution": {
  "policy_dt_s": 0.02,
  "last_action_init": [0, "...12 个..."],
  "kind": "finite",
  "end_condition": "reference_or_duration",
  "duration_s": 2.12
}
```

- `finite` + `reference_or_duration`：参考播完或到达 `duration_s` 结束
- 不再依赖训练侧 `terminate_at_motion_end`

### 3.7 safety

```json
"safety": {"profile": "standard"}
```

- `standard`：正常倾角判倒保护（缺省）
- `acrobatic`：仅在有效播放期间豁免倾角判倒

---

## 4. 关节顺序

> 包边界一律 SDK 顺序；模型内部顺序由显式转换完成。

| 位置 | 顺序 | 处理 |
| --- | --- | --- |
| `robot_joint_order` | SDK | 物理真值，runtime 校验 |
| 参考数组 `joint_pos/joint_vel` | SDK | 导出时重排 |
| `action.joint_names` | SDK | runtime 按名字下发 |
| 模型输入 | 任意 | term 里 `joint_reorder(SDK → 模型)` |
| 模型输出 | 任意 | 导出时 ONNX 末尾 `Gather` 置换到 SDK |

`model_input_joint_order` 已删除。它不被 runtime 读取；声明成不同值不会触发重排，反而可能静默打错关节。

---

## 5. 两种输入布局

### 单输入（Mimic）

- `model.inputs`：`observation_history [1,64]`
- `observation.inputs`：一组 `proprio`，`history`，`offsets=[0]`
- 可用 `term_major`
- 保留 `reference.reference_time_offset_steps` 的训练值（通常 1）

### 双输入（SuperMimic）

- `model.inputs`：
  - `obs_hist [1,10,42]` → `proprio_history`
  - `goal [1,390]` → `future_goal`
- `observation.inputs`：
  - `proprio_history`：`history`，`offsets=[-9..0]`，`frame_major`
  - `future_goal`：`reference_window`，`offsets=[1..10]`，`boundary=clamp_segment_end`，`frame_major`
- 存在 `reference_window` 时 runtime 强制 `reference_time_offset_steps=0`

---

## 6. 与 runtime.v2 的差异

| 项 | v2 | v3 |
| --- | --- | --- |
| 模型输入 | 单个 `model.input` | `model.inputs[]` |
| 观测 | 单组 `terms` + `term_major` | `observation.inputs[]`，独立采样 |
| 未来参考 | `future_reference_offsets` | `reference_window` |
| 结束条件 | `terminate_at_motion_end` + `loop` | `execution` + `playback` |
| 完整性 | 仅 `runtime.json` | 全量 `files` 清单 |
| 参考数组 | 未强制布局 | 必须 C 顺序 `<f4` |

---

## 7. 导出工具

```bash
python -m deployment_export.export_runtime_v3 <source> \
  --project-root . \
  --output outputs/exports/packages/<action_id>/<version> \
  --action-id <action_id> --action-version <version> --display-name "显示名"
```

`<source>` 可以是 ONNX 导出目录，也可以是训练 run 的 `policy_export/`（自动转 ONNX）。

脚本负责：输出置换、参考数组 C 顺序、`motion.files` 清单、`id/version` 前缀归档、`.sha256` sidecar。

---

## 8. 常见拒绝原因

| 报错 | 原因 |
| --- | --- |
| `Physical state convention` | `robot_joint_order` 不是 SDK |
| `Motor joint convention` | `action.joint_names` 不是 SDK |
| `Observation layout` | 混用 legacy `terms` 与 `inputs` |
| `model.input.shape` | 张量元素数与观测宽度/帧数不符 |
| `reference window action base requires SDK joint order` | 参考资产关节顺序不是 SDK |
| `inventory or digest` | `motion.files` 与实际文件不一致 |
| `playback` / `parameter_bindings` | 缺播放区间且没有绑定 |
| `Invalid observation clip bounds` | `clip` 参数非法 |
