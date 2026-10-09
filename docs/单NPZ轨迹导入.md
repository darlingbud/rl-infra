# 单 NPZ 轨迹导入

统一入口将一个上游 NPZ 转换为正式 training bundle：

```bash
python -m rl_infra.cli.prepare_motion INPUT.npz \
  --adapter canonical \
  --asset assets/robots/go2/isaaclab/asset_manifest.json \
  --output assets/motions/MOTION_NAME \
  --motion-id MOTION_NAME \
  --revision prepared-v1 \
  --fps 50 \
  --contacts preserve
```

支持的显式 adapter：

- `canonical`：协议字段 `joint_pos`、关节名称以及 `base_*` 或 `body_*`。
- `keyframe-studio`：`time`、浮动基座 `qpos[T,19]` 和可选 `contacts`。
- `gmr`：`root_pos`、`root_rot(xyzw)`、`dof_pos`、`fps`。
- `human2go2`：传统 Human2Go2 字段；必须显式给出 `--quaternion-order`。
- `unitree-recording`：Unitree 真机录制字段 `timestamps`、`joint_names`、`joint_positions`、
  `base_positions`、`base_quaternions_xyzw`；关节名按 `_joint` 后缀映射到资产接口，
  四元数默认 `xyzw`，录制时钟偏移按首帧归零。接触标签只在源文件给出时保留：
  有 `contact_state`（配 `contact_names`）或 `foot_contacts`（配 `contact_order`，按
  `FR/FL/RR/RL` 腿代码映射到 `*_foot`）就用该字段，否则读取
  `trajectory_repair_metadata_json` 中的人工站立区间；两者都没有时必须选择
  `infer` 或 `unknown`。

源文件没有关节名称时必须提供列顺序：

```bash
--joint-names FL_hip_joint,FL_thigh_joint,...,RR_calf_joint
```

接触处理必须明确选择：

- `preserve`：保留已有标签，重采样采用零阶保持。
- `infer`：使用目标 URDF 的接触点高度和速度滞回推断。
- `unknown`：全部写为 `-1`，不冒充离地。

首尾裁剪按显式时间窗给出，不做自动静止检测；单位为 adapter 处理后的源时间轴秒数
（会归零录制时钟的 adapter 也按归零后的时间轴，例如 `unitree-recording` 的 `-5.0 s` 偏移不再计入）：

```bash
--trim-start-s 4.919 --trim-end-s 22.582
```

保留窗口内的样本按原值切片并把时间轴归零，不重采样、不平滑、不修改姿态；
丢弃的首尾帧数、源时间范围和保留时间范围写入 `processing` 的 `trim` 步骤。

转换器使用目标资产 URDF 重新计算基座及四足刚体 FK，并从最终重采样轨迹重新计算所有速度。输出目录在格式、资产、关节限位和 FK 检查通过之前不会创建。动力学仿真和策略跟踪仍标记为 `not_run`。

## 一次性录制剪辑的闭环过渡

真机录制的舞蹈、动作片段通常首尾姿态不同，`loop_mode=repeat` 会拒绝（容差见 [参考轨迹格式](参考轨迹格式.md) 第4.3节），
而当前后端无法消费 `loop.mode=none`（`runtime_reference_arrays` 需要 `end_frame_exclusive`）。
需要循环训练时，用生成过渡把首尾接上，而不是改容差或改记录帧：

```bash
python -m rl_infra.motions.append_transition \
  --source assets/motions/<一次性轨迹> \
  --stepping assets/motions/<踏步参考> \
  --asset assets/robots/go2/isaaclab/asset_manifest.json \
  --output assets/motions/<闭环轨迹> \
  --motion-id <闭环轨迹> --revision closed-loop-v1
```

- 记录帧原值复制，只追加生成帧；踏步参考提供节奏，偏移斜坡在过渡内把姿态带回首帧。
- `smootherstep` 进度保证两端斜率为零；过渡首尾帧分别是记录段末帧和首帧姿态，两帧不重复存储。
- 基座 z 做平滑抬升使足端球底不穿地，抬升在两端为 0，不破坏与记录段的衔接。
- 接触标签沿用两侧已有的标签，不做接触推断；生成段的姿态连续性、环绕步长、足端净空写入 `validation.json`。
- 生成段是运动学参考而非录制内容，报告标记 `training_ready=false`，动力学与跟踪仍需单独验证。
