# 单 NPZ 轨迹导入

统一入口将一个上游 NPZ 转换为正式 training bundle：

```bash
python -m sim2real.cli.prepare_motion INPUT.npz \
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

源文件没有关节名称时必须提供列顺序：

```bash
--joint-names FL_hip_joint,FL_thigh_joint,...,RR_calf_joint
```

接触处理必须明确选择：

- `preserve`：保留已有标签，重采样采用零阶保持。
- `infer`：使用目标 URDF 的接触点高度和速度滞回推断。
- `unknown`：全部写为 `-1`，不冒充离地。

转换器使用目标资产 URDF 重新计算基座及四足刚体 FK，并从最终重采样轨迹重新计算所有速度。输出目录在格式、资产、关节限位和 FK 检查通过之前不会创建。动力学仿真和策略跟踪仍标记为 `not_run`。
