# 机器人、轨迹与任务

## 资产与坐标

机器人文件在 `assets/robots/`；训练模型由 `sim.robot.models.isaaclab.asset_manifest` 和 `sim.robot.models.isaaclab`
指定，MuJoCo 模型由 `sim.robot.models.mujoco` 指定。不要仅凭模型名认定两端动力学相同。
具体资产、PD、力矩包络和软关节限位见 [机器人配置](../../configs/robot/go2_default.yaml)。

参考统一使用 SI 单位、右手系、Z 向上；机身 x 向前、y 向左、z 向上。
四元数按 wxyz，表示局部到世界旋转。关节数据必须按 `joint_names` 映射，
body 数组按 `body_names` 定位，不能假设 base 一定是第 0 列。

## 轨迹包

```text
assets/motions/<名称>/
├── motion.npz
├── motion_manifest.json
└── validation.json         # 准备工具生成的报告，不代替训练预检
```

manifest 当前为 schema 1.0，记录 source / training 档位、机器人身份、资产摘要、坐标、时间、
循环、数组定义和处理来源。source 包可用于预览，不一定具备训练所需的速度、接触和运动学信息。
training 数据包含具名关节、body 位置/姿态及速度、时间和接触信息，具体要求以
[结构校验器](../../rl_infra/environment/motion/validation.py) 和训练预检为准。

训练参考要求固定 50 Hz。上游文件需要重采样或格式转换时在准备阶段完成，训练入口不静默修改。
当前轨迹包含 `dance/` 下的舞蹈动作、`step/` 下的转向轨迹、熊猫步和 `go2_stand_10s`。
轨迹注册是生成资产目录，不是给已迁出的运动服务添加 registry。

## 导入与检查

```bash
# 结构与机器人资产检查，不启动物理引擎
python -m rl_infra.cli.motion assets/motions/go2_stand_10s \
  --asset assets/robots/go2/isaaclab/asset_manifest.json

# 示例：上游 NPZ 必须确实符合所选 adapter；路径和标识由操作者替换
python -m rl_infra.cli.prepare_motion /path/source.npz \
  --output assets/motions/new_motion \
  --asset assets/robots/go2/isaaclab/asset_manifest.json \
  --adapter canonical --fps 50 --motion-id new_motion --loop none
```

支持的 adapter、时间网格、四元数顺序和接触处理参数见 `prepare_motion --help`。
准备工具拒绝覆盖已有输出，不要通过改 manifest 名称或哈希掩盖数组语义不匹配。
完整训练准入再运行 `train --preflight`；仅能读取 NPZ 不代表可以训练。

## 预览

在带 MuJoCo 的 Python 环境中：

```bash
SIM2REAL_PYTHON=/home/donquiheto/miniconda3/envs/m2kdr/bin/python \
bash scripts/play_motion.sh go2_stand_10s --headless-check

# GUI 播放时去掉 --headless-check；子目录使用 dance/<名称> 或 step/<名称>
```

这是参考姿态的运动学播放，不是策略推理或动力学闭环。
`tools/generate_stand_motion.py` 可生成 10 秒标准站立，但已有同名输出时会拒绝覆盖。

## 循环与任务

`motion.loop_mode=manifest` 使用轨迹清单的循环定义；`repeat` 要求满足相应闭合条件。
`loop_stationary_s`、轨迹延长/生成等设置会影响训练实际参考，导出与验证不能忽略它们。
显示时的循环覆盖只影响本次播放，不改变模型训练时的参考契约。

| 配置任务 | 含义 |
| --- | --- |
| `environment/task/motion_tracking` | 参考轨迹跟踪，provider 为 `reference_tracking` |
| `environment/task/yaw_turn` | 相对 yaw 指令、位置锚点和成功条件，provider 为 `commanded_yaw_turn` |

奖励放在 `learning/reward/`，任务状态与终止在 `environment/task/`；不能把 AMP 判别器当成任务指令。
任务初始化、RSI 和终止标记的关系见 [学习指南](../learning/README.md)。
