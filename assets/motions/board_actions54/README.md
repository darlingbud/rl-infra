# Board Actions 54：Go2 专家参考轨迹集

由用户提供的 `board-actions-all54-backup-20261030.zip` 转换。
54 个完整动作，18,477 帧，50 Hz；采样跨度合计 368.46 秒，
按每帧占 0.02 秒计算的播放总时长 369.54 秒（6 分 9.54 秒）。
两种时长相差每条片段的最后一个采样间隔，索引中分别记录。

每个动作独立存放 `motion.npz`、`motion_manifest.json` 和 `validation.json`。
`dataset_manifest.json` 记录相对路径、中文名称、源版本、文件 SHA256；
`index.csv` 提供可直接查看的 54 条清单。来源压缩包及各部署包的 SHA256 保存在 provenance。

## 数据内容

- 12 个 Go2 关节的位置和速度；关节顺序取目标资产的 SDK 顺序。
- 基座与 FL/FR/RL/RR 四足的位置、wxyz 四元数、世界系线速度和角速度。
- 50 Hz 时间戳、名称/坐标约定及四足二值接触估计。
- 原始状态和速度值保留，不裁帧、不重采样、不改速度、不平移/旋转轨迹。
  全集保留 540 组来源数组的数值与 dtype；没有拼接动作之间的边界。
- 接触标签来自目标 URDF 足底碰撞球最低点的高度/速度迟滞估计，**不是实测接触力或人工真值**。
  阈值和碰撞几何写在每条轨迹的 manifest 中。

这是专家**参考状态轨迹集**，不含 ONNX 权重、策略 raw action、实测力矩、加速度或接触力。
可供 Mimic / SuperMimic / PPO 参考跟踪；世界模型所需的真实 `(状态, 动作, 下一状态)`
和传感器监督仍由 Isaac Lab rollout 收集，不把轨迹差分或接触标签冒充该监督。

## 加载

仓库已有 `MotionLibrary` 直接消费各条训练 bundle。
`configs/environment/motion/board_actions54.yaml` 显式列出全部 54 条，
采用 `loop_mode: manifest` / `chain: none`：所有片段均按一次性轨迹处理。
含平移、转向、跳跃的动作不能无条件首尾循环，结束后按原生生命周期 reset。
自适应 RSI 覆盖所有动作的帧区间；初始分桶采样并非保证每个动作等权。

预检（不启动仿真）：

```bash
python -m rl_infra.cli.train --preflight experiment=supermimic_go2_expert54
python -m rl_infra.cli.train --preflight experiment=ppo_go2_expert54
```

完整训练沿用这两个入口的 `train.*` 预算。Actor 保持单帧 64 维；
两个算法的轨迹、任务和数据加载一致。

重新生成（输出目录必须不存在）：

```bash
python -m rl_infra.environment.motion.prepare_board_experts \
  --archive /path/to/board-actions-all54-backup-20261030.zip \
  --asset assets/robots/go2/isaaclab/asset_manifest.json \
  --output assets/motions/board_actions54
```

## 检查范围

54/54 通过结构、有限性、关节角/速度限位、50 Hz 和目标 URDF FK 检查。
全库最大关节速度 11.602 rad/s；最大 FK 位置误差 1.33e-7 m、姿态误差 4.48e-4 rad。
另在本地 Isaac Lab 用四环境对完整 54 条库进行有界 SuperMimic / PPO smoke。
这些检查确认数据完整与训练路径可加载，不代表全部动作已训练收敛或通过真机验收。
