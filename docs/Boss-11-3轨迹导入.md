# Boss-11-3 统一轨迹资产

资产目录：`assets/motions/boss_11_3/`，直接包含 `motion.npz`、`motion_manifest.json`、`validation.json`，没有版本中间目录。
来源是旧 `Unitree-Go2-Mimic-JumpingJack-Boss-11-3` 的 `jumping_jack_11_3_50hz_mimic.npz`，不是原Boss的75帧轨迹。

91帧、50Hz，时间戳0～1.8秒；沿用旧逐帧循环语义，完整周期1.82秒，末帧不是重复首帧。
保留初始朝向（约-90度）、关节角、相对位姿、速度及接触标签。
经用户批准，基座与所有刚体世界系z统一上移5mm以消除足底穿地；不重采样、不平滑、不删除帧。
旧NPZ原文件不修改；修正前统一资产备份在本机 `imports/legacy/boss_11_3_original/`。

训练profile提供：时间戳/fps、12关节名称与q/dq、base和四足的世界系位姿/线速度/角速度、接触名称与int8标签。
足端姿态由当前训练URDF计算，位置先核对旧FK点顺序（FL/FR/RL/RR各腿第4个点）再原值保留。
q/dq及线速度采用旧加载器的时间戳差分约定；原文件没有速度字段。角速度采用统一工具的世界系SO(3)中心差分，不保证与旧加载器区间角速度平均逐位相同。
使用的模型只作为FK核验和来源记录，不在每个motion目录复制模型。

## 检查结果与限制

- 统一格式、时间戳、四元数、关节位置/速度范围及FK核验通过；足端位置FK最大差约4.4e-8m。
- MuJoCo播放器无窗口检查通过。显示模型的足端坐标与训练URDF有约2mm差异，未因此改动轨迹。
- 修正前前脚最大穿地约4.21mm；上移5mm后足底最低净空约0.786mm，地面检查通过。修正幅度与原始文件哈希写入manifest及validation.json。
- 循环接缝关节最大变化约0.08234rad，基座位置变化约6.57mm。保留原采样，不把它宣称为姿态/速度完全连续的接缝。
- 这是格式转换与运动学校验，不是动力学可行性或训练质量认证；`training_ready=false`。独立训练实验为 `experiment=jumping_jack_boss`，不修改侧步实验。

播放（在refactor目录）：

```bash
./scripts/play_motion.sh boss_11_3
```

可复现转换（目标目录必须不存在）：

```bash
PYTHONPATH=src python -m sim2real.motions.import_legacy_training \
  --source ../source/unitree_rl_lab/unitree_rl_lab/tasks/mimic/robots/go2/jumping_jack/jumping_jack_11_3_50hz_mimic.npz \
  --asset assets/robots/go2/isaaclab/asset_manifest.json \
  --config backups/deprecated/configs/imports/boss_11_3.json \
  --output assets/motions/boss_11_3
```
