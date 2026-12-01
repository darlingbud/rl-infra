# 参考轨迹

```text
motions/go2/
├── dstudio_squat_depths/   # 原地深蹲：浅、中、深各两次，327 帧 / 6.52 s
└── dstudio_ballet_steps/   # 芭蕾步，244 帧 / 4.86 s
```

两条均为 50 Hz，含 12 关节、5 刚体、4 接触点。NPZ 原样复制自父项目 `assets/motions/board_actions54/`，未重采样或裁剪。每条只保留 `motion.npz` 与可选的 `motion.sha256`（纯文本 SHA256）；不迁移旧 manifest、validation 报告或播放配置。

当前仅保留轨迹资产，运行时采样尚未接入。
