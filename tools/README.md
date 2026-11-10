# 辅助工具

| 工具 | 用途 |
| --- | --- |
| `generate_stand_motion.py` | 生成 10 秒标准站立；拒绝覆盖同名轨迹和来源文件 |
| `plotjuggler/` | 生成 Isaac / SDK / 实机 CSV 的 PlotJuggler 对比布局 |

该工具不在训练循环中自动执行。修改轨迹应生成新目录并记录来源，不覆盖训练基线。
通用导入/校验和播放见 [环境指南](../docs/environment/README.md)。
