# 辅助工具

| 工具 | 用途 |
| --- | --- |
| `generate_stand_motion.py` | 生成 10 秒标准站立；拒绝覆盖同名轨迹和来源文件 |
| `motions/append_transition.py` | 专项轨迹过渡拼接 |
| `motions/rebuild_flight.py` | 基于来源数据重建腾空段 |
| `motions/import_legacy_training.py` | 显式导入旧训练格式 |
| `reward_visualizer/` | 奖励曲线可视化页面，入口为 `scripts/reward_visualize.sh` |

这些工具不在训练循环中自动执行。修改轨迹应生成新目录并记录来源，不覆盖训练基线。
在项目根目录使用 `python -m tools.motions.<模块> --help` 查看专项工具参数。
通用导入/校验和播放见 [环境指南](../docs/environment/README.md)。
