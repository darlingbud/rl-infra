# 辅助工具

`scripts/` 保留 `.sh` 用户入口；正式 CLI 实现在 `src/sim2real/cli/`。
独立 Python 辅助工具按用途放在本目录。

| 子目录 | 内容 |
| --- | --- |
| `reward_visualizer/` | 奖励可视化网页，通过 `scripts/reward_visualize.sh` 启动。 |
| `plotjuggler/` | CSV 整理与 PlotJuggler 布局生成；现有 `.sh` 入口保持不变。 |
| `diagnostics/` | 历史观测抖动分析和关节速度滤波专项实验。部分默认输入属于已移除的旧采集数据，使用前须检查路径。 |
| `server_management/` | 历史指定任务的服务器启动/阶段切换脚本。包含固定任务、路径及远端操作，不是通用训练入口，不能用于直接重启当前任务。 |

本次仅移动工具并更新引用及项目根目录定位，不执行任何远程任务或真机操作。
