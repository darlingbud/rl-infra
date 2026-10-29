# 常用脚本

在项目根目录运行。训练主入口是 `python -m rl_infra.cli.train`，其余常用脚本如下。

| 脚本 | 用途 |
| --- | --- |
| `play_motion.sh` | 参考轨迹运动学播放，`SIM2REAL_PYTHON` 必须具备 MuJoCo |
| `play.sh` | Isaac Lab 策略播放，使用 `SIM2REAL_PYTHON` |
| `export.sh` | CPU 导出检查点，使用 `SIM2REAL_PYTHON` |
| `sim2sim.sh` | ONNX + MuJoCo 闭环，使用 `SIM2REAL_MUJOCO_PYTHON` |
| `onnxplay.sh` | ONNX → Unitree Python SDK → 本机 Unitree MuJoCo，固定 lo/domain 77 |
| `onnxreal.sh` | 单次实机验证；`--dry-run` 才是完全离线 |
| `download.sh` | 从配置的服务器下载训练检查点 |
| `servers.sh` | 读取服务器清单 |
| `latest_run.sh` | 查看服务器最近训练目录 |
| `tensorboard.sh` | 查看 worker/jobs 新任务日志，启动/复用远端 TensorBoard 并建立隧道 |
| `webapp.sh` | 本地网页工作台，训练看板、TensorBoard 和轨迹库 |
| `reward_visualize.sh` | 本地奖励配置可视化，不是训练工作台 |
| `select_python.sh` | 服务器辅助脚本使用的解释器选择逻辑 |

参数以脚本和 CLI 的 `--help` 为准。环境与日志见 [基础设施指南](../docs/infrastructure/README.md)，
模型与验证见 [验证指南](../docs/validation/README.md)。onnxplay 只做本机单次验证；服务和 OTA 仍在独立运行时仓库。

TensorBoard 新任务查看：

```bash
bash scripts/tensorboard.sh server2  # http://127.0.0.1:16002
bash scripts/tensorboard.sh server3  # http://127.0.0.1:16003
bash scripts/tensorboard.sh server2 <task_id>/<attempt_id>
```

默认递归读取 `/home/<user>/.local/share/rl-infra/training-console/worker/jobs`，
可选参数为其下的任务 ID 或 `任务 ID/尝试 ID`，不再是旧 run 名称。
脚本通过 `tensorboard_runs.py` 从每个任务 `assignment.json` 的 `preview.display_name`
读取动作名称，在 worker 旁生成 `tensorboard-runs/` 符号链接视图。TensorBoard 显示
`1028_右空翻一圈__训练记录_<短标识>`，同名动作的不同训练记录不会混在一起。
不移动或修改原始日志；新增任务后重新运行脚本刷新映射。名称缺失时回退到动作 ID。

脚本仅自动迁移同账号、相同 Python、监听 `127.0.0.1:6006` 且读取本仓库旧 `runs`、
worker/jobs 或上述展示目录的 TensorBoard；不会停止训练或其他项目的 TensorBoard。
其他目录的实例占用端口时会明确报错。映射代码随 SSH 命令传递，无需先更新服务器仓库。
