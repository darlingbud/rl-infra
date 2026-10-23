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
| `tensorboard.sh` | 启动/复用远端 TensorBoard 并建立隧道 |
| `webapp.sh` | 本地网页工作台，训练看板、TensorBoard 和轨迹库 |
| `reward_visualize.sh` | 本地奖励配置可视化，不是训练工作台 |
| `select_python.sh` | 服务器辅助脚本使用的解释器选择逻辑 |

参数以脚本和 CLI 的 `--help` 为准。环境与日志见 [基础设施指南](../docs/infrastructure/README.md)，
模型与验证见 [验证指南](../docs/validation/README.md)。onnxplay 只做本机单次验证；服务和 OTA 仍在独立运行时仓库。
