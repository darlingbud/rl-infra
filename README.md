# RL Infra

Go2 强化学习训练框架：Mimic / AMP 训练、参考轨迹处理、模型导出和简单 MuJoCo sim2sim 验证。
提供本地网页工作台查看训练、TensorBoard 和轨迹；实机侧仅保留单次 ONNX 验证入口。
常驻运动服务和 OTA 不在本仓库维护。

## 从这里开始

以下命令在项目根目录执行。`python` 必须来自对应环境，不能假设训练环境已经安装 MuJoCo。

| 用途 | 环境要求 |
| --- | --- |
| 训练、Isaac Lab 策略播放 | 已配置 Isaac Lab、PyTorch、维护的 RSL-RL 和训练依赖 |
| 检查点导出、ONNX 转换 | PyTorch、ONNX、Hydra/OmegaConf；不启动 Isaac Lab |
| MuJoCo 验证 | MuJoCo、ONNX Runtime、NumPy、Hydra/OmegaConf |
| 部署包导出 | ONNX Runtime、NumPy、Hydra/OmegaConf；不依赖设备 SDK |
| 单次实机验证 | Unitree SDK2、ONNX Runtime、NumPy；准备阶段另需 MuJoCo 环境 |

在已经配置好的环境中，可用 `python -m pip install -e '.[config]'` 注册项目。
其他可选依赖组见 [pyproject.toml](pyproject.toml)；它们不负责安装 Isaac Lab 或 Unitree SDK2。

```bash
# 训练环境：先检查配置、资产、策略接口，不启动物理仿真
python -m rl_infra.cli.train --preflight experiment=mimic_stand_robust

# 新建强扰动站立训练
python -m rl_infra.cli.train experiment=mimic_stand_robust

# 指定轨迹训练 Mimic；使用该轨迹清单声明的循环方式
python -m rl_infra.cli.train experiment=mimic \
  motion.bundle=assets/motions/panda_walk_sway_standard motion.loop_mode=manifest

# AMP 原地转向：任务指令与专家动作风格分离
python -m rl_infra.cli.train experiment=amp_yaw_turn

# 随机大角度转身，完成后静止（迁移自 OhMyAMP_MultiTurn）
python -m rl_infra.cli.train experiment=amp_multi_turn
```

训练命令会实际启动 GPU 任务，预检通过不代表训练收敛或模型可安全部署。

## 导出和验证

下列 `/path/...` 是需要替换的路径，输出目录应不存在。

```bash
python -m rl_infra.cli.export /path/model_6999.pt --output /path/export
python -m rl_infra.cli.export_onnx /path/export --output /path/export_onnx

# 脚本选择独立的 MuJoCo Python，参见验证指南
bash scripts/sim2sim.sh /path/export_onnx --headless --duration 10
```

部署服务使用的 `go2.policy.package.v2` 由独立的 [deployment_export/](deployment_export/README.md) 生成。
它与 Python 单次 `onnxreal` 的运行参数格式不同，不能直接互换。

## 文档

- [文档总览与代码地图](docs/README.md)
- [机器人、轨迹与任务](docs/environment/README.md)
- [配置、训练、PPO / AMP 与 RSI](docs/learning/README.md)
- [模型导出、仿真、单次实机与数据记录](docs/validation/README.md)
- [环境、服务器、训练日志与 TensorBoard](docs/infrastructure/README.md)
- [网页工作台](docs/infrastructure/workbench.md)：`bash scripts/webapp.sh serve --no-open`，打开 `http://127.0.0.1:8360/`
- [测试说明](tests/README.md)

## 目录边界

`configs/` 按 environment / learning / validation / infrastructure 分组，源码使用相同主分类。
`backends/` 仅做平台适配，`policy/` 保留跨后端契约和导出，`cli/` 是命令入口。
原 `motions/`、`infra/`、`collection/` 仅保留少量历史命令兼容层。

训练结果在 `runs/`，下载模型在 `imports/`，验证数据在 `outputs/`，交付物在 `releases/`。
旧手册、实验报告、论文和截图已移入 Git 忽略的 `backups/documentation/`，不是当前操作依据。
备份仅在本机存在，不会随 Git 克隆；机器人模型自带的文档和许可证未迁移。
