> 当前正在重新搭建框架：新 `rl_infra/` 为空包，旧实现归档于 `legacy/rl_infra/`。以下内容保留为历史说明，旧 CLI、测试和训练流程尚未迁移。

# RL Infra

仓库包含强化学习训练、轨迹处理、策略导出、后端适配、本地工作台，以及独立训练控制台。

本文档根据当前源码重新整理，不继承旧文档的验收结论。存在入口或测试不表示训练收敛、跨引擎一致或实机通过。

- [代码地图](docs/architecture.md)
- [配置与运行入口](docs/commands.md)
- [动作包导出](deployment_export/README.md)
- [独立训练控制台](apps/training-console/README.md)

依赖与安装入口为 [pyproject.toml](pyproject.toml)。基础依赖只有 NumPy；配置、训练、MuJoCo、工作台和包导出分别使用可选依赖组。Isaac Lab、设备 SDK 和外部 runtime 不由基础安装提供。

```sh
python -m pip install -e '.[config]'
python -m rl_infra.cli.config --help
```

`rllib` 可选依赖组包含 Ray 与 RLlib，版本固定为 2.60.1（`ray[rllib]` 同时安装两者）：

```bash
python -m pip install -e '.[rllib]'
python -c "import ray; from ray.rllib.algorithms.ppo import PPOConfig; print(ray.__version__)"
```

请在独立环境中安装；Ray 2.60.1 的 packaging/Gymnasium 要求与当前 Isaac Sim 5.1 环境冲突，不要直接安装到 env_isaaclab。
本地验证环境为 `.venv-rllib`，复用 env_isaaclab 的 PyTorch 等依赖，并覆盖 Ray、packaging 和 Gymnasium；它用于 RLlib 接入验证，不用于现有 Isaac Sim 训练。
这一步仅提供依赖，现有训练入口尚未迁移到 RLlib。

测试发现配置在 pyproject.toml：默认扫描 tests/，排除 manual/。测试能否运行取决于所选后端及依赖；本轮文档维护未执行训练、物理仿真或设备操作。
