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

测试发现配置在 pyproject.toml：默认扫描 tests/，排除 manual/。测试能否运行取决于所选后端及依赖；本轮文档维护未执行训练、物理仿真或设备操作。
