# 训练算法依赖

`rsl_rl/` 是本项目维护的 RSL-RL fork，加载器检查 `rsl_rl_ad_v1`、版本 `3.0.1+ad.v1`
和实际导入路径，避免误用环境中的其他同名包。
原始许可证及依赖内部说明保留，不随项目文档归档删除。

项目集成在 `rl_infra/learning/algorithm/rsl.py`，AMP 接线在 `rl_infra/learning/amp/ppo.py`。
不要通过修改导入路径绕过版本检查。训练与依赖环境边界见 [基础设施指南](../docs/infrastructure/README.md)。
