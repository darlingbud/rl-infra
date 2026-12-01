# RLlib Hydra 配置适配器

这是一个独立的 Hydra 配置树：`configs/rllib/experiment.yaml` 不继承现有
实验配置。配置按算法、环境、模型、采集、学习、资源和运行预算分组。

```python
from hydra import compose, initialize_config_dir
from pathlib import Path

from rl_infra.rllib import build_algorithm_config

config_dir = Path("configs/rllib").resolve()
with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
    experiment = compose(
        config_name="experiment",
        overrides=["learning.lr=0.0001", "runtime.training_iterations=5"],
    )

algorithm_config = build_algorithm_config(experiment)
# The caller can later pass algorithm_config to RLlib's build entry point.
```

`build_algorithm_config` 只返回配置，不调用 `build()`，不创建环境或远程
组件。`runtime` 是 CLI 停止与保存预算，不会传入 `PPOConfig`。当前只接入 PPO；
选择 `algorithm.kind=supermimic` 会明确抛出 `NotImplementedError`。

结构化 OmegaConf 合并会拒绝未知字段，解析插值，并在缺失值或未解析插值时失败。
适配层的 builder 函数按 RLlib 配置分组公开，供后续逐步扩展。

**TODO：**环境注册与实际 `env_config` 契约、RLModule 模型字段、训练预算到 CLI
生命周期的映射尚未实现或确认。该骨架不表示环境接入或训练闭环已验收。
