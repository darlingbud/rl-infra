"""Translate Hydra experiment settings into RLlib configuration."""

from omegaconf import DictConfig, OmegaConf
from ray.rllib.algorithms.algorithm_config import AlgorithmConfig
from ray.rllib.algorithms.ppo import PPOConfig


ALGORITHM_CONFIGS = {"ppo": PPOConfig}


def build_algorithm_config(experiment: DictConfig) -> AlgorithmConfig:
    """Build PPO using public configuration methods on the new API stack."""
    config = ALGORITHM_CONFIGS[experiment.algorithm.name]().api_stack(
        enable_rl_module_and_learner=True,
        enable_env_runner_and_connector_v2=True,
    )
    settings = OmegaConf.to_container(experiment.algorithm.settings, resolve=True)
    methods = {
        "environment": config.environment,
        "framework": config.framework,
        "env_runners": config.env_runners,
        "learners": config.learners,
        "training": config.training,
        "debugging": config.debugging,
        "reporting": config.reporting,
    }
    for section, values in settings.items():
        if section not in methods:
            raise ValueError(f"Unsupported RLlib configuration section: {section}")
        methods[section](**values)
    config.validate()
    return config
