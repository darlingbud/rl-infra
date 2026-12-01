"""Translate the standalone Hydra experiment schema into an RLlib config.

This module only configures RLlib. It does not create an environment, EnvRunner,
Learner, or Algorithm; those remain RLlib's responsibility when an Algorithm is
built by a future training entry point.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


_MISSING = "???"


@dataclass
class AlgorithmSettings:
    kind: str = "ppo"
    framework: str = "torch"


@dataclass
class EnvironmentSettings:
    name: str = _MISSING
    env_config: dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelSettings:
    model_config: dict[str, Any] = field(default_factory=dict)


@dataclass
class CollectionSettings:
    num_env_runners: int = 0
    num_envs_per_env_runner: int = 1
    rollout_fragment_length: int | str = "auto"
    batch_mode: str = "truncate_episodes"


@dataclass
class LearningSettings:
    gamma: float = 0.99
    lr: float = 0.0003
    train_batch_size_per_learner: int = 2048
    num_epochs: int = 10
    minibatch_size: int = 256
    clip_param: float = 0.2
    lambda_: float = 0.95
    entropy_coeff: float = 0.0
    vf_loss_coeff: float = 1.0
    use_gae: bool = True
    use_critic: bool = True
    use_kl_loss: bool = True


@dataclass
class ResourceSettings:
    num_cpus_for_main_process: int = 1
    num_learners: int = 0
    num_gpus_per_learner: float = 0.0
    num_cpus_per_env_runner: float = 1.0
    num_gpus_per_env_runner: float = 0.0


@dataclass
class RuntimeBudgetSettings:
    """CLI-level stop/checkpoint budgets; these are not AlgorithmConfig fields."""

    training_iterations: int | None = None
    env_steps: int | None = None
    wall_time_seconds: int | None = None
    checkpoint_every_iterations: int | None = None


@dataclass
class ExperimentSettings:
    name: str = "mimic-ppo"
    algorithm: AlgorithmSettings = field(default_factory=AlgorithmSettings)
    environment: EnvironmentSettings = field(default_factory=EnvironmentSettings)
    model: ModelSettings = field(default_factory=ModelSettings)
    collection: CollectionSettings = field(default_factory=CollectionSettings)
    learning: LearningSettings = field(default_factory=LearningSettings)
    resources: ResourceSettings = field(default_factory=ResourceSettings)
    runtime: RuntimeBudgetSettings = field(default_factory=RuntimeBudgetSettings)


def resolve_experiment_config(config: Mapping[str, Any] | Any) -> dict[str, Any]:
    """Resolve interpolation and enforce the standalone experiment schema.

    Unknown keys are rejected by merging into the structured schema. Missing
    OmegaConf values and unresolved interpolations fail during conversion.
    """
    try:
        from omegaconf import OmegaConf
    except ImportError as exc:
        raise ImportError(
            "Hydra configuration support requires the 'config' or 'rllib' extra."
        ) from exc

    source = config if OmegaConf.is_config(config) else OmegaConf.create(config)
    structured = OmegaConf.structured(ExperimentSettings)
    merged = OmegaConf.merge(structured, source)
    OmegaConf.set_struct(merged, True)
    resolved = OmegaConf.to_container(merged, resolve=True, throw_on_missing=True)
    if not isinstance(resolved, dict):
        raise TypeError("The experiment configuration must be a mapping.")
    return resolved


def build_ppo_environment(ppo_config: Any, environment: Mapping[str, Any]) -> Any:
    """Apply the environment registration name and serializable constructor data."""
    return ppo_config.environment(
        env=environment["name"],
        env_config=environment["env_config"],
    )


def build_ppo_model(ppo_config: Any, model: Mapping[str, Any]) -> Any:
    """Apply the RLModule model configuration through RLlib's public builder."""
    return ppo_config.rl_module(model_config=model["model_config"])


def build_ppo_collection(
    ppo_config: Any,
    collection: Mapping[str, Any],
    resources: Mapping[str, Any],
) -> Any:
    """Configure sampling and EnvRunner resource requests."""
    return ppo_config.env_runners(
        num_env_runners=collection["num_env_runners"],
        num_envs_per_env_runner=collection["num_envs_per_env_runner"],
        rollout_fragment_length=collection["rollout_fragment_length"],
        batch_mode=collection["batch_mode"],
        num_cpus_per_env_runner=resources["num_cpus_per_env_runner"],
        num_gpus_per_env_runner=resources["num_gpus_per_env_runner"],
    )


def build_ppo_learning(ppo_config: Any, learning: Mapping[str, Any]) -> Any:
    """Apply PPO optimization parameters through PPOConfig.training()."""
    return ppo_config.training(**learning)


def build_ppo_resources(ppo_config: Any, resources: Mapping[str, Any]) -> Any:
    """Configure driver and Learner resources; does not launch them."""
    ppo_config.resources(num_cpus_for_main_process=resources["num_cpus_for_main_process"])
    return ppo_config.learners(
        num_learners=resources["num_learners"],
        num_gpus_per_learner=resources["num_gpus_per_learner"],
    )


def build_algorithm_config(config: Mapping[str, Any] | Any) -> Any:
    """Build and return a configured ``PPOConfig`` without building an Algorithm.

    SuperMimic intentionally has no adapter yet and is rejected rather than
    silently falling back to PPO.
    """
    resolved = resolve_experiment_config(config)
    algorithm = resolved["algorithm"]
    if algorithm["kind"] == "supermimic":
        raise NotImplementedError("SuperMimic is not implemented by this adapter.")
    if algorithm["kind"] != "ppo":
        raise ValueError(f"Unsupported algorithm kind: {algorithm['kind']!r}")

    try:
        from ray.rllib.algorithms.ppo import PPOConfig
    except ImportError as exc:
        raise ImportError(
            "Building an RLlib config requires the 'rllib' extra "
            "(ray[rllib]==2.60.1)."
        ) from exc

    ppo_config = PPOConfig().framework(framework=algorithm["framework"])
    build_ppo_environment(ppo_config, resolved["environment"])
    build_ppo_model(ppo_config, resolved["model"])
    build_ppo_collection(ppo_config, resolved["collection"], resolved["resources"])
    build_ppo_learning(ppo_config, resolved["learning"])
    build_ppo_resources(ppo_config, resolved["resources"])
    return ppo_config
