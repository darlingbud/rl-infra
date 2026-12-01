"""Hydra entry point for RLlib training."""

import logging
from fnmatch import fnmatchcase
from numbers import Real
from pathlib import Path

import hydra
import ray
from hydra.core.hydra_config import HydraConfig
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf
from ray.tune.utils import flatten_dict
from torch.utils.tensorboard import SummaryWriter

from rl_infra.config.rllib import build_algorithm_config

logger = logging.getLogger(__name__)


@hydra.main(
    version_base="1.3",
    config_path=str(Path(__file__).resolve().parents[3] / "configs"),
    config_name="train",
)
def main(cfg: DictConfig) -> None:
    """Build, optionally restore, train, save and release an Algorithm."""
    iterations = cfg.run.iterations
    checkpoint_every = cfg.run.checkpoint_every
    if type(iterations) is not int or iterations <= 0:
        raise ValueError("run.iterations must be a positive integer")
    if type(checkpoint_every) is not int or checkpoint_every < 0:
        raise ValueError("run.checkpoint_every must be a nonnegative integer")
    config = build_algorithm_config(cfg)
    output = Path(HydraConfig.get().runtime.output_dir)
    metrics_dir = output / "metrics"
    metrics_dir.mkdir(exist_ok=True)
    OmegaConf.save(cfg, output / "experiment.yaml", resolve=True)
    restore = to_absolute_path(cfg.run.restore) if cfg.run.restore else None
    algorithm = None
    writer = None
    owns_ray = not ray.is_initialized()
    try:
        writer = SummaryWriter(log_dir=str(metrics_dir))
        if owns_ray:
            ray.init(**OmegaConf.to_container(cfg.ray, resolve=True))
        algorithm = config.build_algo()
        if restore:
            algorithm.restore_from_path(restore)
        # The budget is additional iterations for this invocation, including resume.
        for iteration in range(1, iterations + 1):
            result = algorithm.train()
            # Preserve the restored training counter on the TensorBoard step axis.
            step = result["training_iteration"]
            metrics = {key: value for key, value in result.items() if key != "config"}
            for name, value in flatten_dict(metrics, delimiter="/").items():
                if isinstance(value, Real) and any(
                    fnmatchcase(name, pattern)
                    for pattern in cfg.logging.tensorboard.metrics
                ):
                    writer.add_scalar(name, value, global_step=step)
            writer.flush()
            logger.info("Training iteration %s", result["training_iteration"])
            if checkpoint_every and iteration % checkpoint_every == 0:
                path = algorithm.save_to_path(
                    output / "checkpoints" / f"iteration_{iteration:06d}"
                )
                logger.info("Checkpoint: %s", path)
        if cfg.run.save_final:
            logger.info(
                "Final checkpoint: %s",
                algorithm.save_to_path(output / "checkpoints" / "final"),
            )
    finally:
        try:
            if algorithm is not None:
                algorithm.stop()
        finally:
            try:
                if writer is not None:
                    writer.close()
            finally:
                if owns_ray and ray.is_initialized():
                    ray.shutdown()


if __name__ == "__main__":
    main()
