"""Strict CPU execution profile, resolved against an immutable policy snapshot."""
from dataclasses import dataclass
import math
from pathlib import Path
from omegaconf import MISSING, OmegaConf
from rl_infra.config.experiment import ConfigurationError, check


@dataclass
class CpuSimulation:
    purpose: str = MISSING
    engine: str = MISSING
    executor: str = MISSING
    asset_manifest: str = MISSING
    physics_dt: float = MISSING


def resolve_cpu_sim(config, root, path=None):
    path=Path(path) if path is not None else Path('configs/sim/mujoco/cpu.yaml')
    if not path.is_absolute():path=Path(root)/path
    try:
        profile=OmegaConf.merge(OmegaConf.structured(CpuSimulation),OmegaConf.load(path))
        context=OmegaConf.create(OmegaConf.to_container(config,resolve=False))
        context.cpu_execution=profile
        value=OmegaConf.to_object(context.cpu_execution)
        check((value.purpose,value.engine,value.executor)==('evaluation','mujoco','cpu'),
              'sim','CPU evaluation requires an explicit MuJoCo/CPU evaluation profile; no backend fallback')
        check(math.isfinite(value.physics_dt) and value.physics_dt>0,'sim.physics_dt','positive finite timestep required')
        check(bool(value.asset_manifest),'sim.asset_manifest','asset must be selected')
        return value
    except ConfigurationError:raise
    except Exception as exc:
        raise ConfigurationError(f'CPU simulation profile {path}: {exc}') from exc
