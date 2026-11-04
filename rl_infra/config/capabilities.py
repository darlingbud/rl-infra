"""Qualified runtime routes: no algorithm implicitly selects another simulator."""


def validate_sim_route(c):
    from rl_infra.config.runtime import check
    backends={('isaaclab','physx'):{'isaaclab','isaac_physx'},('mujoco','warp'):{'mujoco_warp'}}
    route=(c.sim.engine,c.sim.executor)
    check(route in backends and c.sim.backend in backends[route], 'sim',
          f'unsupported engine/executor/backend route {route}/{c.sim.backend}; no backend fallback is available')


def validate_tracking_protocol(c):
    from dataclasses import asdict
    from rl_infra.config.schema import TrackingMetrics
    from rl_infra.config.runtime import check
    from omegaconf import OmegaConf
    check(OmegaConf.to_container(c.tracking,resolve=True)==asdict(TrackingMetrics()),'tracking',
          'unsupported tracking protocol; do not relabel historical RMS/mean data')
