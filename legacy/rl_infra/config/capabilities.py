"""Qualified runtime routes: no algorithm implicitly selects another simulator."""


def validate_sim_route(c):
    from rl_infra.config.experiment import check
    if c.get('runtime') == 'go2_shared':
        from rl_infra.learning.runtime.composition import registered_backend_sim_routes
        registered = registered_backend_sim_routes()
        route = (c.sim.engine, c.sim.executor)
        valid = registered.get(c.sim.backend, frozenset())
        check(route in valid, 'sim',
              f'backend {c.sim.backend!r} has no registered engine/executor route {route!r}; '
              'no backend fallback is available')
        return
    backends={('isaaclab','physx'):{'isaaclab','isaac_physx'},('mujoco','warp'):{'mujoco_warp'}}
    route=(c.sim.engine,c.sim.executor)
    check(route in backends and c.sim.backend in backends[route], 'sim',
          f'unsupported engine/executor/backend route {route}/{c.sim.backend}; no backend fallback is available')


def validate_tracking_protocol(c):
    from dataclasses import asdict
    from rl_infra.config.schema import TrackingMetrics
    from rl_infra.config.experiment import check
    from omegaconf import OmegaConf
    check(OmegaConf.to_container(c.tracking,resolve=True)==asdict(TrackingMetrics()),'tracking',
          'unsupported tracking protocol; do not relabel historical RMS/mean data')


def validate_standard_go2_keypoints(robot):
    from rl_infra.environment.robot.definitions import GO2_KEYPOINT_POSITIONS
    from rl_infra.config.experiment import check
    check(list(robot.keybody_names)==list(GO2_KEYPOINT_POSITIONS),'robot.keybody_names','requires standard FL/FR/RL/RR keypoint order')
    check(robot.keypoint_semantics == 'standard_foot_link_origin_v1' and
          set(robot.keypoint_positions)==set(GO2_KEYPOINT_POSITIONS) and
          all(tuple(robot.keypoint_positions[k])==v for k,v in GO2_KEYPOINT_POSITIONS.items()),
          'robot.keypoint_positions','standard Go2 foot-link origins must match the declared robot interface')


def is_retired_go2_training_route(config):
    """Identify migrated Go2 reference training outside its shared composition."""
    from omegaconf import OmegaConf

    def select(path, default=None):
        return OmegaConf.select(config, path, default=default)

    return (
        select('runtime') not in ('go2_shared', 'ohmyamp')
        and select('robot.name') in ('go2', 'go2_12dof_reference')
        and select('task.provider', select('task.kind')) == 'reference_tracking'
    )


def validate_composed_route(raw):
    from omegaconf import OmegaConf
    from rl_infra.config.experiment import check
    runtime=raw.get('runtime')
    if runtime=='ohmyamp':return
    backend=OmegaConf.select(raw,'sim.backend')
    if runtime == 'tracking_shared':
        allowed=('mujoco_warp','isaac_physx')
    elif runtime == 'go2_shared':
        from rl_infra.learning.runtime.composition import registered_training_names
        allowed=registered_training_names()['backends']
    else:
        allowed=('isaaclab',)
    check(backend in allowed,'sim.backend',
          f'runtime {runtime or "on_policy"} cannot prepare {backend}; qualified profile backends are {allowed}. '
          'No backend fallback is permitted')
