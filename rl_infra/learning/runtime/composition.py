"""Explicit task, learning-route, backend, and reward-extension registration."""
from dataclasses import dataclass, field
import hashlib
import json
from typing import Callable


# Reserved independently of algorithm registration; no AMP implementation is
# installed until the reward module and its training contract exist.
AMP_STYLE_REWARD = "amp_style"


@dataclass(frozen=True)
class TaskRegistration:
    name: str
    capabilities: frozenset[str]
    observation_terms: frozenset[str]
    build: Callable
    predicted_reward_inputs: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class LearningRouteRegistration:
    name: str
    requires_task: frozenset[str]
    requires_backend: frozenset[str]
    build: Callable


@dataclass(frozen=True)
class BackendRegistration:
    name: str
    capabilities: frozenset[str]
    build: Callable
    validate_config: Callable = lambda config: None
    validate_inputs: Callable = lambda config, **inputs: None
    sim_routes: frozenset[tuple[str, str]] = field(default_factory=frozenset)
    real_reward_inputs: frozenset[str] = field(default_factory=frozenset)
    predicted_reward_inputs: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class RewardExtensionRegistration:
    """An optional reward module, independent of the selected learning route."""

    name: str
    requires: frozenset[str]
    build: Callable


@dataclass(frozen=True)
class _TrainingPlan:
    task: TaskRegistration
    route: LearningRouteRegistration
    backend: BackendRegistration
    rewards: tuple[RewardExtensionRegistration, ...]


@dataclass(frozen=True)
class TrainingComposition:
    """The selected backend adapter, shared task, and learner for one run."""

    backend: object
    task: object
    observer: object
    learner: object
    algorithm: str
    simulator: str
    observations: object = None
    reward_extensions: tuple[object, ...] = field(default_factory=tuple)


def _value(config, path, default=None):
    value = config
    for part in path.split("."):
        if value is None:
            return default
        if isinstance(value, dict):
            value = value.get(part, default)
        else:
            value = getattr(value, part, default)
    return default if value is None else value


def _selected_observations(config):
    observation = _value(config, "observation")
    if observation is None:
        return set()
    selected = set()
    for key in ("actor_terms", "critic_terms", "actor_history_terms",
                "critic_history_terms", "future_reference_terms"):
        selected.update(_value(config, "observation." + key, []) or [])
    return selected


def _selected_capabilities(config):
    task_selected = set()
    backend_selected = set()
    from rl_infra.config.randomization import selected_randomization_items
    randomization_items = selected_randomization_items(_value(config, "randomization"))
    if randomization_items:
        task_selected.add("domain_randomization")
        backend_selected.update(
            f"randomization:{item}" for item in randomization_items)
        if "observation_noise" in randomization_items:
            task_selected.add("observation_noise")
            if _value(config, "algorithm.name") == "supermimic":
                task_selected.add("predicted_observation_noise")
                backend_selected.add("predicted_observation_noise")
    if _value(config, "assistive_wrench.enabled", False):
        task_selected.add("assistive_wrench")
        backend_selected.add("assistive_wrench")
    if _value(config, "motion.chain", "none") not in (None, "none"):
        task_selected.add("motion_chaining")
        backend_selected.add("motion_chaining")
    initialization = _value(config, "initialization.kind")
    if initialization:
        capability = "initialization:" + str(initialization)
        task_selected.add(capability)
        backend_selected.add(capability)
    start_mode = _value(config, "initialization.start_mode")
    if start_mode:
        capability = "start_mode:" + str(start_mode)
        task_selected.add(capability)
        backend_selected.add(capability)
    actuator = _value(config, "robot.actuator_kind")
    if actuator:
        backend_selected.add("actuator:" + str(actuator))
    return task_selected, backend_selected


class CompositionRegistry:
    """Small in-repository registry with one capability preflight seam."""

    def __init__(self):
        self.tasks = {}
        self.learning_routes = {}
        self.backends = {}
        self.reward_extensions = {}

    def clone(self):
        result = CompositionRegistry()
        result.tasks.update(self.tasks)
        result.learning_routes.update(self.learning_routes)
        result.backends.update(self.backends)
        result.reward_extensions.update(self.reward_extensions)
        return result

    @staticmethod
    def _add(registry, registration, kind):
        if registration.name in registry:
            raise ValueError(f"{kind} {registration.name!r} is already registered")
        registry[registration.name] = registration
        return registration

    def register_task(self, registration):
        return self._add(self.tasks, registration, "Task")

    def register_learning_route(self, registration):
        return self._add(self.learning_routes, registration, "Learning route")

    def register_backend(self, registration):
        return self._add(self.backends, registration, "Backend")

    def register_reward_extension(self, registration):
        return self._add(self.reward_extensions, registration, "Reward extension")

    def plan(self, config, *, reward_extensions=()):
        """Resolve registrations and reject unsupported selections without constructing anything."""
        task_name = _value(config, "task.provider")
        route_name = _value(config, "algorithm.name")
        backend_name = _value(config, "sim.backend")
        try:
            task = self.tasks[task_name]
        except KeyError:
            raise ValueError(f"No task registered for {task_name!r}") from None
        try:
            route = self.learning_routes[route_name]
        except KeyError:
            detail = "; AMP-style reward extensions are a separate registration slot"
            raise ValueError(f"No learning route registered for {route_name!r}{detail}") from None
        try:
            backend = self.backends[backend_name]
        except KeyError:
            raise ValueError(f"No backend registered for {backend_name!r}") from None
        engine = _value(config, "sim.engine")
        executor = _value(config, "sim.executor")
        if backend.sim_routes and engine is not None and executor is not None:
            sim_route = (engine, executor)
            if sim_route not in backend.sim_routes:
                raise ValueError(
                    f"Backend {backend_name!r} does not register engine/executor route "
                    f"{sim_route!r}; no backend fallback is available"
                )

        missing_task = route.requires_task - task.capabilities
        if missing_task:
            raise ValueError(
                f"Task {task_name!r} lacks required capabilities for {route_name!r}: "
                f"{sorted(missing_task)!r}"
            )
        missing_backend = route.requires_backend - backend.capabilities
        if missing_backend:
            raise ValueError(
                f"Backend {backend_name!r} lacks required capabilities for {route_name!r}: "
                f"{sorted(missing_backend)!r}"
            )
        selected_task, selected_backend = _selected_capabilities(config)
        unsupported_task = selected_task - task.capabilities
        if unsupported_task:
            raise ValueError(
                f"Task {task_name!r} does not support selected capabilities: "
                f"{sorted(unsupported_task)!r}"
            )
        unsupported_backend = selected_backend - backend.capabilities
        if unsupported_backend:
            raise ValueError(
                f"Backend {backend_name!r} does not support "
                f"selected capabilities: {sorted(unsupported_backend)!r}"
            )
        observations = _selected_observations(config)
        unsupported_observations = observations - task.observation_terms
        if unsupported_observations:
            raise ValueError(
                f"Task {task_name!r} does not support selected observation terms: "
                f"{sorted(unsupported_observations)!r}"
            )
        backend.validate_config(config)
        from rl_infra.config.reward import required_reward_inputs
        required_inputs = required_reward_inputs(_value(config, "reward"))
        missing_real_inputs = required_inputs - backend.real_reward_inputs
        if missing_real_inputs:
            raise ValueError(
                f"Backend {backend_name!r} lacks required reward inputs: "
                f"{sorted(missing_real_inputs)!r}"
            )
        if "predicted_task_computation" in route.requires_task:
            missing_predicted_inputs = required_inputs - task.predicted_reward_inputs
            if missing_predicted_inputs:
                raise ValueError(
                    f"Task {task_name!r} prediction lacks required reward inputs: "
                    f"{sorted(missing_predicted_inputs)!r}"
                )
            missing_backend_prediction_inputs = (
                required_inputs - backend.predicted_reward_inputs
            )
            if missing_backend_prediction_inputs:
                raise ValueError(
                    f"Backend {backend_name!r} prediction lacks required reward inputs: "
                    f"{sorted(missing_backend_prediction_inputs)!r}"
                )

        rewards = []
        for name in reward_extensions:
            try:
                extension = self.reward_extensions[name]
            except KeyError:
                raise ValueError(f"No reward extension registered for {name!r}") from None
            available = task.capabilities | backend.capabilities
            missing = extension.requires - available
            if missing:
                raise ValueError(
                    f"Reward extension {name!r} lacks required capabilities: {sorted(missing)!r}"
                )
            rewards.append(extension)
        return _TrainingPlan(task, route, backend, tuple(rewards))

    def names(self):
        return {
            "tasks": tuple(sorted(self.tasks)),
            "learning_routes": tuple(sorted(self.learning_routes)),
            "backends": tuple(sorted(self.backends)),
        }


def _learner(config, backend, observations):
    from rl_infra.learning.algorithm.go2_shared.learner import Learner

    odometry_layout = None
    if config.algorithm.odometry.enabled:
        from rl_infra.learning.observation.spec import layout

        odometry_layout = layout(
            config.observation, "actor", backend.observation_sizes)

    return Learner(
        backend,
        observations["policy"].shape[-1],
        observations["critic"].shape[-1],
        config,
        config.machine.device,
        odometry_layout=odometry_layout,
    )


def _reference_task(config, backend):
    del config
    return backend.shared_task


def _isaac_config(config):
    if _value(config, "runtime") != "go2_shared":
        raise ValueError("Isaac Lab Go2 composition requires the go2_shared runtime")


def _warp_config(config):
    if _value(config, "runtime") != "go2_shared":
        raise ValueError("MuJoCo Warp Go2 composition requires the go2_shared runtime")
    from rl_infra.config.randomization import selected_randomization_items
    randomization = _value(config, "randomization")
    if "material" in selected_randomization_items(randomization):
        dynamics = _value(randomization, "dynamics")
        static = list(_value(dynamics, "static_friction"))
        dynamic = list(_value(dynamics, "dynamic_friction"))
        restitution = list(_value(dynamics, "restitution"))
        if static != dynamic:
            raise ValueError(
                "MuJoCo Warp randomization:material cannot represent independent "
                "static and dynamic friction ranges; configure identical ranges"
            )
        if restitution != [0.0, 0.0]:
            raise ValueError(
                "MuJoCo Warp randomization:restitution is unsupported: its "
                "contact model has no independent restitution coefficient"
            )
        sim = _value(config, "sim")
        if bool(_value(sim, "self_collisions")):
            raise ValueError(
                "MuJoCo Warp randomization:material is calibrated only for "
                "robot/world-floor contacts; robot self-collision material "
                "combination is unsupported"
            )
        mimic_rigid = bool(_value(
            _value(sim, "robot.models.isaaclab"), "mimic_rigid_properties"))
        ground_friction = (
            float(_value(sim, "friction")) if mimic_rigid else 0.5
        )
        ground_mode = (
            str(_value(sim, "material_combine_mode"))
            if mimic_rigid else "average"
        )
        import torch
        from rl_infra.learning.dr.material import map_physx_friction_to_mujoco_sliding
        endpoints = torch.tensor(static, dtype=torch.float64)
        mapped = map_physx_friction_to_mujoco_sliding(
            endpoints, physx_ground_friction=ground_friction,
            robot_combine_mode=str(_value(sim, "material_combine_mode")),
            ground_combine_mode=ground_mode,
        )
        if torch.isclose(mapped[0], mapped[1], rtol=0, atol=1e-12):
            raise ValueError(
                "MuJoCo Warp randomization:material mapping would make the selected friction "
                "randomization physically constant under the configured PhysX combine mode"
            )


def _isaac_inputs(config, *, env=None, observations=None, **_):
    del config
    if env is None or observations is None:
        raise ValueError("Isaac Lab composition requires an initialized environment")


def _warp_inputs(config, *, motion=None, output_dir=None, kinematics_urdf=None, **_):
    del config
    if motion is None or output_dir is None:
        raise ValueError("MuJoCo Warp composition requires motion and an output directory")
    if kinematics_urdf is None:
        raise ValueError("MuJoCo Warp composition requires the validated shared URDF")


def _build_isaac(config, *, env=None, asset_path=None, observations=None, **_):
    from rl_infra.backends.isaaclab.control_task_adapter import (
        IsaacLabGo2Adapter,
        TransitionObserver,
    )

    backend = IsaacLabGo2Adapter(env, asset_path)
    return backend, TransitionObserver(backend), observations


def _build_warp(config, *, motion=None, asset_path=None, output_dir=None,
                robot_asset=None, kinematics_urdf=None, **_):
    from rl_infra.backends.mujoco_warp.go2 import MujocoWarpGo2Adapter

    backend = MujocoWarpGo2Adapter(
        config, motion, asset_path, output_dir, robot_asset=robot_asset,
        kinematics_urdf=kinematics_urdf)
    observations = backend.reset()
    return backend, backend, observations


def _go2_observation_terms():
    from rl_infra.learning.observation.spec import (
        COMMAND,
        PROPRIOCEPTION,
        REFERENCE,
        TRACKING_OFFSET,
        widths,
    )

    return frozenset(widths(12, 4, 1, 1, 0, 0, ())) | frozenset(
        PROPRIOCEPTION + REFERENCE + COMMAND + TRACKING_OFFSET)


def _make_default_registry():
    registry = CompositionRegistry()
    observations = _go2_observation_terms()
    registry.register_task(TaskRegistration(
        name="reference_tracking",
        # The task owns reset/randomization semantics; a backend must separately
        # declare that it can apply each selected feature.
        capabilities=frozenset({
            "real_task_computation",
            "predicted_task_computation",
            "observation_noise",
            "predicted_observation_noise",
            "domain_randomization",
            "initialization:reference_state",
            "start_mode:adaptive",
            "start_mode:random",
            "start_mode:first",
        }),
        observation_terms=observations,
        build=_reference_task,
        predicted_reward_inputs=frozenset({
            "joint_acceleration",
            "nominal_pd_demand",
            "foot_velocity_w",
            "foot_contact_force_w",
            "joint_position",
            "joint_velocity",
            "previous_joint_velocity",
            "pd_target",
            "pd_gains",
            "rated_effort",
        }),
    ))
    registry.register_learning_route(LearningRouteRegistration(
        "mimic_ppo",
        frozenset({"real_task_computation"}),
        frozenset({"real_interaction"}),
        _learner,
    ))
    registry.register_learning_route(LearningRouteRegistration(
        "supermimic",
        frozenset({"real_task_computation", "predicted_task_computation"}),
        frozenset({"real_interaction"}),
        _learner,
    ))
    reset_capabilities = frozenset({
        "initialization:reference_state",
        "start_mode:adaptive",
        "start_mode:random",
        "start_mode:first",
        "actuator:ideal_pd",
    })
    isaac_randomization = frozenset(
        f"randomization:{item}" for item in (
            "mass_inertia", "center_of_mass", "pd_gains", "material",
            "planar_velocity_impulse", "foot_force", "base_torque",
            "observation_noise",
        ))
    warp_randomization = frozenset(
        f"randomization:{item}" for item in (
            "mass_inertia", "center_of_mass", "pd_gains",
            "material", "planar_velocity_impulse", "foot_force",
            "base_torque", "observation_noise",
        ))
    # Warp supports the shared randomized features with explicit material
    # capability checks for fields its contact model cannot represent.
    registry.register_backend(BackendRegistration(
        "isaaclab",
        frozenset({
            "real_interaction",
            "predicted_observation_noise",
        }) | reset_capabilities | isaac_randomization,
        _build_isaac,
        validate_config=_isaac_config,
        validate_inputs=_isaac_inputs,
        sim_routes=frozenset({("isaaclab", "physx")}),
        real_reward_inputs=frozenset({
            "joint_acceleration", "nominal_pd_demand", "applied_actuator_torque",
            "foot_velocity_w", "foot_contact_force_w", "joint_position",
            "joint_velocity", "previous_joint_velocity", "pd_target", "pd_gains",
            "rated_effort",
        }),
        predicted_reward_inputs=frozenset({
            "joint_acceleration", "nominal_pd_demand", "foot_velocity_w",
            "foot_contact_force_w", "joint_position", "joint_velocity",
            "previous_joint_velocity", "pd_target", "pd_gains", "rated_effort",
        }),
    ))
    registry.register_backend(BackendRegistration(
        "mujoco_warp",
        frozenset({
            "real_interaction",
            "predicted_observation_noise",
        }) | reset_capabilities | warp_randomization,
        _build_warp,
        validate_config=_warp_config,
        validate_inputs=_warp_inputs,
        sim_routes=frozenset({("mujoco", "warp")}),
        real_reward_inputs=frozenset({
            "joint_acceleration", "nominal_pd_demand", "applied_actuator_torque",
            "foot_velocity_w", "foot_contact_force_w", "joint_position",
            "joint_velocity", "previous_joint_velocity", "pd_target", "pd_gains",
            "rated_effort",
        }),
        predicted_reward_inputs=frozenset({
            "joint_acceleration", "nominal_pd_demand", "foot_contact_force_w",
            "joint_position", "joint_velocity", "previous_joint_velocity",
            "pd_target", "pd_gains", "rated_effort",
        }),
    ))
    return registry


DEFAULT_COMPOSITION_REGISTRY = _make_default_registry()


def registered_training_names():
    return DEFAULT_COMPOSITION_REGISTRY.names()


def registered_backend_sim_routes():
    return {
        name: registration.sim_routes
        for name, registration in DEFAULT_COMPOSITION_REGISTRY.backends.items()
    }


def preflight_training(config, *, registry=DEFAULT_COMPOSITION_REGISTRY,
                       reward_extensions=()):
    """Validate a composition before resource, model, or simulator startup."""
    return registry.plan(config, reward_extensions=reward_extensions)


def training_capability_identity(config, *, registry=DEFAULT_COMPOSITION_REGISTRY,
                                 reward_extensions=()):
    """Stable identity for the declared task/route/backend capability contract."""
    plan = registry.plan(config, reward_extensions=reward_extensions)
    selected_task, selected_backend = _selected_capabilities(config)
    identity = {
        "task": {
            "name": plan.task.name,
            "capabilities": sorted(plan.task.capabilities),
            "selected": sorted(selected_task),
            "predicted_reward_inputs": sorted(plan.task.predicted_reward_inputs),
        },
        "route": {
            "name": plan.route.name,
            "requires_task": sorted(plan.route.requires_task),
            "requires_backend": sorted(plan.route.requires_backend),
        },
        "backend": {
            "name": plan.backend.name,
            "capabilities": sorted(plan.backend.capabilities),
            "selected": sorted(selected_backend),
            "sim_routes": sorted(sorted(route) for route in plan.backend.sim_routes),
            "real_reward_inputs": sorted(plan.backend.real_reward_inputs),
            "predicted_reward_inputs": sorted(plan.backend.predicted_reward_inputs),
        },
        "reward_extensions": sorted(extension.name for extension in plan.rewards),
    }
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def compose_training(config, env=None, asset_path=None, observations=None, *,
                     motion=None, output_dir=None, robot_asset=None,
                     kinematics_urdf=None,
                     reward_extensions=(),
                     registry=DEFAULT_COMPOSITION_REGISTRY) -> TrainingComposition:
    """Build one preflighted composition; never choose a fallback implementation."""
    plan = registry.plan(config, reward_extensions=reward_extensions)
    inputs = dict(
        env=env,
        asset_path=asset_path,
        observations=observations,
        motion=motion,
        output_dir=output_dir,
        robot_asset=robot_asset,
        kinematics_urdf=kinematics_urdf,
    )
    plan.backend.validate_inputs(config, **inputs)
    backend, observer, observations = plan.backend.build(config, **inputs)
    task = plan.task.build(config, backend)
    learner = plan.route.build(config, backend, observations)
    rewards = tuple(extension.build(config, task, backend) for extension in plan.rewards)
    return TrainingComposition(
        backend=backend,
        task=task,
        observer=observer,
        learner=learner,
        algorithm=config.algorithm.name,
        simulator=config.sim.backend,
        observations=observations,
        reward_extensions=rewards,
    )
