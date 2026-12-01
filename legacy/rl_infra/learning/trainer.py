"""The public training interface; runtime implementations stay behind MimicTrainer."""
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import time


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


@dataclass(frozen=True)
class TrainingOptions:
    preflight: bool = False
    gui: bool = False
    run_name: str | None = None


class MimicTrainer:
    """Own the lifecycle of a composed reference-tracking experiment."""

    def __init__(self, experiment, options=None):
        self.experiment = experiment
        self.options = options or TrainingOptions()

    def train(self):
        experiment, args = self.experiment, self.options
        from rl_infra.learning.runtime.composition import (
            preflight_training,
            training_capability_identity,
        )
        from rl_infra.learning.runtime.go2.checkpoint_contract import (
            RESUME_PHYSICS_SEMANTICS,
            TASK_SEMANTICS_VERSION,
        )
        preflight_training(experiment.config)

        import numpy as np
        import random
        import torch
        from rl_infra.learning.preflight import preflight, contract_digest
        from rl_infra.policy.contract import interface

        c = experiment.config
        paths = experiment.paths()
        motion, asset, policy, digest = preflight(experiment)
        if args.preflight:
            print(json.dumps(dict(
                status="preflight_passed", runtime=c.runtime,
                algorithm=c.algorithm.name, simulation_verified=False,
                policy_interface=policy), indent=2))
            return 0
        if c.sim.backend == "mujoco_warp":
            from rl_infra.learning.runtime.go2.mujoco_warp_runner import train as train_warp
            return train_warp(experiment, args, (motion, asset, policy, digest))
        if not torch.cuda.is_available():
            raise RuntimeError("Go2 Isaac Lab requires a usable CUDA device")

        name = args.run_name or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        if not name or name in (".", "..") or "/" in name or "\\" in name:
            raise ValueError("--run-name must be one directory name")
        output = experiment.snapshot(Path(paths["machine.runs_dir"]) / c.name / name)
        app = env = writer = None
        try:
            random.seed(c.train.seed)
            np.random.seed(c.train.seed)
            torch.manual_seed(c.train.seed)
            from isaaclab.app import AppLauncher
            app = AppLauncher(headless=not args.gui, device=c.machine.device).app
            from rl_infra.backends.isaaclab.joint_env import JointReferenceEnv, environment_config
            cfg = environment_config(
                c, asset, Path(paths["sim.robot.models.isaaclab.asset_manifest"]),
                motion, output / "asset_cache")
            env = JointReferenceEnv(cfg, c, motion, asset)
            observations, _ = env.reset()
            from rl_infra.learning.runtime.composition import compose_training
            composition = compose_training(
                c, env, paths["sim.robot.models.isaaclab.asset_manifest"], observations)
            task, observer, learner = composition.backend, composition.observer, composition.learner
            env.collection_observer = observer
            observer.check_observations(observations)
            topology = dict(
                link_names=list(env.robot.body_names),
                shape_count=env.robot.root_physx_view.max_shapes,
                shape_order="PhysX articulation material-property index")
            policy.update(interface(c, motion.arrays["joint_names"].tolist(), topology))
            digest = contract_digest(c, policy)
            capability_identity = training_capability_identity(c)
            write_json(output / "policy_interface.json", policy)
            from rl_infra.environment.robot.state import RobotState
            write_json(output / "runtime_contract.json", dict(
                runtime=c.runtime, algorithm=c.algorithm.name, contract_sha256=digest,
                task_semantics_version=TASK_SEMANTICS_VERSION,
                capability_identity=capability_identity,
                actor_dimension=observations["policy"].shape[-1],
                critic_dimension=observations["critic"].shape[-1],
                policy_input=policy["policy_input"], state_dimension=task.state_dim,
                context_dimension=task.context_dim, state_fields=RobotState.field_widths(task.n),
                precision="fp32", backend="isaaclab",
                auxiliary_reset_policy="zero before first physical control step; measured thereafter; reset samples masked on read",
                resume_physics_semantics=RESUME_PHYSICS_SEMANTICS))

            from rl_infra.learning.action.residual import history_value
            from rl_infra.learning.runtime.go2.lifecycle import run_lifecycle
            from rl_infra.learning.runtime.go2.logging import RunLogger
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(str(output / "tensorboard")) if c.logging.tensorboard.enabled else None
            logger = RunLogger(c, output, writer)
            from rl_infra.learning.runtime.go2.watch import start_parallel_evaluation
            start_parallel_evaluation(output, c, experiment.root)
            env.metrics.drain()
            training_started = time.perf_counter()
            actor_before = world_before = 0

            def collect_transition(obs, active_learner):
                with torch.no_grad():
                    state0 = task.capture()
                    clock = task.clock()
                    previous = history_value(env.raw, c.action).clone()
                    tracking0 = env.tracking_rewards.clone()
                    observation_history = task.observation_history_snapshot()
                    policy_observations = active_learner.policy_observation(
                        obs, state0, clock, env, previous_action=previous)
                    actor, critic = (
                        policy_observations["policy"].clone(),
                        policy_observations["critic"].clone(),
                    )
                    action, logp = active_learner.act(actor)
                    next_obs, reward, terminated, _, _ = env.step(action)
                    terminal = observer.last
                    observer.check_observations(next_obs)
                    if not torch.equal(terminated, terminal["terminated"]):
                        raise RuntimeError("Terminal-state capture mismatch")
                    transition = dict(
                        s0=state0, s1=terminal["s1"], clock=clock,
                        previous=previous, tracking0=tracking0, context=terminal["context"],
                        actor=actor, critic=critic, action=action, logp=logp,
                        reward=terminal["reward"], next_critic=terminal["next_critic"],
                        terminated=terminal["terminated"], ended=terminal["ended"])
                    if observation_history is not None:
                        transition.update({
                            f"{group}_history": value
                            for group, value in observation_history.items()
                        })
                return next_obs, transition

            def reset_physics():
                reset_observations, _ = env.reset()
                return reset_observations

            def after_restore(restored_observations):
                observer.check_observations(restored_observations)

            def before_iteration(iteration):
                nonlocal actor_before, world_before
                if logger.enabled:
                    torch.cuda.reset_peak_memory_stats(c.machine.device)
                env.set_training_iteration(iteration)
                actor_before, world_before = learner.actor_updates, learner.world_updates

            def on_transition(metrics):
                logger.updates(metrics)

            def on_update(metrics):
                logger.updates(metrics)

            def on_iteration(iteration, vector_steps, metrics, interval_s):
                timing = dict(
                    interval_s=interval_s,
                    training_wall_time_s=time.perf_counter() - training_started,
                    real_transitions_per_s=(
                        c.train.steps_per_env * c.train.num_envs / max(interval_s, 1e-9)),
                    actor_updates_per_s=(
                        (learner.actor_updates - actor_before) / max(interval_s, 1e-9)),
                )
                if learner.world is not None:
                    model = c.algorithm.model
                    timing.update(
                        world_updates_per_s=(learner.world_updates - world_before) / max(interval_s, 1e-9),
                        model_fit_transitions_per_real_transition=(
                            (learner.world_updates - world_before) * model.world_batch *
                            model.world_window / (c.train.steps_per_env * c.train.num_envs)),
                        imagined_transitions_per_real_transition=(
                            (learner.actor_updates - actor_before) * model.imagination_batch *
                            model.imagination_horizon / (c.train.steps_per_env * c.train.num_envs)),
                    )
                logger.emit(
                    env, learner, observer, iteration=iteration,
                    vector_steps=vector_steps, timing=timing)
                return dict(
                    max_actor_parity_error=observer.max_actor_error,
                    max_critic_parity_error=observer.max_critic_error,
                    max_reward_parity_error=observer.max_reward_error,
                    max_foot_fk_error_m=observer.max_foot_position_error,
                    logged_metrics=logger.last_metrics,
                )

            try:
                run_lifecycle(
                    experiment, output, composition, observations, policy, digest,
                    collect_transition, reset_physics,
                    capability_identity=capability_identity,
                    callbacks={
                        "after_restore": after_restore,
                        "before_iteration": before_iteration,
                        "on_transition": on_transition,
                        "on_update": on_update,
                        "on_iteration": on_iteration,
                    },
                )
            finally:
                if writer is not None:
                    writer.close()
            return 0
        except Exception as exc:
            write_json(output / "training_error.json", dict(error=str(exc)))
            raise
        finally:
            try:
                if env is not None:
                    env.close()
            finally:
                if app is not None:
                    app.close()


def create_trainer(experiment, options=None):
    return MimicTrainer(experiment, options)
