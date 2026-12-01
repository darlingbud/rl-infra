"""Build the MuJoCo Warp composition and delegate to the shared Go2 lifecycle."""
from datetime import datetime, timezone
import json
from pathlib import Path
import random

import numpy as np


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def train(experiment, args, preflight_result):
    import torch

    from rl_infra.environment.robot.state import RobotState
    from rl_infra.environment.robot.robot_asset import contained
    from rl_infra.learning.action.residual import history_value
    from rl_infra.learning.preflight import contract_digest
    from rl_infra.learning.runtime.composition import (
        compose_training,
        training_capability_identity,
    )
    from rl_infra.learning.runtime.go2.checkpoint_contract import (
        RESUME_PHYSICS_SEMANTICS,
        TASK_SEMANTICS_VERSION,
    )
    from rl_infra.learning.runtime.go2.lifecycle import run_lifecycle
    from rl_infra.policy.contract import interface

    c, paths = experiment.config, experiment.paths()
    motion, robot_asset, policy, _ = preflight_result
    if not torch.cuda.is_available():
        raise RuntimeError("MuJoCo Warp Go2 requires a usable CUDA device")

    run_name = args.run_name or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    if not run_name or run_name in (".", "..") or "/" in run_name or "\\" in run_name:
        raise ValueError("--run-name must be one directory name")
    output = experiment.snapshot(Path(paths["machine.runs_dir"]) / c.name / run_name)
    backend = None
    logger = None
    try:
        random.seed(c.train.seed)
        np.random.seed(c.train.seed)
        torch.manual_seed(c.train.seed)
        composition = compose_training(
            c, asset_path=paths["sim.robot.mjcf_manifest"], motion=motion,
            output_dir=output, robot_asset=robot_asset,
            kinematics_urdf=contained(
                Path(paths["sim.robot.models.isaaclab.asset_manifest"]).parent,
                robot_asset["entrypoint"],
            ))
        backend, learner = composition.backend, composition.learner
        topology = {
            "link_names": backend.link_names,
            "shape_count": len(backend.collision_geom_ids),
            "shape_order": "MuJoCo collision geom id",
        }
        policy.update(interface(c, motion.arrays["joint_names"].tolist(), topology))
        digest = contract_digest(c, policy)
        capability_identity = training_capability_identity(c)
        _write_json(output / "policy_interface.json", policy)
        observations = composition.observations
        _write_json(output / "runtime_contract.json", {
            "runtime": c.runtime,
            "algorithm": c.algorithm.name,
            "backend": c.sim.backend,
            "contract_sha256": digest,
            "task_semantics_version": TASK_SEMANTICS_VERSION,
            "capability_identity": capability_identity,
            "actor_dimension": observations["policy"].shape[-1],
            "critic_dimension": observations["critic"].shape[-1],
            "policy_input": policy["policy_input"],
            "state_dimension": backend.state_dim,
            "context_dimension": backend.context_dim,
            "state_fields": RobotState.field_widths(backend.n),
            "precision": "fp32",
            "state_coordinates": {
                "root_position": "world link-origin metres",
                "root_orientation": "wxyz local-to-world",
                "linear_velocity": "world at base-link origin, m/s",
                "angular_velocity": "world, rad/s",
                "joint_order": list(c.robot.joint_names),
                "contact_forces": "world-frame cfrc_ext force components",
            },
            "action_application": "shared residual action_target -> native MuJoCo IdealPD target",
            "reset": "shared RSI reference state; raw and executed action history zeroed",
            "randomization": (
                "per-item capability preflight; selected physical samples are applied, "
                "and actor-only Gaussian observation noise is shared by real and "
                "predicted observations"
            ),
            "resume_physics_semantics": RESUME_PHYSICS_SEMANTICS,
        })

        from rl_infra.learning.runtime.go2.logging import TransitionLogger
        logger = TransitionLogger(c, output, sampler=backend.adaptive_sampler)

        def collect_transition(obs, active_learner):
            state0 = backend.capture()
            clock = backend.clock()
            previous = history_value(backend.raw, c.action).clone()
            tracking0 = backend.tracking_rewards.clone()
            context = backend.context_tensor().clone()
            history = backend.observation_history_snapshot()
            policy_observations = active_learner.policy_observation(
                obs, state0, clock, backend, previous_action=previous)
            actor, critic = (
                policy_observations["policy"].clone(),
                policy_observations["critic"].clone(),
            )
            action, logp = active_learner.act(actor)
            next_obs, reward, terminated, truncated, extras = backend.step(action)
            transition = {
                "s0": state0,
                "s1": extras["state"],
                "clock": clock,
                "previous": previous,
                "tracking0": tracking0,
                "context": context,
                "actor": actor,
                "critic": critic,
                "action": action,
                "logp": logp,
                "reward": reward,
                "next_critic": extras["next_critic"],
                "terminated": terminated,
                "truncated": truncated,
                "ended": extras["ended"],
                "public_metrics": extras["public_metrics"],
            }
            if history is not None:
                transition.update({f"{group}_history": value for group, value in history.items()})
            logger.transition(transition, components=extras["components"])
            return next_obs, transition

        run_lifecycle(
            experiment, output, composition, observations, policy, digest,
            collect_transition, backend.reset,
            capability_identity=capability_identity,
            callbacks={"on_transition": logger.logger.updates,
                       "on_update": logger.logger.updates, "on_iteration": logger.emit},
        )
        return 0
    except Exception as error:
        _write_json(output / "training_error.json", {"error": str(error)})
        raise
    finally:
        if logger is not None:
            logger.close()
        if backend is not None:
            backend.close()
