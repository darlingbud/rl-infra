"""Backend-neutral Go2 learner lifecycle: restore, update, checkpoint, export."""
import json
import os
import random
import time
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from rl_infra.learning.runtime.go2.checkpoint_contract import (
    CHECKPOINT_FORMAT,
    RESUME_PHYSICS_SEMANTICS,
    TASK_SEMANTICS_VERSION,
)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def run_lifecycle(experiment, output, composition, observations, policy, digest,
                  collect_transition, reset, *, capability_identity, callbacks=None):
    """Run one composed backend/learner pair through a common update lifecycle.

    Backend-specific physics and observation capture stay in ``collect_transition``;
    algorithm-specific update boundaries are owned by Learner. The same checkpoint,
    restore, iteration, and export path therefore serves every registered pairing.
    Optional callbacks only expose diagnostics and simulator iteration hooks.
    """
    import torch

    c = experiment.config
    output = Path(output)
    callbacks = callbacks or {}
    backend, learner = composition.backend, composition.learner
    sampler = getattr(backend, "adaptive_sampler", None)
    completed = vector_steps = 0

    if c.train.resume_mode == "full":
        saved = torch.load(
            experiment.paths()["train.checkpoint"],
            map_location=c.machine.device,
            weights_only=False,
        )
        if saved.get("format") == "go2-shared-v1":
            raise ValueError(
                "Legacy Go2 v1 checkpoints have no task-semantics/capability identity "
                "and cannot be resumed safely; start a new run (no implicit migration)."
            )
        if saved.get("format") != CHECKPOINT_FORMAT:
            saved_config = saved.get("resolved_config", {})
            if (saved.get("runtime") == "tracking_shared"
                    and saved_config.get("robot", {}).get("name") == "go2_12dof_reference"):
                raise ValueError(
                    "Legacy Go2 tracking_shared checkpoints use the incompatible two-input "
                    "history/goal policy and cannot be resumed by go2_shared. Start a new "
                    "go2_shared run with the desired observation terms and temporal windows."
                )
            raise ValueError("Unsupported Go2 checkpoint format")
        if saved.get("task_semantics_version") != TASK_SEMANTICS_VERSION:
            raise ValueError("Checkpoint task semantics version is incompatible")
        if saved.get("resume_physics_semantics") != RESUME_PHYSICS_SEMANTICS:
            raise ValueError("Checkpoint fresh-episode restore semantics are incompatible")
        if saved.get("capability_identity") != capability_identity:
            raise ValueError("Checkpoint task/backend capability identity mismatch")
        if saved.get("runtime") != c.runtime or saved.get("contract_sha256") != digest:
            raise ValueError("Checkpoint task/learning/backend contract mismatch")
        if saved.get("num_envs") != c.train.num_envs:
            raise ValueError("Full restore requires unchanged num_envs")
        iteration = saved.get("iteration")
        vector_steps = saved.get("vector_steps")
        if (type(iteration) is not int or iteration < 0
                or type(vector_steps) is not int or vector_steps < 0):
            raise ValueError("Checkpoint iteration/vector-step counters are invalid")
        if saved.get("real_transitions") != vector_steps * c.train.num_envs:
            raise ValueError("Checkpoint real-transition counter is inconsistent")
        learner.restore(saved["learner"])
        if sampler is not None:
            sampler_state = saved.get("sampler")
            if sampler_state is None:
                raise ValueError("Checkpoint is missing the adaptive reset sampler")
            sampler.load_state_dict(sampler_state)
        elif saved.get("sampler") is not None:
            raise ValueError("Checkpoint requires an unavailable adaptive reset sampler")
        completed = iteration
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"].cpu())
        if torch.cuda.is_available() and saved.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([value.cpu() for value in saved["cuda_rng"]])
        restore_randomization = getattr(backend, "restore_randomization_state", None)
        randomization_state = saved.get("randomization_schedule")
        if callable(restore_randomization):
            if randomization_state is None:
                raise ValueError("Checkpoint is missing randomization schedule semantics")
            restore_randomization(randomization_state)
        elif randomization_state is not None:
            raise ValueError("Checkpoint requires an unavailable randomization scheduler")
        observations = reset()
        callback = callbacks.get("after_restore")
        if callback is not None:
            callback(observations)

    if completed >= c.train.iterations:
        raise ValueError("Total iteration budget is already exhausted")

    last_checkpoint = None
    metrics = {}
    started = time.perf_counter()
    for iteration in range(completed, c.train.iterations):
        iteration_started = time.perf_counter()
        metrics = {}
        callback = callbacks.get("before_iteration")
        if callback is not None:
            callback(iteration)
        for _ in range(c.train.steps_per_env):
            observations, transition = collect_transition(observations, learner)
            vector_steps += 1
            transition_metrics = learner.observe_real_transition(transition, vector_steps)
            if transition_metrics:
                metrics = transition_metrics
            callback = callbacks.get("on_transition")
            if callback is not None and transition_metrics:
                callback(transition_metrics)

        update_metrics = learner.finish_iteration()
        if update_metrics:
            metrics = update_metrics
            callback = callbacks.get("on_update")
            if callback is not None:
                callback(update_metrics)
        callback = callbacks.get("on_iteration")
        extra = callback(iteration + 1, vector_steps, metrics, time.perf_counter() - iteration_started) \
            if callback is not None else {}

        iteration_number = iteration + 1
        if iteration_number % c.train.save_interval == 0 or iteration_number == c.train.iterations:
            last_checkpoint = output / f"checkpoint_{iteration_number}.pt"
            temporary = output / "checkpoint.tmp"
            checkpoint_randomization = getattr(
                backend, "checkpoint_randomization_state", None)
            torch.save({
                "format": CHECKPOINT_FORMAT,
                "runtime": c.runtime,
                "contract_sha256": digest,
                "task_semantics_version": TASK_SEMANTICS_VERSION,
                "capability_identity": capability_identity,
                "resume_physics_semantics": RESUME_PHYSICS_SEMANTICS,
                "num_envs": c.train.num_envs,
                "resolved_config": OmegaConf.to_container(c, resolve=True),
                "policy_interface": policy,
                "state_semantics": "world_link_origin_wxyz_standard_joints_v1",
                "tracking_semantics": c.tracking.semantics,
                "sampler": None if sampler is None else sampler.state_dict(),
                "iteration": iteration_number,
                "vector_steps": vector_steps,
                "real_transitions": vector_steps * c.train.num_envs,
                "learner": learner.training_state(),
                "randomization_schedule": (
                    checkpoint_randomization()
                    if callable(checkpoint_randomization) else None
                ),
                "python_rng": random.getstate(),
                "numpy_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            }, temporary)
            os.replace(temporary, last_checkpoint)
            keep = c.train.keep_last_checkpoints
            checkpoints = sorted(
                output.glob("checkpoint_*.pt"),
                key=lambda path: int(path.stem.split("_")[-1]),
            )
            for old in checkpoints[:-keep]:
                old.unlink()

    actor = learner.actor.eval()
    with torch.no_grad():
        exported = torch.jit.trace(actor, observations["policy"][:1])
        exported.save(str(output / "actor.pt"))
        reloaded = torch.jit.load(
            str(output / "actor.pt"), map_location=c.machine.device).eval()
        samples = (
            observations["policy"],
            torch.zeros(2, observations["policy"].shape[-1], device=observations["policy"].device),
        )
        export_error = max(
            float((reloaded(sample) - actor(sample)).abs().max()) for sample in samples)
    if export_error > 1e-6:
        raise RuntimeError(f"Exported actor reload parity failed: {export_error}")

    result = {
        "status": "completed",
        "runtime": c.runtime,
        "algorithm": c.algorithm.name,
        "backend": c.sim.backend,
        "completed_iterations": c.train.iterations,
        "real_vector_steps": vector_steps,
        "real_transitions": vector_steps * c.train.num_envs,
        "world_updates": learner.world_updates,
        "actor_updates": learner.actor_updates,
        "critic_updates": learner.critic_updates,
        "checkpoint": None if last_checkpoint is None else str(last_checkpoint),
        "actor_export": "actor.pt",
        "actor_dimension": observations["policy"].shape[-1],
        "critic_dimension": observations["critic"].shape[-1],
        "policy_input_structure": policy["policy_input"]["structure"],
        "max_export_reload_error": export_error,
        "metrics": metrics,
        "wall_time_s": time.perf_counter() - started,
    }
    if extra:
        result.update(extra)
    write_json(output / "training_result.json", result)
    return observations, result
