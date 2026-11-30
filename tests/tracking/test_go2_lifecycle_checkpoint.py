"""Shared Go2 lifecycle checkpoint semantics at its public training seam."""
from types import SimpleNamespace
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest
import torch
from omegaconf import OmegaConf

from rl_infra.learning.runtime.go2.checkpoint_contract import (
    CHECKPOINT_FORMAT,
    RESUME_PHYSICS_SEMANTICS,
    TASK_SEMANTICS_VERSION,
)
from rl_infra.learning.runtime.go2.lifecycle import run_lifecycle


class _Learner:
    def __init__(self):
        self.actor = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            self.actor.weight.fill_(0.25)
        self.actor_updates = 0
        self.critic_updates = 0
        self.world_updates = 0
        self.real_vector_steps = 0

    def training_state(self):
        return {
            "actor": self.actor.state_dict(),
            "actor_updates": self.actor_updates,
            "real_vector_steps": self.real_vector_steps,
        }

    def restore(self, state):
        self.actor.load_state_dict(state["actor"])
        self.actor_updates = state["actor_updates"]
        self.real_vector_steps = state["real_vector_steps"]

    def observe_real_transition(self, transition, vector_steps):
        self.real_vector_steps = vector_steps
        return {}

    def finish_iteration(self):
        self.actor_updates += 1
        with torch.no_grad():
            self.actor.weight.add_(0.01)
        return {}


class _Backend:
    adaptive_sampler = None

    def checkpoint_randomization_state(self):
        return {
            "format": "test-schedule-v1",
            "resume_policy": "fresh_episode_reset",
        }

    def restore_randomization_state(self, state):
        assert state["resume_policy"] == "fresh_episode_reset"


def _experiment(checkpoint, *, resume_mode, iterations):
    config = OmegaConf.create({
        "runtime": "go2_shared",
        "algorithm": {"name": "mimic_ppo"},
        "sim": {"backend": "isaaclab"},
        "tracking": {"semantics": "go2_reference_tracking_v1"},
        "machine": {"device": "cpu"},
        "train": {
            "resume_mode": resume_mode,
            "num_envs": 2,
            "iterations": iterations,
            "steps_per_env": 1,
            "save_interval": 1,
            "keep_last_checkpoints": 2,
        },
    })
    return SimpleNamespace(
        config=config,
        paths=lambda: {"train.checkpoint": str(checkpoint)},
    )


def _observations():
    return {
        "policy": torch.ones(2, 1),
        "critic": torch.ones(2, 1),
    }


def _run(experiment, output, learner, *, capability_identity, reset):
    composition = SimpleNamespace(
        backend=_Backend(),
        learner=learner,
    )
    return run_lifecycle(
        experiment, output, composition, _observations(),
        {"policy_input": {"structure": "flat"}}, "contract-sha",
        lambda observations, active: (
            observations,
            {"reward": torch.ones(2)},
        ),
        reset,
        capability_identity=capability_identity,
    )


def test_full_restore_continues_learning_and_counters_from_a_fresh_episode(tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    checkpoint_path = output / "checkpoint_1.pt"
    initial = _Learner()
    _run(
        _experiment(checkpoint_path, resume_mode="none", iterations=1),
        output, initial, capability_identity="capability-sha", reset=_observations,
    )
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    assert saved["format"] == CHECKPOINT_FORMAT
    assert saved["task_semantics_version"] == TASK_SEMANTICS_VERSION
    assert saved["capability_identity"] == "capability-sha"
    assert saved["resume_physics_semantics"] == RESUME_PHYSICS_SEMANTICS
    assert saved["vector_steps"] == 1
    assert saved["real_transitions"] == 2

    marker = tmp_path / "fresh-reset.txt"
    script = textwrap.dedent(f"""
        from pathlib import Path
        from tests.tracking.test_go2_lifecycle_checkpoint import (
            _Learner, _experiment, _observations, _run,
        )
        output = Path({str(output)!r})
        checkpoint = output / "checkpoint_1.pt"
        learner = _Learner()
        def reset():
            Path({str(marker)!r}).write_text("fresh")
            return _observations()
        _run(
            _experiment(checkpoint, resume_mode="full", iterations=2),
            output, learner, capability_identity="capability-sha", reset=reset,
        )
    """)
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        cwd=Path(__file__).resolve().parents[2],
        env=environment,
        capture_output=True,
        text=True,
    )

    assert marker.read_text() == "fresh"
    second = torch.load(output / "checkpoint_2.pt", map_location="cpu", weights_only=False)
    assert second["learner"]["actor_updates"] == 2
    assert second["learner"]["real_vector_steps"] == 2
    assert second["learner"]["actor"]["weight"].item() == pytest.approx(
        initial.actor.weight.item() + 0.01)
    assert second["vector_steps"] == 2
    assert second["real_transitions"] == 4


@pytest.mark.parametrize(
    ("checkpoint_format", "task_semantics", "message"),
    [
        ("go2-shared-v1", TASK_SEMANTICS_VERSION, "Legacy Go2 v1"),
        (CHECKPOINT_FORMAT, "old-task-semantics", "task semantics version"),
        (CHECKPOINT_FORMAT, TASK_SEMANTICS_VERSION, "capability identity mismatch"),
    ],
)
def test_full_restore_rejects_legacy_or_different_capability_identity(
    tmp_path, checkpoint_format, task_semantics, message,
):
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({
        "format": checkpoint_format,
        "resolved_config": {},
        "task_semantics_version": task_semantics,
        "resume_physics_semantics": RESUME_PHYSICS_SEMANTICS,
        "capability_identity": "other",
    }, checkpoint)
    experiment = _experiment(checkpoint, resume_mode="full", iterations=2)

    with pytest.raises(ValueError, match=message):
        _run(
            experiment, tmp_path, _Learner(),
            capability_identity="current", reset=_observations,
        )


def test_resume_preflight_rejects_incompatible_semantics_before_backend_start(tmp_path):
    import json

    from rl_infra.learning.preflight import check_resume_files
    from rl_infra.learning.runtime.composition import training_capability_identity
    from omegaconf import OmegaConf
    from tests.support.go2 import config as go2_config

    experiment = go2_config().config
    OmegaConf.set_readonly(experiment, False)
    experiment.train.resume_mode = "full"
    checkpoint = tmp_path / "checkpoint_1.pt"
    checkpoint.write_bytes(b"checkpoint")
    runtime_contract = {
        "task_semantics_version": TASK_SEMANTICS_VERSION,
        "capability_identity": training_capability_identity(experiment),
    }
    (tmp_path / "runtime_contract.json").write_text(json.dumps(runtime_contract))
    check_resume_files(experiment, checkpoint)

    runtime_contract["task_semantics_version"] = "legacy"
    (tmp_path / "runtime_contract.json").write_text(json.dumps(runtime_contract))
    with pytest.raises(ValueError, match="task-semantics version"):
        check_resume_files(experiment, checkpoint)

    runtime_contract.update(
        task_semantics_version=TASK_SEMANTICS_VERSION,
        capability_identity="different",
    )
    (tmp_path / "runtime_contract.json").write_text(json.dumps(runtime_contract))
    with pytest.raises(ValueError, match="capability identity mismatch"):
        check_resume_files(experiment, checkpoint)
