"""Reject incompatible resumes before launching the simulator."""

from pathlib import Path

import pytest
import torch

from rl_infra.config.experiment import compose_experiment
from rl_infra.learning.algorithm.multi_turn_runtime import validate_checkpoint
from rl_infra.learning.amp.discriminator import AMPDiscriminator

ROOT = Path(__file__).resolve().parents[2]


def resume_config(path):
    return compose_experiment(
        ROOT, ['experiment=amp_multi_turn', 'train.resume_mode=full', f'train.checkpoint={path}']
    ).config


def test_native_checkpoint_is_rejected_before_simulation(tmp_path):
    path = tmp_path / 'native.pt'
    torch.save({'model_state_dict': {}, 'optimizer_state_dict': {}, 'iter': 0}, path)
    with pytest.raises(ValueError, match='RSL-RL 3 runs are incompatible'):
        validate_checkpoint(resume_config(path), path)


def test_full_resume_cannot_silently_reset_the_discriminator(tmp_path):
    path = tmp_path / 'different-disc.pt'
    torch.save(
        {
            'actor_state_dict': {},
            'critic_state_dict': {},
            'optimizer_state_dict': {},
            'disc_state_dict': AMPDiscriminator(490, hidden_dims=[8, 4]).state_dict(),
            'disc_optimizer_state_dict': {},
            'disc_obs_norm_state_dict': {},
            'iter': 20,
        },
        path,
    )
    with pytest.raises(ValueError, match='same discriminator layout'):
        validate_checkpoint(resume_config(path), path)
