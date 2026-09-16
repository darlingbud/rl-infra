from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from sim2real.config.runtime import compose_experiment, ConfigurationError
from sim2real.tasks.foot_force import FootForcePulses
from sim2real.backends.isaaclab.domain_randomization import DomainRandomization

ROOT = Path(__file__).resolve().parents[2]


def config(*overrides):
    return compose_experiment(ROOT, list(overrides)).config


def test_current_noise_push_and_force_contract():
    c = config().randomization
    assert c.enabled and c.foot_force.enabled
    assert c.external_disturbance.vxy_m_s == .5
    assert c.external_disturbance.operation == 'add_velocity'
    assert c.observation_noise.std.joint_vel == .25
    assert c.capability.initial_level == 0
    assert c.capability.step_size == .05
    assert 'delay_seconds' not in c.actuator
    # Total disable is sufficient; a configured foot feature must not reject it.
    disabled = config('randomization.enabled=false').randomization
    assert not disabled.enabled and disabled.foot_force.enabled


def test_pulses_scaling_duration_and_partial_reset():
    p = FootForcePulses(config().randomization.foot_force, 64, 'cpu', .02)
    assert torch.all((p.wait >= 5) & (p.wait <= 10))
    p.wait.zero_()
    assert len(p.step(.2)) == 64
    norm = p.force.norm(dim=-1)
    assert torch.all((norm > 0).sum(-1) == 1)
    assert norm.max() <= 4
    saved = p.force.clone()
    for _ in range(4):
        p.step(.2)
        torch.testing.assert_close(p.force, saved)
    p.reset(torch.tensor([0]))
    assert not p.force[0].any()
    torch.testing.assert_close(p.force[1:], saved[1:])
    p.step(.2)
    assert not p.force.any()
    p.wait.zero_()
    p.step(1.)
    p.step(0.)
    assert not p.force.any()
    assert not p.steps.any()


def test_wrench_full_batch_world_frame():
    p = FootForcePulses(config().randomization.foot_force, 3, 'cpu', .02)
    p.wait.zero_()
    p.step(1.)
    p.reset(torch.tensor([0]))
    calls = []
    dr = DomainRandomization.__new__(DomainRandomization)
    dr.pulses, dr.foot_ids = p, [2, 4, 6, 8]
    dr.force_torque = torch.zeros_like(p.force)
    dr.robot = SimpleNamespace(set_external_force_and_torque=lambda **kw: calls.append(kw))
    dr._write_force()
    assert calls[0]['is_global'] is True
    assert calls[0]['forces'].shape == (3, 4, 3)
    assert calls[0]['forces'][1:].any()
    assert not calls[0]['torques'].any()


@pytest.mark.parametrize('override', [
    'randomization.foot_force.duration_s=-0.001',
    'randomization.foot_force.magnitude_n=[-1,20]',
    'randomization.foot_force.interval_s=[0,1]',
])
def test_invalid_force_config(override):
    with pytest.raises(ConfigurationError):
        config(override)
