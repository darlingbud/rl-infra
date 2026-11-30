from types import SimpleNamespace

import torch

from rl_infra.learning.dr.physical import sample_physical_parameters


def _config(*, enabled=True):
    return SimpleNamespace(
        enabled=enabled,
        dynamics=SimpleNamespace(mass_scale=[0.9, 1.1]),
        base_com_offset=SimpleNamespace(
            x=[-0.02, 0.02], y=[0.0, 0.0], z=[0.0, 0.0]),
        actuator=SimpleNamespace(
            stiffness_scale=[0.8, 1.2], damping_scale=[0.7, 1.3]),
    )


def test_shared_reset_sample_uses_nominal_relative_scales_and_meter_offsets():
    sample = sample_physical_parameters(
        _config(), 2, body_names=("base", "hip", "foot"),
        joint_count=4, device="cpu",
        generator=torch.Generator().manual_seed(7),
    )

    assert sample.body_names == ("base", "hip", "foot")
    assert sample.mass_scale.shape == (2, 3)
    assert sample.stiffness_scale.shape == (2, 4)
    assert sample.damping_scale.shape == (2, 4)
    assert sample.com_offset_m.shape == (2, 3)
    assert torch.all((sample.mass_scale >= 0.9) & (sample.mass_scale <= 1.1))
    assert torch.all((sample.stiffness_scale >= 0.8) & (sample.stiffness_scale <= 1.2))
    assert torch.all((sample.damping_scale >= 0.7) & (sample.damping_scale <= 1.3))
    assert torch.all(sample.com_offset_m[:, 0].abs() <= 0.02)
    torch.testing.assert_close(sample.com_offset_m[:, 1:], torch.zeros(2, 2))


def test_disabled_shared_reset_sampling_returns_without_advancing_rng():
    generator = torch.Generator().manual_seed(17)
    before = generator.get_state()

    sample = sample_physical_parameters(
        _config(enabled=False), 2, body_names=("base", "hip", "foot"),
        joint_count=4,
        device="cpu", generator=generator,
    )

    assert sample is None
    assert torch.equal(generator.get_state(), before)
