from types import SimpleNamespace

import torch
import pytest

from rl_infra.learning.dr.disturbance import DisturbanceSchedule


def _config():
    return SimpleNamespace(
        enabled=True,
        external_disturbance=SimpleNamespace(
            vxy_m_s=0.5, interval_s=[1.0, 1.0]),
        foot_force=SimpleNamespace(
            enabled=True, magnitude_n=[10.0, 10.0],
            duration_s=0.2, interval_s=[1.0, 1.0]),
        base_torque=SimpleNamespace(
            enabled=True, magnitude_nm=[2.0, 2.0],
            duration_s=0.2, interval_s=[1.0, 1.0]),
    )


def test_one_schedule_samples_three_si_disturbances_and_expires_pulses():
    schedule = DisturbanceSchedule(
        _config(), count=2, device="cpu", dt=0.1,
        generator=torch.Generator().manual_seed(31),
    )
    schedule.reset(torch.tensor([0, 1]))

    for _ in range(9):
        sample = schedule.step()
        torch.testing.assert_close(sample.velocity_delta_xy_w, torch.zeros(2, 2))
        torch.testing.assert_close(sample.foot_force_w, torch.zeros(2, 4, 3))
        torch.testing.assert_close(sample.base_torque_w, torch.zeros(2, 3))

    first = schedule.step()
    torch.testing.assert_close(
        first.velocity_delta_xy_w.norm(dim=-1),
        torch.full((2,), 0.5),
    )
    torch.testing.assert_close(
        first.foot_force_w.norm(dim=-1).sum(-1),
        torch.full((2,), 10.0),
    )
    torch.testing.assert_close(
        first.base_torque_w.norm(dim=-1),
        torch.full((2,), 2.0),
    )

    second = schedule.step()
    torch.testing.assert_close(second.velocity_delta_xy_w, torch.zeros(2, 2))
    torch.testing.assert_close(second.foot_force_w, first.foot_force_w)
    torch.testing.assert_close(second.base_torque_w, first.base_torque_w)

    third = schedule.step()
    torch.testing.assert_close(third.foot_force_w, torch.zeros(2, 4, 3))
    torch.testing.assert_close(third.base_torque_w, torch.zeros(2, 3))


def test_reset_clears_only_selected_environments_and_restarts_their_schedules():
    schedule = DisturbanceSchedule(
        _config(), count=2, device="cpu", dt=0.1,
        generator=torch.Generator().manual_seed(31),
    )
    schedule.reset(torch.tensor([0, 1]))
    for _ in range(10):
        active = schedule.step()

    schedule.reset(torch.tensor([0]))
    sample = schedule.step()

    torch.testing.assert_close(sample.foot_force_w[0], torch.zeros(4, 3))
    torch.testing.assert_close(sample.base_torque_w[0], torch.zeros(3))
    torch.testing.assert_close(sample.foot_force_w[1], active.foot_force_w[1])
    torch.testing.assert_close(sample.base_torque_w[1], active.base_torque_w[1])


def test_equal_rng_states_produce_equal_samples_and_schedule_sequences():
    schedules = [
        DisturbanceSchedule(
            _config(), count=2, device="cpu", dt=0.1,
            generator=torch.Generator().manual_seed(71),
        )
        for _ in range(2)
    ]
    ids = torch.tensor([0, 1])
    for schedule in schedules:
        schedule.reset(ids)

    for _ in range(25):
        left, right = (schedule.step() for schedule in schedules)
        torch.testing.assert_close(
            left.velocity_delta_xy_w, right.velocity_delta_xy_w)
        torch.testing.assert_close(left.foot_force_w, right.foot_force_w)
        torch.testing.assert_close(left.base_torque_w, right.base_torque_w)


def test_checkpoint_keeps_schedule_identity_but_starts_a_fresh_episode():
    original = DisturbanceSchedule(
        _config(), count=2, device="cpu", dt=0.1,
        generator=torch.Generator().manual_seed(71),
    )
    original.reset(torch.tensor([0, 1]))
    for _ in range(11):
        original.step()
    assert bool(original.foot_steps.any())
    saved = original.state_dict()

    restored = DisturbanceSchedule(
        _config(), count=2, device="cpu", dt=0.1,
        generator=torch.Generator().manual_seed(9),
    )
    restored.load_state_dict(saved)
    assert saved["resume_policy"] == "fresh_episode_reset"
    assert "foot_steps" not in saved

    restored.reset(torch.tensor([0, 1]))
    first = restored.step()
    torch.testing.assert_close(first.foot_force_w, torch.zeros(2, 4, 3))
    torch.testing.assert_close(first.base_torque_w, torch.zeros(2, 3))


def test_checkpoint_rejects_a_different_disturbance_schedule_contract():
    original = DisturbanceSchedule(
        _config(), count=2, device="cpu", dt=0.1,
        generator=torch.Generator().manual_seed(71),
    )
    saved = original.state_dict()
    incompatible = DisturbanceSchedule(
        _config(), count=2, device="cpu", dt=0.2,
        generator=torch.Generator().manual_seed(71),
    )

    with pytest.raises(ValueError, match="schedule"):
        incompatible.load_state_dict(saved)
