from types import SimpleNamespace

import pytest
import torch


def _config(static=(0.2, 0.8), dynamic=(0.2, 0.8), restitution=(0.0, 0.0)):
    return SimpleNamespace(
        enabled=True,
        dynamics=SimpleNamespace(
            static_friction=list(static),
            dynamic_friction=list(dynamic),
            restitution=list(restitution),
        ),
    )


def test_material_palette_uses_common_equal_friction_and_shape_bucket_semantics():
    from rl_infra.learning.dr.material import (
        sample_material_assignments,
        sample_material_palette,
    )

    palette = sample_material_palette(
        _config(),
        generator=torch.Generator(device="cpu").manual_seed(123),
    )

    assert palette.shape == (64, 3)
    torch.testing.assert_close(palette[:, 0], palette[:, 1], rtol=0, atol=0)
    torch.testing.assert_close(palette[:, 2], torch.zeros(64), rtol=0, atol=0)
    assert palette[0, 0].item() == pytest.approx(0.377, abs=0.001)

    assignments = sample_material_assignments(
        palette, count=3, shape_count=5,
        generator=torch.Generator(device="cpu").manual_seed(456),
    )
    assert assignments.shape == (3, 5, 3)
    for material in assignments.reshape(-1, 3):
        assert bool(torch.eq(palette, material).all(dim=1).any())


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("average", 0.65),
        ("min", 0.5),
        ("multiply", 0.4),
        ("max", 0.8),
    ],
)
def test_mujoco_sliding_mapping_matches_physx_material_pair_rule(mode, expected):
    from rl_infra.learning.dr.material import map_physx_friction_to_mujoco_sliding

    mapped = map_physx_friction_to_mujoco_sliding(
        torch.tensor([0.8]), physx_ground_friction=0.5,
        robot_combine_mode=mode,
    )

    assert mapped.item() == pytest.approx(expected)


def test_warp_preflight_accepts_equal_static_dynamic_friction_and_zero_restitution():
    from rl_infra.config.experiment import compose_experiment
    from rl_infra.learning.runtime.composition import preflight_training

    experiment = compose_experiment(".", [
        "experiment=ppo_go2_shared_warp",
        "randomization.enabled=true",
        "randomization.dynamics.static_friction=[0.2,0.8]",
        "randomization.dynamics.dynamic_friction=[0.2,0.8]",
        "randomization.dynamics.restitution=[0,0]",
        "randomization.external_disturbance.vxy_m_s=0",
        "randomization.foot_force.enabled=false",
        "randomization.observation_noise.enabled=false",
        "sim.self_collisions=false",
    ])

    plan = preflight_training(experiment.config)

    assert plan.backend.name == "mujoco_warp"


@pytest.mark.parametrize(
    ("static", "dynamic", "restitution", "reason"),
    [
        ((0.2, 0.8), (0.3, 0.9), (0.0, 0.0), "independent static and dynamic"),
        ((0.2, 0.8), (0.2, 0.8), (0.0, 0.2), "restitution"),
    ],
)
def test_warp_preflight_rejects_material_semantics_it_cannot_represent(
    static, dynamic, restitution, reason,
):
    from rl_infra.config.experiment import ConfigurationError, compose_experiment

    with pytest.raises(ConfigurationError, match=reason):
        compose_experiment(".", [
            "experiment=ppo_go2_shared_warp",
            "randomization.enabled=true",
            f"randomization.dynamics.static_friction=[{static[0]},{static[1]}]",
            f"randomization.dynamics.dynamic_friction=[{dynamic[0]},{dynamic[1]}]",
            f"randomization.dynamics.restitution=[{restitution[0]},{restitution[1]}]",
            "randomization.external_disturbance.vxy_m_s=0",
            "randomization.foot_force.enabled=false",
            "randomization.observation_noise.enabled=false",
        ])


def test_warp_preflight_rejects_uncalibrated_material_self_contacts():
    from rl_infra.config.experiment import ConfigurationError, compose_experiment

    with pytest.raises(ConfigurationError, match="self-collision material"):
        compose_experiment(".", [
            "experiment=ppo_go2_shared_warp",
            "randomization.enabled=true",
            "randomization.dynamics.static_friction=[0.6,1.0]",
            "randomization.dynamics.dynamic_friction=[0.6,1.0]",
            "randomization.dynamics.restitution=[0,0]",
            "randomization.external_disturbance.vxy_m_s=0",
            "randomization.foot_force.enabled=false",
            "randomization.observation_noise.enabled=false",
            "sim.self_collisions=true",
        ])
