"""Public behavior checks for shared Mimic task computation."""

import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from rl_infra.task import (
    MimicTask,
    MimicTaskConfig,
    MimicTaskInputs,
    ReferenceState,
    RobotState,
)
from rl_infra.task.mimic import MimicTaskConfig as MimicModuleTaskConfig


def identical_states(batch_size=1):
    """Create distinct robot/reference records with numerically identical values."""
    identity = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(batch_size, 1)
    zeros3 = torch.zeros(batch_size, 3)
    zeros4 = torch.zeros(batch_size, 4, 3)
    zeros_j = torch.zeros(batch_size, 2)
    robot = RobotState(
        base_pos_w=zeros3.clone(),
        base_quat_w=identity.clone(),
        base_lin_vel_w=zeros3.clone(),
        base_ang_vel_w=zeros3.clone(),
        joint_pos=zeros_j.clone(),
        joint_vel=zeros_j.clone(),
        keybody_pos_w=zeros4.clone(),
        base_contact_force_w=zeros3.clone(),
    )
    reference = ReferenceState(
        base_pos_w=zeros3.clone(),
        base_quat_w=identity.clone(),
        base_lin_vel_w=zeros3.clone(),
        base_ang_vel_w=zeros3.clone(),
        joint_pos=zeros_j.clone(),
        joint_vel=zeros_j.clone(),
        keybody_pos_w=zeros4.clone(),
    )
    inputs = MimicTaskInputs(
        raw_action=zeros_j.clone(),
        previous_raw_action=zeros_j.clone(),
        joint_acceleration=zeros_j.clone(),
        nominal_pd_demand=zeros_j.clone(),
        rated_effort=torch.tensor([[10.0, 20.0]]).repeat(batch_size, 1),
        joint_position_lower=torch.full_like(zeros_j, -1.0),
        joint_position_upper=torch.full_like(zeros_j, 1.0),
    )
    return robot, reference, inputs


def test_task_config_import_remains_available_from_task_module():
    assert MimicModuleTaskConfig is MimicTaskConfig


def test_identical_robot_and_reference_get_full_tracking_and_survival_reward():
    robot, reference, inputs = identical_states()

    result = MimicTask().evaluate(robot, reference, inputs)

    torch.testing.assert_close(result.reward, torch.tensor([0.23]))
    torch.testing.assert_close(result.tracking_similarity, torch.tensor([1.0]))
    torch.testing.assert_close(
        result.diagnostics["tracking_error/mean_root_position_error_mm"],
        torch.tensor([0.0]),
    )
    torch.testing.assert_close(
        result.diagnostics["tracking_error/joint_position_rmse_deg"],
        torch.tensor([0.0]),
    )
    assert {
        name.removeprefix("tracking_error/")
        for name in result.diagnostics
        if name.startswith("tracking_error/")
    } == {
        "mean_root_position_error_mm",
        "mean_root_orientation_error_deg",
        "joint_position_rmse_deg",
        "joint_position_mae_deg",
        "joint_velocity_rmse_rad_s",
        "mean_local_tracked_body_error_mm",
        "mean_global_tracked_body_error_mm",
        "root_linear_velocity_error_m_s",
        "root_angular_velocity_error_rad_s",
    }
    for name in (
        "base_position",
        "base_orientation",
        "joint_position",
        "keybody_position",
    ):
        torch.testing.assert_close(result.raw_terms[name], torch.tensor([1.0]))
    torch.testing.assert_close(result.contributions["survival"], torch.tensor([0.02]))
    assert not result.terminated.item()


def test_task_result_exposes_selected_completion_contribution_penalty_and_limit_metrics():
    robot, reference, inputs = identical_states()
    robot.joint_pos[:] = torch.tensor([[0.2, 0.0]])
    inputs.nominal_pd_demand[:] = torch.tensor([[9.0, 20.0]])
    inputs.joint_position_lower[:] = -0.1
    inputs.joint_position_upper[:] = 0.1

    result = MimicTask().evaluate(robot, reference, inputs)

    assert result.diagnostics["tracking/base_position/completion"].tolist() == [1.0]
    assert result.diagnostics["tracking/total/completion"].item() == pytest.approx(
        (9.0 + 1.5 * math.exp(-0.5)) / 10.5
    )
    assert result.diagnostics["reward/base_position/contribution"].tolist() == [
        pytest.approx(0.06)
    ]
    assert result.diagnostics["penalty/joint_torque_limit/raw"].tolist() == [
        pytest.approx(2.0)
    ]
    assert result.diagnostics[
        "penalty/joint_torque_limit/soft_limit_fraction"
    ].tolist() == [0.5]
    assert result.diagnostics[
        "penalty/joint_position_limit/soft_limit_fraction"
    ].tolist() == [0.5]
    assert result.diagnostics["task/failure_free"].tolist() == [1.0]


def test_task_metric_collection_selects_calculated_diagnostics():
    robot, reference, inputs = identical_states()
    config = replace(
        MimicTaskConfig.baseline(), diagnostic_collection=("tracking_completion",)
    )

    result = MimicTask(config).evaluate(robot, reference, inputs)

    assert set(result.diagnostics) == {
        "tracking/base_position/completion",
        "tracking/base_orientation/completion",
        "tracking/joint_position/completion",
        "tracking/keybody_position/completion",
        "tracking/total/completion",
    }


def test_tracking_error_collection_calculates_only_configured_existing_error():
    robot, reference, inputs = identical_states()
    robot = replace(robot, base_ang_vel_w=None, joint_vel=None)
    reference = replace(
        reference, base_lin_vel_w=None, base_ang_vel_w=None, joint_vel=None
    )
    config = replace(
        MimicTaskConfig.baseline(),
        diagnostic_collection=("tracking_errors",),
        tracking_error_names=("mean_root_position_error_mm",),
    )

    result = MimicTask(config).evaluate(robot, reference, inputs)

    assert set(result.diagnostics) == {"tracking_error/mean_root_position_error_mm"}


def test_diagnostic_only_nonfinite_velocity_does_not_change_task_failure_status():
    robot, reference, inputs = identical_states()
    robot.joint_vel[:] = float("nan")

    result = MimicTask().evaluate(robot, reference, inputs)

    assert not result.failures["nonfinite"].item()
    assert torch.isfinite(result.reward).all()
    assert torch.isnan(
        result.diagnostics["tracking_error/joint_velocity_rmse_rad_s"]
    ).all()


def test_root_position_similarity_uses_error_scale_and_preserves_legacy_value():
    robot, reference, inputs = identical_states()
    robot.base_pos_w[:, 0] = 0.025
    robot.keybody_pos_w[:, :, 0] = 0.025

    result = MimicTask().evaluate(robot, reference, inputs)

    position_kernel = math.exp(-1 / 16)
    expected_similarity = (3 * position_kernel + 7.5) / 10.5
    assert result.tracking_terms["base_position"] == pytest.approx(
        [position_kernel], abs=1e-7
    )
    torch.testing.assert_close(
        result.tracking_similarity, torch.tensor([expected_similarity])
    )
    torch.testing.assert_close(
        result.reward, torch.tensor([0.02 * (3 * position_kernel + 8.5)])
    )


def test_joint_rms_keybody_power_mean_and_so3_tracking_use_distinct_errors():
    robot, reference, inputs = identical_states()
    robot.joint_pos[:] = torch.tensor([[0.1, 0.2]])
    robot.base_quat_w[:] = torch.tensor([[math.cos(0.05), 0.0, 0.0, math.sin(0.05)]])
    robot.keybody_pos_w[0, 0, 0] = 0.01

    result = MimicTask().evaluate(robot, reference, inputs)

    assert result.raw_terms["joint_position"].item() == pytest.approx(math.exp(-0.625))
    assert result.raw_terms["base_orientation"].item() == pytest.approx(math.exp(-0.25))
    # One 1 cm foot error among four yields E^2 = sqrt(mean(d_i^4)) = 5e-5.
    assert result.raw_terms["keybody_position"].item() == pytest.approx(
        math.exp(-0.125)
    )


def test_enabled_regularizers_use_raw_action_nominal_torque_and_measured_joint_position():
    robot, reference, inputs = identical_states()
    robot.joint_pos[:] = torch.tensor([[0.2, -0.2]])
    inputs.raw_action[:] = torch.tensor([[3.0, 4.0]])
    inputs.joint_acceleration[:] = torch.tensor([[3.0, 4.0]])
    inputs.nominal_pd_demand[:] = torch.tensor([[10.0, 20.0]])
    inputs.joint_position_lower[:] = -0.1
    inputs.joint_position_upper[:] = 0.1

    result = MimicTask().evaluate(robot, reference, inputs)

    assert set(result.contributions) == {
        "base_position",
        "base_orientation",
        "joint_position",
        "keybody_position",
        "action_smoothness",
        "joint_acceleration",
        "joint_torque_limit",
        "joint_position_limit",
        "survival",
    }
    assert result.contributions["action_smoothness"].item() == pytest.approx(-0.03)
    assert result.contributions["joint_acceleration"].item() == pytest.approx(-1e-6)
    assert result.contributions["joint_torque_limit"].item() == pytest.approx(-0.006)
    assert result.contributions["joint_position_limit"].item() == pytest.approx(-0.004)
    assert result.reward.item() == pytest.approx(
        0.02 * (9 + 1.5 * math.exp(-1) + 1 - 1.5 - 0.00005 - 0.3 - 0.2)
    )


def test_all_legacy_failure_reasons_are_reported_independently():
    robot, reference, inputs = identical_states(batch_size=8)
    robot.base_contact_force_w[0, 2] = 2.0
    robot.base_pos_w[1, 2] = 0.26
    robot.keybody_pos_w[1, :, 2] = 0.26
    robot.base_pos_w[2, 0] = 0.51
    robot.keybody_pos_w[2, :, 0] = 0.51
    robot.base_quat_w[3] = torch.tensor([math.cos(0.55), math.sin(0.55), 0.0, 0.0])
    reference.base_quat_w[3] = robot.base_quat_w[3]
    robot.base_quat_w[4] = torch.tensor([math.cos(0.405), 0.0, 0.0, math.sin(0.405)])
    robot.keybody_pos_w[5, 0, 2] = 0.09
    robot.base_lin_vel_w[6, 0] = 5.1
    robot.base_pos_w[7, 0] = float("nan")

    result = MimicTask().evaluate(robot, reference, inputs)

    expected_reasons = {
        "base_contact": 0,
        "base_height": 1,
        "base_horizontal": 2,
        "base_orientation": 3,
        "base_orientation_tracking": 4,
        "foot_position": 5,
        "base_speed": 6,
        "nonfinite": 7,
    }
    assert set(result.failures) == set(expected_reasons)
    for reason, expected_slot in expected_reasons.items():
        assert result.failures[reason].nonzero().flatten().tolist() == [expected_slot]
    assert result.terminated.tolist() == [True] * 8
    assert result.raw_terms["survival"].tolist() == [0.0] * 8
    assert torch.isfinite(result.reward).all()
    assert all(torch.isfinite(value).all() for value in result.contributions.values())
    assert result.reward[7].item() == 0.0
    assert result.tracking_similarity[7].item() == 0.0
    assert torch.isnan(result.diagnostics["tracking/total/completion"][7])
    assert result.diagnostics["reward/base_position/contribution"][7].item() == 0.0
    assert result.diagnostics["task/failure_free"][7].item() == 0.0


def test_baseline_config_is_explicit_and_controls_enabled_reward_weights():
    project = Path(__file__).resolve().parents[1]
    source = OmegaConf.to_container(
        OmegaConf.load(project / "configs/task/mimic.yaml"), resolve=True
    )["baseline"]
    config = MimicTaskConfig.from_mapping(source)
    assert config == MimicTaskConfig.baseline()
    robot, reference, inputs = identical_states()
    robot.base_pos_w[:, 0] = 0.025
    robot.keybody_pos_w[:, :, 0] = 0.025

    source["reward"]["tracking"]["base_position"]["weight"] = 2.0
    adjusted = MimicTaskConfig.from_mapping(source)
    result = MimicTask(adjusted).evaluate(robot, reference, inputs)

    assert set(config.tracking_weights) == {
        "base_position",
        "base_orientation",
        "joint_position",
        "keybody_position",
    }
    position_kernel = math.exp(-1 / 16)
    assert result.tracking_similarity.item() == pytest.approx(
        (2 * position_kernel + 7.5) / 9.5
    )


def test_missing_nominal_pd_demand_is_rejected_without_using_applied_torque():
    robot, reference, inputs = identical_states()
    inputs = replace(inputs, nominal_pd_demand=None)

    with pytest.raises(
        ValueError, match="nominal_pd_demand.*before actuator saturation"
    ):
        MimicTask().evaluate(robot, reference, inputs)


def test_baseline_config_rejects_applied_torque_as_a_nominal_demand_alias():
    project = Path(__file__).resolve().parents[1]
    source = OmegaConf.to_container(
        OmegaConf.load(project / "configs/task/mimic.yaml"), resolve=True
    )["baseline"]
    source["reward"]["penalties"]["joint_torque_limit"][
        "source"
    ] = "applied_actuator_torque"

    with pytest.raises(ValueError, match="nominal_pd_demand"):
        MimicTaskConfig.from_mapping(source)


def test_unenabled_velocities_and_contact_reward_inputs_are_not_required():
    robot, reference, inputs = identical_states()
    robot = replace(
        robot,
        base_ang_vel_w=None,
        joint_vel=None,
        keybody_lin_vel_w=None,
        foot_contact_force_w=None,
    )
    reference = replace(
        reference,
        base_lin_vel_w=None,
        base_ang_vel_w=None,
        joint_vel=None,
    )

    config = replace(
        MimicTaskConfig.baseline(),
        diagnostic_collection=tuple(
            group
            for group in MimicTaskConfig.baseline().diagnostic_collection
            if group != "tracking_errors"
        ),
    )
    result = MimicTask(config).evaluate(robot, reference, inputs)

    torch.testing.assert_close(result.reward, torch.tensor([0.23]))


def test_optional_velocity_tracking_can_be_enabled_without_default_input_demand():
    project = Path(__file__).resolve().parents[1]
    source = OmegaConf.to_container(
        OmegaConf.load(project / "configs/task/mimic.yaml"), resolve=True
    )["baseline"]
    source["reward"]["tracking"]["base_angular_velocity"] = {
        "weight": 0.5,
        "error_scale_rad_s": 0.5,
    }
    config = MimicTaskConfig.from_mapping(source)
    robot, reference, inputs = identical_states()
    robot.base_ang_vel_w[:, 0] = 0.25

    result = MimicTask(config).evaluate(robot, reference, inputs)

    assert result.raw_terms["base_angular_velocity"].item() == pytest.approx(
        math.exp(-0.25)
    )
    assert result.tracking_similarity.item() == pytest.approx(
        (10.5 + 0.5 * math.exp(-0.25)) / 11.0
    )


def test_optional_raw_action_limit_can_be_enabled_with_its_declared_threshold():
    project = Path(__file__).resolve().parents[1]
    source = OmegaConf.to_container(
        OmegaConf.load(project / "configs/task/mimic.yaml"), resolve=True
    )["baseline"]
    source["reward"]["penalties"]["raw_action_limits"] = {
        "weight": 0.5,
        "threshold": 3.0,
    }
    config = MimicTaskConfig.from_mapping(source)
    robot, reference, inputs = identical_states()
    inputs.raw_action[:] = torch.tensor([[4.0, -4.0]])

    result = MimicTask(config).evaluate(robot, reference, inputs)

    assert result.raw_terms["raw_action_limits"].item() == pytest.approx(1.0)
    assert result.contributions["raw_action_limits"].item() == pytest.approx(-0.01)


def test_optional_contact_rewards_can_be_enabled_with_measured_inputs():
    project = Path(__file__).resolve().parents[1]
    source = OmegaConf.to_container(
        OmegaConf.load(project / "configs/task/mimic.yaml"), resolve=True
    )["baseline"]
    source["reward"]["penalties"]["feet_slip"] = {
        "weight": 0.2,
        "speed_scale": 0.1,
        "contact_force_threshold_n": 5.0,
    }
    source["reward"]["penalties"]["feet_contact_force"] = {
        "weight": 0.01,
        "max_force_n": 10.0,
    }
    config = MimicTaskConfig.from_mapping(source)
    robot, reference, inputs = identical_states()
    robot = replace(
        robot,
        keybody_lin_vel_w=torch.tensor([[[0.1, 0.0, 0.0]] * 4]),
        foot_contact_force_w=torch.tensor([[[0.0, 0.0, 6.0]] * 4]),
    )

    result = MimicTask(config).evaluate(robot, reference, inputs)

    assert result.raw_terms["feet_slip"].item() == pytest.approx(0.5)
    assert result.raw_terms["feet_contact_force"].item() == pytest.approx(2.0)
    assert result.contributions["feet_slip"].item() == pytest.approx(-0.002)
    assert result.contributions["feet_contact_force"].item() == pytest.approx(-0.0004)


@pytest.mark.parametrize(
    ("section", "term", "field", "value"),
    [
        ("penalties", "action_smoothness", "norm", "l1"),
        ("tracking", "base_position", "aggregation", "mean"),
        ("tracking", "base_position", "sigma", 0.05),
        ("penalties", "action_smoothness", "kind", "penalty"),
    ],
)
def test_rejects_unsupported_reward_semantics(section, term, field, value):
    source = OmegaConf.to_container(
        OmegaConf.load(Path(__file__).parents[1] / "configs/task/mimic.yaml")
    )["baseline"]
    source["reward"][section][term][field] = value
    with pytest.raises(ValueError, match=field):
        MimicTaskConfig.from_mapping(source)


@pytest.mark.parametrize(
    ("section", "term", "weight"),
    [
        ("tracking", "base_position", 0.0),
        ("tracking", "base_position", -1.0),
        ("penalties", "action_smoothness", 0.0),
        ("penalties", "action_smoothness", -0.3),
    ],
)
def test_enabled_reward_weights_must_be_positive(section, term, weight):
    source = OmegaConf.to_container(
        OmegaConf.load(Path(__file__).parents[1] / "configs/task/mimic.yaml")
    )["baseline"]
    source["reward"][section][term]["weight"] = weight
    with pytest.raises(ValueError, match="weight"):
        MimicTaskConfig.from_mapping(source)


def test_old_reward_schema_is_rejected_instead_of_parsed_as_a_second_entry_point():
    source = OmegaConf.to_container(
        OmegaConf.load(Path(__file__).parents[1] / "configs/task/mimic.yaml")
    )["baseline"]
    source["reward"]["kappa"] = 0.25
    source["reward"]["terms"] = {
        "base_position": {"kind": "tracking", "weight": 3.0, "sigma": 0.05}
    }

    with pytest.raises(ValueError, match="reward"):
        MimicTaskConfig.from_mapping(source)
