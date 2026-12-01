import multiprocessing
import json
import os
from pathlib import Path
import traceback

import pytest
import torch


def test_isaac_actuator_slice_maps_to_canonical_policy_joint_indices():
    from rl_infra.backends.isaaclab.domain_randomization import (
        canonical_actuator_joint_indices,
    )

    robot_joint_names = ["joint_b", "joint_a", "joint_c", "joint_d"]
    canonical_joint_names = ["joint_a", "joint_b", "joint_c", "joint_d"]

    assert canonical_actuator_joint_indices(
        slice(None), robot_joint_names, canonical_joint_names,
    ) == [1, 0, 2, 3]
    assert canonical_actuator_joint_indices(
        slice(1, None, 2), robot_joint_names, canonical_joint_names,
    ) == [0, 3]


def _run_isaac_physical_randomization_acceptance(tmp_path, result_path):
    tmp_path = Path(tmp_path)
    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=True, device="cuda:0").app
    env = None
    try:
        from rl_infra.config.experiment import compose_experiment
        from rl_infra.learning.dr.physical import PhysicalRandomizationSample
        from rl_infra.learning.preflight import preflight

        experiment = compose_experiment(".", [
            "experiment=ppo_go2_shared",
            "motion.bundle=assets/motions/go2_stand_10s",
            "machine.device=cuda:0",
            "train.num_envs=3",
            "randomization.enabled=true",
            "randomization.dynamics.mass_scale=[0.9,1.1]",
            "randomization.dynamics.static_friction=[0.6,1.0]",
            "randomization.dynamics.dynamic_friction=[0.6,1.0]",
            "randomization.dynamics.restitution=[0,0]",
            "randomization.base_com_offset.x=[-0.02,0.02]",
            "randomization.base_com_offset.y=[0,0]",
            "randomization.base_com_offset.z=[0,0]",
            "randomization.actuator.stiffness_scale=[0.9,1.1]",
            "randomization.actuator.damping_scale=[0.9,1.1]",
            "randomization.external_disturbance.vxy_m_s=0",
            "randomization.foot_force.enabled=false",
            "randomization.observation_noise.enabled=false",
        ])
        motion, asset, _, _ = preflight(experiment)
        from rl_infra.backends.isaaclab.joint_env import (
            JointReferenceEnv,
            environment_config,
        )

        paths = experiment.paths()
        config = environment_config(
            experiment.config, asset,
            Path(paths["sim.robot.models.isaaclab.asset_manifest"]),
            motion, tmp_path / "asset_cache",
        )
        env = JointReferenceEnv(config, experiment.config, motion, asset)
        # Exercise the same public reset path used by cli.train before checking
        # per-environment physical readback.
        env.reset()
        ids = torch.tensor([0, 2], device=env.device)
        material_before = env.dr.material_randomization_state()
        material_count = material_before.shape[1]
        material_sample = torch.stack((
            torch.tensor([[0.6, 0.6, 0.0]]).expand(material_count, -1),
            torch.tensor([[1.0, 1.0, 0.0]]).expand(material_count, -1),
        )).to(env.device)
        material_after = env.dr.apply_material_randomization(ids, material_sample)
        torch.testing.assert_close(
            material_after[0],
            torch.tensor([0.6, 0.6, 0.0], device=env.device)
            .expand(material_count, -1),
            rtol=1e-5, atol=1e-6,
        )
        torch.testing.assert_close(
            material_after[1],
            torch.tensor([1.0, 1.0, 0.0], device=env.device)
            .expand(material_count, -1),
            rtol=1e-5, atol=1e-6,
        )
        torch.testing.assert_close(
            env.dr.material_randomization_state()[1],
            material_before[1], rtol=1e-5, atol=1e-6,
        )

        sample = PhysicalRandomizationSample(
            body_names=env.dr.canonical_body_names,
            mass_scale=torch.stack((
                torch.full((len(env.dr.canonical_body_names),), 1.15),
                torch.full((len(env.dr.canonical_body_names),), 0.85),
            )),
            com_offset_m=torch.tensor([[0.012, 0.0, 0.0], [-0.018, 0.0, 0.0]]),
            stiffness_scale=torch.stack((
                torch.full((env.robot.num_joints,), 1.1),
                torch.full((env.robot.num_joints,), 0.9),
            )),
            damping_scale=torch.stack((
                torch.full((env.robot.num_joints,), 0.8),
                torch.full((env.robot.num_joints,), 1.2),
            )),
        )
        env.dr.apply_physical_randomization(ids, sample)
        after = env.dr.physical_randomization_state()

        mass_mask = after["mass_kg"][2] > 0
        torch.testing.assert_close(
            after["mass_kg"][0][mass_mask] / after["mass_kg"][2][mass_mask],
            torch.full_like(after["mass_kg"][0][mass_mask], 1.15 / 0.85),
            rtol=1e-5, atol=1e-6,
        )
        inertia_mask = after["inertia_kg_m2"][2] > 0
        torch.testing.assert_close(
            after["inertia_kg_m2"][0][inertia_mask]
            / after["inertia_kg_m2"][2][inertia_mask],
            torch.full_like(
                after["inertia_kg_m2"][0][inertia_mask], 1.15 / 0.85),
            rtol=1e-5, atol=1e-7,
        )
        torch.testing.assert_close(
            after["base_com_offset_m"][[0, 2]],
            sample.com_offset_m,
            rtol=1e-5, atol=1e-6,
        )
        torch.testing.assert_close(
            after["stiffness_nm_rad"][0] / after["stiffness_nm_rad"][2],
            torch.full_like(after["stiffness_nm_rad"][0], 1.1 / 0.9),
            rtol=1e-6, atol=1e-6,
        )
        torch.testing.assert_close(
            after["damping_nm_s_rad"][0] / after["damping_nm_s_rad"][2],
            torch.full_like(after["damping_nm_s_rad"][0], 0.8 / 1.2),
            rtol=1e-6, atol=1e-6,
        )
        metrics = env.dr.randomization_metrics()
        assert set(metrics) == {
            "mass_scale", "inertia_scale",
            "center_of_mass_offset_x_m", "center_of_mass_offset_y_m",
            "center_of_mass_offset_z_m",
            "stiffness_scale", "damping_scale",
            "static_friction", "dynamic_friction", "restitution",
        }
        torch.testing.assert_close(
            metrics["center_of_mass_offset_x_m"][[0, 2]],
            sample.com_offset_m[:, 0], rtol=1e-5, atol=1e-6,
        )
        torch.testing.assert_close(
            metrics["static_friction"][[0, 2]],
            material_sample[..., 0], rtol=1e-5, atol=1e-6,
        )
        Path(result_path).write_text(json.dumps({
            "status": "passed",
            "material_sample": material_sample.cpu().tolist(),
            "material_readback": material_after.cpu().tolist(),
            "unselected_environment_readback":
                env.dr.material_randomization_state()[1].cpu().tolist(),
        }, indent=2) + "\n", encoding="utf-8")
    except BaseException:
        Path(result_path).write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        if env is not None:
            env.close()
        app.close()


@pytest.mark.skipif(
    os.environ.get("TRACKING_ISAAC_TESTS") != "1",
    reason="explicit Isaac Lab/PhysX physical-randomization acceptance test",
)
def test_real_isaac_applies_shared_physical_sample_per_environment(tmp_path):
    marker = tmp_path / "isaac-physical-randomization-result.json"
    process = multiprocessing.get_context("spawn").Process(
        target=_run_isaac_physical_randomization_acceptance,
        args=(str(tmp_path), str(marker)),
    )
    process.start()
    process.join(timeout=90)
    if process.is_alive():
        process.terminate()
        process.join()
        pytest.fail("bounded Isaac Lab physical-randomization acceptance timed out")
    assert marker.is_file(), f"Isaac Lab acceptance child exited {process.exitcode} without evidence"
    evidence = json.loads(marker.read_text(encoding="utf-8"))
    assert evidence["status"] == "passed"
    assert len(evidence["material_sample"]) == 2
    torch.testing.assert_close(
        torch.tensor(evidence["material_readback"]),
        torch.tensor(evidence["material_sample"]),
        rtol=1e-5, atol=1e-6,
    )
