"""Current experiment composition and input preflight, without launching physics."""
from pathlib import Path

import pytest

from rl_infra.config.experiment import ConfigurationError, compose_experiment
from rl_infra.learning.preflight import preflight
from rl_infra.learning.algorithm.rsl import load_rsl

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize('profile,algorithm,bundle', [
    ('mimic', 'mimic_ppo', 'assets/motions/panda_walk_sway_standard'),
    ('amp_yaw_turn', 'amp_ppo', 'assets/motions/step/go2_step_yaw_000'),
    ('mimic_stand_robust', 'mimic_ppo', 'assets/motions/go2_stand_10s'),
])
def test_current_profiles_pass_input_preflight(profile, algorithm, bundle):
    experiment = compose_experiment(ROOT, [f'experiment={profile}', f'motion.bundle={bundle}',
                                          'motion.loop_mode=manifest'])
    assert experiment.config.algorithm.name == algorithm
    assert experiment.config.sim.dt * experiment.config.sim.decimation == .02
    load_rsl(experiment.paths()['machine.rsl_rl_dir'])
    motion, asset, policy, digest = preflight(experiment)
    assert motion.frame_count > 0
    assert asset['robot_interface_id'] == 'go2-12dof-v1'
    assert policy['observations']['actor']['dimension'] > 0
    assert len(digest) == 64


@pytest.mark.parametrize('override', [
    'action.scale=.nan', 'sim.dt=0', 'train.num_envs=0', 'randomization.base_torque.magnitude_nm=[-1,8]',
])
def test_invalid_control_and_training_parameters_rejected(override):
    with pytest.raises(ConfigurationError):
        compose_experiment(ROOT, [override])


def test_standing_velocity_push_inherits_default_without_reducing_other_disturbances():
    default = compose_experiment(ROOT, ['experiment=mimic']).config
    stand = compose_experiment(ROOT, ['experiment=mimic_stand_robust']).config
    assert stand.randomization.external_disturbance == default.randomization.external_disturbance
    assert stand.randomization.external_disturbance.vxy_m_s == .5
    assert list(stand.randomization.external_disturbance.interval_s) == [0., 10.]
    assert list(stand.randomization.foot_force.magnitude_n) == [0., 40.]
    assert list(stand.randomization.base_torque.magnitude_nm) == [0., 8.]


@pytest.mark.parametrize('override',[
    'environment/robot@robot=go2_default',
    'learning/action@action=reference_residual',
    'infrastructure/execution@execution=reference_gpu',
    '+robot.models.mujoco.timestep=.002',
    '+robot.actuation.kp=[20]',
    '+action.execution_clip=20',
    '+action.standing_pose_source=motion_first_frame',
    '+rsi.start_mode=first',
])
def test_removed_configuration_entry_points_are_not_implicitly_migrated(override):
    with pytest.raises(ConfigurationError):
        compose_experiment(ROOT,[override])
