"""Go2/PhysX shared task, with independent PPO and model-based update loops."""
from dataclasses import dataclass, field
import math
from typing import List, Dict, Optional
from rl_infra.config.schema import Experiment, Algorithm, Network, Evaluation
from omegaconf import MISSING


@dataclass
class ModelLearning:
    replay_steps: int = MISSING
    warmup_steps: int = MISSING
    world_window: int = MISSING
    world_batch: int = MISSING
    world_batches: int = MISSING
    imagination_horizon: int = MISSING
    imagination_batch: int = MISSING
    world_only_updates: int = MISSING
    termination_temperature: float = MISSING


@dataclass
class SupervisedOdometry:
    enabled: bool = False
    policy_gradient: bool = False
    history_length: int = 8
    hidden_dims: List[int] = field(default_factory=lambda: [128, 128])
    learning_rate: float = 0.001
    velocity_loss_weight: float = 1.0
    displacement_loss_weight: float = 1.0
    sequence_length: int = 16
    truth_steps: int = 1000
    ramp_steps: int = 10000


@dataclass
class Go2Algorithm(Algorithm):
    model: Optional[ModelLearning] = None
    odometry: SupervisedOdometry = field(default_factory=SupervisedOdometry)


@dataclass
class Go2Network(Network):
    world_hidden_dims: List[int] = MISSING


@dataclass
class Go2Normalization:
    epsilon: float = MISSING
    world_output_epsilon: float = MISSING
    max_count: float = MISSING
    world_output_floor: Dict[str,float] = MISSING


@dataclass
class ParallelEvaluation:
    enabled: bool = True
    every_n_checkpoints: int = 1
    poll_interval_s: float = 30.0
    seed: int = 1000045


@dataclass
class Go2Evaluation(Evaluation):
    parallel: ParallelEvaluation = field(default_factory=ParallelEvaluation)


@dataclass
class Go2Experiment(Experiment):
    runtime: str = 'go2_shared'
    algorithm: Go2Algorithm = field(default_factory=Go2Algorithm)
    network: Go2Network = field(default_factory=Go2Network)
    normalization: Go2Normalization = field(default_factory=Go2Normalization)
    evaluation: Go2Evaluation = field(default_factory=Go2Evaluation)


def validate(c):
    from rl_infra.config.runtime import validate as validate_native, check
    validate_native(c)
    e=c.evaluation.parallel
    check(type(e.enabled) is bool,'evaluation.parallel.enabled','boolean required')
    check(type(e.every_n_checkpoints) is int and e.every_n_checkpoints > 0,
          'evaluation.parallel.every_n_checkpoints','positive integer required')
    check(math.isfinite(e.poll_interval_s) and e.poll_interval_s > 0,
          'evaluation.parallel.poll_interval_s','positive finite value required')
    check(type(e.seed) is int and 0 <= e.seed < 2**32,'evaluation.parallel.seed','uint32 required')
    from rl_infra.learning.runtime.composition import registered_training_names
    check(c.task.provider in registered_training_names()['tasks'],
          'task.provider','Go2 shared runtime requires a registered task')
    check(c.runtime == 'go2_shared', 'runtime', 'expected go2_shared')
    check(c.train.resume_mode in ('none', 'full'), 'train.resume_mode', 'go2_shared supports none/full')
    check(c.algorithm.schedule == 'fixed', 'algorithm.schedule', 'go2_shared requires fixed learning rate')
    check(c.network.noise_std_mode == 'fixed', 'network.noise_std_mode', 'shared comparison uses fixed exploration')
    check(c.observation.normalization == 'running', 'observation.normalization', 'expected running')
    check(c.action.kind in ('reference_residual','default_pose_residual'), 'action.kind', 'requires a residual action')
    check(c.reward.zest.torque_source == 'computed', 'reward.zest.torque_source', 'only computed torque is supervised')
    check(c.robot.actuator_kind == 'ideal_pd', 'robot.actuator_kind',
          'first Go2 integration supports static-limit IdealPD; dynamic torque envelope needs extra supervision')
    odometry = c.algorithm.odometry
    check(type(odometry.enabled) is bool, 'algorithm.odometry.enabled', 'boolean required')
    check(type(odometry.policy_gradient) is bool,
          'algorithm.odometry.policy_gradient', 'boolean required')
    if odometry.enabled:
        check(c.algorithm.name == 'supermimic', 'algorithm.odometry.enabled',
              'supervised odometry requires the SuperMimic learning route')
        check(c.sim.backend == 'mujoco_warp', 'algorithm.odometry.enabled',
              'supervised odometry currently requires the MuJoCo Warp backend')
        required_terms = {'torso_ang_vel_b', 'torso_gravity_b', 'joint_pos', 'joint_vel'}
        check(required_terms <= set(c.observation.actor_terms),
              'observation.actor_terms',
              'supervised odometry requires deployable torso/joint proprioception')
        check(type(odometry.history_length) is int and odometry.history_length > 0,
              'algorithm.odometry.history_length', 'positive integer required')
        check(type(odometry.sequence_length) is int and odometry.sequence_length > 0,
              'algorithm.odometry.sequence_length', 'positive integer required')
        for key in ('truth_steps', 'ramp_steps'):
            check(type(odometry[key]) is int and odometry[key] >= 0,
                  'algorithm.odometry.' + key, 'nonnegative integer required')
        check(bool(odometry.hidden_dims) and
              all(type(width) is int and width > 0 for width in odometry.hidden_dims),
              'algorithm.odometry.hidden_dims', 'positive layer widths required')
        check(math.isfinite(odometry.learning_rate) and odometry.learning_rate > 0,
              'algorithm.odometry.learning_rate', 'positive finite value required')
        for key in ('velocity_loss_weight', 'displacement_loss_weight'):
            check(math.isfinite(odometry[key]) and odometry[key] >= 0,
                  'algorithm.odometry.' + key, 'nonnegative finite weight required')
        check(odometry.velocity_loss_weight + odometry.displacement_loss_weight > 0,
              'algorithm.odometry', 'at least one supervision loss weight must be positive')
        check(
            {'reference_yaw_error_sincos', 'reference_base_position_error_xy'}
            <= set(c.observation.actor_terms),
            'observation.actor_terms',
            'predicted odometry requires reference yaw and position tracking errors',
        )
    m=c.algorithm.model
    if m is None:
        check(c.algorithm.name == 'mimic_ppo','algorithm.model','SuperMimic requires a model/replay/sampling recipe')
    else:
        for key in ('replay_steps','warmup_steps','world_window','world_batch','world_batches',
                    'imagination_horizon','imagination_batch'):
            check(type(m[key]) is int and m[key] > 0, 'algorithm.model.'+key, 'positive integer required')
        check(type(m.world_only_updates) is int and m.world_only_updates >= 0,
              'algorithm.model.world_only_updates','nonnegative integer required')
        check(m.replay_steps >= m.warmup_steps >= m.world_window, 'algorithm.model',
              'requires replay_steps >= warmup_steps >= world_window')
        check(math.isfinite(m.termination_temperature) and m.termination_temperature > 0,
              'algorithm.model.termination_temperature','positive finite temperature required')
    check(bool(c.network.world_hidden_dims) and all(type(v) is int and v > 0 for v in c.network.world_hidden_dims),
          'network.world_hidden_dims', 'positive widths required')
    for key in ('epsilon','world_output_epsilon','max_count'):
        check(math.isfinite(c.normalization[key]) and c.normalization[key] > 0,
              'normalization.'+key,'positive finite value required')
    floors=c.normalization.world_output_floor
    check(set(floors)=={'position','rotation','linear_velocity','angular_velocity','joint_position',
                       'joint_velocity','joint_acceleration','computed_torque','contact_force'}
          and all(math.isfinite(v) and v > 0 for v in floors.values()),
          'normalization.world_output_floor','positive SI-scale floor for every named model output required')
    # The new loop uses an absolute iteration budget; restoring a checkpoint
    # starts fresh physical episodes and preserves learning/replay/RNG state.
    check(c.train.iteration_mode == 'total', 'train.iteration_mode', 'go2_shared uses total iteration budget')
    check(not c.train.randomize_initial_episode_length, 'train.randomize_initial_episode_length',
          'start phases are owned by initialization.start_mode')
