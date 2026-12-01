"""Translate strict Hydra ownership into shared kernels and algorithm constructors."""
from types import SimpleNamespace


def network_options(c):
    n, norm = c.network, c.normalization
    common = {'eps': norm.epsilon, 'max_count': norm.max_count}
    nj = len(c.robot.joint_names)
    return {
        'actor': {'num_joints':nj, 'z_dim': n.latent_dim, 'encoder_hidden': list(n.encoder_hidden),
                  'decoder_hidden': list(n.decoder_hidden), 'norm_options': common},
        'critic': {'hidden': list(n.critic_hidden), 'norm_options': common},
        'world': {'num_joints':nj, 'hidden': list(n.world_hidden), 'norm_options': common,
                  'output_norm_options': {'eps': norm.world_output_epsilon, 'max_count': norm.max_count}},
    }


def make_task(c, kinematics, motion, *, device):
    import torch
    from rl_infra.environment.task.reference_tracking.mdp import MDP, RewardCfg, TaskSettings, MAX_STEP_REWARD
    r = c.reward
    if r.kind == 'zest':
        cfg = RewardCfg(soft_limit_factor=c.robot.soft_joint_limit_factor,
                        term_height=c.task.height_error_m,term_tilt=c.task.tilt_error)
    else:
        cfg = RewardCfg(**{name: r[name] for name in ('body_pos_std', 'body_ori_std', 'body_linvel_std',
                                                   'body_angvel_std', 'root_pos_std', 'root_ori_std')},
                        w_action_rate=r.action_rate_weight, w_joint_limit=r.joint_limit_weight,
                        soft_limit_factor=r.soft_limit_factor, term_height=c.task.height_error_m,
                        term_tilt=c.task.tilt_error)
    if c.termination.kind == 'height_tilt_v1':
        cfg.term_height, cfg.term_tilt = c.termination.height_error_m, c.termination.tilt_error
    from rl_infra.environment.robot.control import effective_reference_profile
    profile = effective_reference_profile(c.robot,c.action)
    from omegaconf import OmegaConf

    recipe = r if r.kind == 'zest' else r.mimic if r.kind == 'go2_mimic' else None
    distribution = 'uniform'
    noise = c.observation.noise_std if distribution == 'gaussian' else c.observation.noise_half_width
    joint_count = len(profile['default_q'])
    observation_width = 3 * joint_count + 6 + 6 * int(c.observation.reference_orientation)
    observation_noise = torch.tensor(
        [noise['joint_position']] * joint_count + [noise['joint_velocity']] * joint_count +
        [noise['angular_velocity']] * 3 + [noise['gravity']] * 3 +
        [noise['previous_action']] * joint_count + [noise['reference_orientation']] * 6,
        device=device,
    )[:observation_width]
    if not c.observation.noise:
        observation_noise.zero_()
    # World-model friction context is normalized to the configured DR range.
    friction = c.randomization.robot_friction
    settings = TaskSettings(
        initialization=c.initialization,
        randomization=c.randomization,
        robot_name=c.robot.name,
        actuation_profile=profile,
        action_kind=c.action.kind,
        action_config=OmegaConf.to_object(c.action),
        termination_settings=OmegaConf.to_object(c.termination),
        action_scale=torch.tensor(profile['action_scale'], device=device),
        imagination_action_clip=c.action.clip if recipe is not None or c.robot.name == 'go2_12dof_reference' else None,
        noise_distribution=distribution,
        obs_noise=observation_noise,
        xi_friction_center=0.5 * (float(friction[0]) + float(friction[1])),
        xi_friction_half=max(0.5 * (float(friction[1]) - float(friction[0])), 1e-3),
        zest_reward=OmegaConf.to_object(recipe) if recipe is not None else None,
        reward_dt=c.sim.control_dt if recipe is not None else None,
        reward_actuation={name: torch.tensor(profile[name], device=device)
                          for name in ('kp', 'kd', 'effort', 'action_scale')} if recipe is not None else None,
        max_step_reward=(c.sim.control_dt * sum(max(0., term.weight) for term in recipe.terms.values())
                         if recipe is not None else MAX_STEP_REWARD),
    )
    return MDP(kinematics, motion, torch.tensor(profile['default_q'], device=device), cfg,
               reference_orientation=c.observation.reference_orientation, settings=settings)


def make_learner(c, motion, mdp, *, device):
    """Construct offline-testable algorithms; does not initialize a simulator."""
    a = c.algorithm
    options = network_options(c)
    import torch
    if c.execution.precision == 'bf16' and not str(device).startswith('cuda'):
        raise ValueError('Source BF16 execution is CUDA-only; select execution.precision=fp32 for CPU tests')
    for settings in options.values():
        settings['amp_dtype'] = torch.bfloat16 if c.execution.precision == 'bf16' else None
    if a.name == 'reference_ppo':
        from rl_infra.learning.algorithm.reference_ppo.learner import SimulatorPPOLearner
        # Preserve the source initialization prefix until independent RNG streams
        # are introduced as an explicitly tested recipe change.
        from rl_infra.model.network.world_model.reference_tracking import WorldModel
        initialization_prefix = WorldModel(**options['world'])
        del initialization_prefix
        return SimulatorPPOLearner(mdp, motion, device=device, hist=c.observation.history_length,
            goal_frames=c.observation.future_frames, learning_rate=a.learning_rate,
            epochs=a.ppo.epochs, minibatches=a.ppo.minibatches, microbatch=c.execution.policy_microbatch,
            network_options=options, gamma=a.gamma, lam=a.lam, clip=a.ppo.clip,
            entropy_coefficient=a.ppo.entropy_coefficient, initial_std=a.exploration_std)
    if a.name != 'supermimic':
        raise ValueError('Unknown learning algorithm')
    from rl_infra.learning.algorithm.supermimic.buffer import ReplayBuffer
    from rl_infra.learning.algorithm.supermimic.learner import ReferenceLearner
    args = SimpleNamespace(
        device=device, num_envs=c.train.num_envs,
        goal_frames=c.observation.future_frames, hist=c.observation.history_length,
        horizon=a.imagination.horizon, lr=a.learning_rate, compile=c.execution.compile,
        wm_window=a.world_model.rollout_window, wm_batch=a.world_model.batch_size,
        pi_batch=a.imagination.batch_size, pi_microbatch=c.execution.policy_microbatch,
        gamma=a.gamma, lam=a.lam, no_critic=not a.imagination.use_critic,
        critic_epochs=a.critic_epochs, critic_minibatches=a.critic_minibatches,
        bound_bootstrap=a.bound_bootstrap,
        height_temperature=a.imagination.height_temperature, tilt_temperature=a.imagination.tilt_temperature,
        odometry={
            **{key: a.odometry[key] for key in (
                'enabled', 'history_length', 'hidden_dims', 'learning_rate',
                'velocity_loss_weight', 'displacement_loss_weight', 'sequence_length',
            )},
            'dt': c.sim.control_dt,
        },
    )
    replay = ReplayBuffer(a.replay.capacity_vector_steps, c.train.num_envs, device, num_joints=len(c.robot.joint_names))
    return ReferenceLearner(args, motion, mdp, replay, network_options=options)


def make_schedule(c):
    from rl_infra.learning.algorithm.supermimic.schedule import ScheduleConfig, UpdateSchedule
    a = c.algorithm
    if a.name != 'supermimic':
        raise ValueError('Model update clocks are specific to SuperMimic')
    return UpdateSchedule(ScheduleConfig(
        physical_envs=c.train.num_envs, actor_batch_size=a.imagination.batch_size,
        imagination_horizon=a.imagination.horizon, world_batch_size=a.world_model.batch_size,
        world_window_length=a.world_model.rollout_window, world_batches_per_update=a.world_model.batches_per_update,
        actor_updates_per_vector_step=a.schedule.updates_per_vector_step,
        world_updates_per_vector_step=a.schedule.updates_per_vector_step,
        warmup_vector_steps=a.schedule.warmup_vector_steps, world_only_updates=a.schedule.world_only_updates,
    ))


def load_task(c, paths, output, *, device):
    """Build the selected robot asset, complete motion clips and shared task."""
    from pathlib import Path
    if c.sim.engine != 'mujoco':
        raise ValueError('Tracking asset construction supports MuJoCo only; no backend fallback is permitted')
    from rl_infra.config.tracking.validate import minimum_motion_frames, short_clip_notice
    from rl_infra.environment.task.reference_tracking.model import build_model
    from rl_infra.environment.task.reference_tracking.kinematics import G1Kinematics
    from rl_infra.environment.task.reference_tracking.motion import MotionLib
    from rl_infra.environment.robot.control import effective_reference_profile
    profile=effective_reference_profile(c.robot,c.action)
    if c.sim.robot.mjcf_manifest is not None:
        from rl_infra.environment.task.reference_tracking.native_model import build_native_model
        model = build_native_model(paths['sim.robot.mjcf_manifest'], Path(output)/'go2.xml', robot=c.robot, sim=c.sim)
    else:
        model = build_model(paths['sim.robot.urdf'], Path(output)/'g1.xml',
                            self_collisions=c.sim.self_collisions, physics_dt=c.sim.physics_dt, robot_name=c.robot.name,actuation={k:profile[k] for k in ('default_q','action_scale','kp','kd','effort','armature','friction')},
                            armature=c.sim.robot.armature,frictionloss=c.sim.robot.frictionloss)
    kin = G1Kinematics(device, model, tracked=list(c.robot.tracked_bodies),
                       joint_names=list(c.robot.joint_names), include_fixed=c.robot.name == "go2_12dof_reference")
    loader = MotionLib.from_board if c.motion.format == "board_npz" else MotionLib.from_hdf5
    loader_kwargs = dict(normalize_initial_xy=c.motion.normalize_initial_xy,
                         normalize_initial_yaw=c.motion.normalize_initial_yaw,
                         bin_frames=c.initialization.bin_frames,
                         goal_joint_velocity_scale=c.observation.goal_joint_velocity_scale)
    # 2026-11-15：段长不足只提醒、不拦截（用户决策）。窗口在末帧截断，训练照常进行。
    # HDF5 清单的 minimum_frames 有 >=2 的结构性下限，board_npz 允许 0。
    structural = 0 if c.motion.format == 'board_npz' else 2
    motion = loader(paths['motion.manifest'], kin, device, minimum_frames=structural, **loader_kwargs)
    minimum = minimum_motion_frames(c)
    shortest = int(motion.clip_len.min())
    if shortest < minimum:
        print('WARNING: ' + short_clip_notice(shortest, minimum), flush=True)
    return model, motion, make_task(c, kin, motion, device=device)
