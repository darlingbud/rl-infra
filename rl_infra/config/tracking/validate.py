"""Validate semantics without importing Torch or launching any simulator."""
from fractions import Fraction
import math
import re

from omegaconf import OmegaConf

from rl_infra.config.runtime import check


def validate(c):
    from rl_infra.config.capabilities import validate_sim_route, validate_tracking_protocol
    validate_sim_route(c)
    validate_tracking_protocol(c)
    check(c.termination.kind in ('backend_native','height_tilt_v1'),'termination.kind','unsupported failure protocol')
    check(c.observation.noise_distribution=='uniform','observation.noise_distribution','unsupported augmentation distribution')
    noise=c.observation.noise_half_width
    check(set(noise)=={'joint_position','joint_velocity','angular_velocity','gravity','previous_action','reference_orientation'} and
          all(math.isfinite(v) and v >= 0 for v in noise.values()),'observation.noise_half_width','expected explicit nonnegative finite half widths')
    check(math.isfinite(c.observation.goal_joint_velocity_scale) and c.observation.goal_joint_velocity_scale>0,
          'observation.goal_joint_velocity_scale','positive finite feature scale required')
    init,dr = c.initialization,c.randomization
    check(init.strategy in ('return_adaptive_v1','uniform','first_frame'), 'initialization.strategy', 'unsupported reference sampling strategy')
    check(type(init.bin_frames) is int and init.bin_frames > 0,'initialization.bin_frames','positive integer required')
    check(math.isfinite(init.return_temperature) and init.return_temperature > 0 and 0 < init.probability_ema_alpha <= 1 and 0 < init.return_ema_alpha <= 1,
          'initialization','invalid adaptive sampling scales')
    weights=[init.uniform_weight,init.current_weight,init.history_weight]
    check(all(v >= 0 and math.isfinite(v) for v in weights) and math.isclose(sum(weights),1.),
          'initialization','sampling mixture weights must sum to one')
    for name in ('position_half_m','rotation_half_rad','linear_velocity_half_m_s','angular_velocity_half_rad_s'):
        check(len(init[name]) == 3 and all(math.isfinite(v) and v >= 0 for v in init[name]),'initialization.'+name,'expected three finite nonnegative half widths')
    check(math.isfinite(init.joint_position_half_rad) and init.joint_position_half_rad >= 0,'initialization.joint_position_half_rad','expected nonnegative half width')
    check(dr.distribution == 'uniform' and dr.com_trigger == 'world_construction' and
          dr.friction_trigger == dr.calibration_trigger == 'episode_reset','randomization','unsupported distribution/trigger')
    for name in ('robot_friction','calibration_offset_rad'):
        values=dr[name]
        check(len(values)==2 and all(math.isfinite(v) for v in values) and values[0] <= values[1],
              'randomization.'+name,'expected ordered finite interval')
    check(dr.robot_friction[0] >= 0 and dr.ground_friction >= 0 and math.isfinite(dr.ground_friction),
          'randomization','friction must be finite and nonnegative')
    check(len(dr.com_half_m)==3 and all(math.isfinite(v) and v >= 0 for v in dr.com_half_m),'randomization.com_half_m','expected three finite nonnegative half widths')
    check(c.runtime == 'tracking_shared' and c.schema_version == '3.0', 'runtime', 'expected tracking_shared schema 3.0')
    check(bool(re.fullmatch(r'[\w.-]+', c.name)) and c.name not in ('.', '..'), 'name', 'expected experiment directory name')
    check(not c.collection.enabled, 'collection.enabled', 'native rollout collection is not available in tracking_shared')
    for key in ('sim.physics_dt', 'sim.control_dt', 'motion.fps', 'task.height_error_m', 'task.tilt_error',
                'normalization.epsilon', 'normalization.world_output_epsilon', 'normalization.max_count',
                'action.execution_clip', 'algorithm.learning_rate', 'train.budget.wall_time_s',
                'train.checkpoint_interval_s', 'evaluation.interval_s'):
        v = OmegaConf.select(c, key)
        if key in ('task.height_error_m','task.tilt_error') and c.termination.kind == 'height_tilt_v1':
            check(v is None,key,'native threshold must be null; use termination parameters')
        else:
            check(type(v) in (int, float) and math.isfinite(v) and v > 0, key, 'expected positive finite number')
    for key in ('sim.control_substeps', 'task.max_episode_steps', 'observation.history_length',
                'observation.future_frames', 'network.latent_dim', 'train.num_envs',
                'train.budget.real_vector_steps', 'train.budget.algorithm_updates', 'execution.policy_microbatch', 'train.checkpoint_keep_last'):
        v = OmegaConf.select(c, key)
        check(type(v) is int and v > 0, key, 'expected positive integer')
    check(type(c.train.seed) is int and c.train.seed >= 0, 'train.seed', 'expected nonnegative integer')
    check(math.isclose(c.sim.control_dt, c.sim.physics_dt*c.sim.control_substeps, rel_tol=1e-10), 'sim.control_dt', 'inconsistent physics and control clocks')
    check(math.isclose(c.sim.control_dt*c.motion.fps, 1., rel_tol=1e-10), 'motion.fps', 'requires one reference frame per control step')
    check(math.isclose(c.sim.control_dt, .02, rel_tol=1e-10), 'sim.control_dt', 'source reference kernels currently require 50 Hz control')
    from rl_infra.environment.task.reference_tracking.robot import reference_robot
    check(c.robot.name in ('g1_29dof_reference', 'go2_12dof_reference'), 'robot.name', 'unknown reference robot')
    profile = reference_robot(c.robot.name)
    interface_id='go2-12dof-v1' if c.robot.name=='go2_12dof_reference' else 'g1-29dof-reference-v1'
    check(c.robot.interface_id in (None,interface_id),'robot.interface_id','robot profile/interface mismatch')
    check(list(c.robot.joint_names) == profile['joint_names'], 'robot.joint_names', 'reference robot SDK order mismatch')
    check(list(c.robot.tracked_bodies) == profile['tracked_bodies'], 'robot.tracked_bodies', 'reference tracked-body order mismatch')
    check(c.robot.keypoint_semantics in ('native_contact_center_v1','standard_foot_link_origin_v1','tracked_link_origins_v1'),
          'robot.keypoint_semantics','unknown keypoint geometry')
    if c.robot.keypoint_semantics == 'standard_foot_link_origin_v1':
        from rl_infra.config.capabilities import validate_standard_go2_keypoints
        validate_standard_go2_keypoints(c.robot)
        check(set(c.robot.keypoint_positions)==set(profile['tracked_bodies'][1:]) and
              all(len(v)==3 and all(math.isfinite(x) for x in v) for v in c.robot.keypoint_positions.values()),
              'robot.keypoint_positions','standard keypoints require one explicit three-vector per foot')
    if c.robot.name == 'go2_12dof_reference':
        check(c.robot.keypoint_semantics != 'tracked_link_origins_v1','robot.keypoint_semantics','Go2 requires an explicit foot point definition')
        check(c.sim.backend == 'mujoco_warp' and c.motion.format == 'board_npz',
              'robot.name', 'Go2 reference adaptation requires Warp and board_npz')
        check(c.robot.urdf is None and c.robot.mjcf_manifest is not None,
              'robot.mjcf_manifest', 'Go2 MuJoCo training requires native MJCF; Isaac Lab URDF fallback is forbidden')
        expected = {'default_q','action_scale','kp','kd','effort','armature','friction'}
        check(c.robot.actuation is not None and set(c.robot.actuation) == expected,
              'robot.actuation', 'requires explicit MuJoCo actuation arrays')
        for name, values in c.robot.actuation.items():
            check(len(values) == len(c.robot.joint_names) and all(math.isfinite(v) for v in values),
                  'robot.actuation.'+name, 'expected one finite value per joint')
            if name != 'default_q':
                check(all(v >= 0 if name in ('kd','armature','friction') else v > 0 for v in values),
                      'robot.actuation.'+name, 'invalid control or passive dynamics')
        check(c.sim.cone in ('pyramidal','elliptic') and c.sim.integrator in ('implicitfast','implicit','Euler'),
              'sim', 'requires explicit MuJoCo cone and integrator')
        for key in ('solver_iterations','solver_ls_iterations'):
            check(type(c.sim[key]) is int and c.sim[key]>0, 'sim.'+key, 'expected positive iteration count')
        check(c.sim.physics_dt <= .002, 'sim.physics_dt', 'Go2 MuJoCo contact recipe requires <= 2 ms')
        check(type(c.sim.multiccd) is bool, 'sim.multiccd', 'requires an explicit MuJoCo CCD setting')
        check(type(c.sim.nativeccd) is bool, 'sim.nativeccd', 'requires an explicit MuJoCo CCD setting')
        check(c.sim.impratio is not None and math.isfinite(c.sim.impratio) and c.sim.impratio>0,
              'sim.impratio', 'expected positive finite MuJoCo friction impedance ratio')
    else:
        check(c.motion.format == 'holomotion_hdf5', 'motion.format', 'G1 requires source HDF5')
    if c.robot.name == 'g1_29dof_reference':
        check(c.robot.actuation is not None and set(c.robot.actuation)=={'default_q','action_scale','kp','kd','effort'},
              'robot.actuation','G1 requires explicit standard-order nominal actuation')
        for name,values in c.robot.actuation.items():
            check(len(values)==len(c.robot.joint_names) and all(math.isfinite(v) for v in values),
                  'robot.actuation.'+name,'expected one finite value per joint')
            if name != 'default_q':
                check(all(v >= 0 if name == 'kd' else v > 0 for v in values),'robot.actuation.'+name,'invalid nominal control parameter')
        if c.sim.engine == 'mujoco':
            for name in ('armature','frictionloss'):
                values=c.sim.robot[name]
                check(values is not None and len(values)==len(c.robot.joint_names) and all(math.isfinite(v) and v >= 0 for v in values),
                      'sim.robot.'+name,'expected nonnegative MuJoCo parameters per standard joint')
    for key, allowed in {
        'sim.backend': ('mujoco_warp', 'isaac_physx'),
        'motion.format': ('holomotion_hdf5', 'board_npz'), 'motion.quaternion_order': ('xyzw', 'wxyz'),
        'task.kind': ('reference_tracking',), 'observation.kind': ('reference_proprioception',),
        'observation.history_initialization': ('repeat_first',),
        'action.squash': ('none','tanh'),
        'action.standing_pose_source': ('robot_definition',),
        'action.kind': ('default_pose_scaled_residual', 'reference_pose_scaled_residual','default_pose_residual','reference_residual'), 'action.previous_action': ('executed',),
        'reward.kind': ('reference_tracking', 'go2_mimic', 'zest'), 'network.kind': ('reference_encoder_decoder',),
        'normalization.kind': ('running_mean_variance',), 'normalization.actor_source': ('real_only',),
        'normalization.critic_source': ('algorithm_reference',), 'normalization.update_boundary': ('algorithm_reference',),
        'algorithm.name': ('supermimic', 'reference_ppo'), 'train.resume_mode': ('none','weights_only','episode_boundary'),
        'execution.precision': ('fp32', 'bf16'), 'evaluation.kind': ('full_clip',),
    }.items():
        check(OmegaConf.select(c, key) in allowed, key, 'unsupported value in source migration')
    check(c.motion.quaternion_order == ('wxyz' if c.motion.format == 'board_npz' else 'xyzw'), 'motion.quaternion_order', 'format quaternion order mismatch')
    from rl_infra.environment.robot.control import effective_reference_profile,execution_clip
    try:
        effective=effective_reference_profile(c.robot,c.action)
        if c.robot.keypoint_semantics == 'standard_foot_link_origin_v1':
            check(all(list(c.robot.actuation[key])==effective[key] for key in ('default_q','kp','kd','effort','action_scale')),
                  'robot.actuation','legacy control read aliases must match canonical robot/action fields')
    except ValueError as exc:
        check(False,'robot/action',str(exc))
    actual_clip=execution_clip(c.action)
    check(actual_clip is not None and math.isfinite(actual_clip) and actual_clip>0,'action.clip','positive finite execution clip required')
    if c.action.kind in ('reference_residual','default_pose_residual'):
        check(c.action.execution_clip is None or c.action.execution_clip==c.action.clip,
              'action.execution_clip','legacy clip alias must match action.clip')
        check(c.action.clip is not None and math.isfinite(c.action.clip) and c.action.clip>0,
              'action.clip','tracking canonical modes require an explicit positive execution clip')
    check(c.action.kind != 'reference_pose_scaled_residual' or c.robot.name == 'go2_12dof_reference',
          'action.kind', 'reference residual is the Go2 recipe; preserve the G1 source action contract')
    if c.reward.kind in ('go2_mimic','zest'):
        from rl_infra.config.reward import validate_config
        recipe = c.reward if c.reward.kind == 'zest' else c.reward.mimic
        check(c.robot.name == 'go2_12dof_reference' and recipe is not None,
              'reward', 'Go2 tracking requires Go2 and a ZEST recipe')
        validate_config(recipe)
        check(0 < c.robot.soft_joint_limit_factor <= 1., 'robot.soft_joint_limit_factor', 'expected fraction in (0,1]')
        if recipe.zest.input_semantics == 'control_transition_v1':
            check(c.termination.kind == 'height_tilt_v1' and c.termination.height_error_m == recipe.zest.transition_height_error_m and
                  c.termination.tilt_error == recipe.zest.transition_tilt_error,
                  'reward.zest', 'transition termination must use public termination thresholds')
            check(execution_clip(c.action) == 20., 'action.clip', 'transition reward version requires clip 20')
        check(list(recipe.zest.keybody_names) == profile['tracked_bodies'][1:],
              'reward.zest.keybody_names', 'requires the four feet in SDK order')
        check(recipe.zest.torque_source == 'computed', 'reward.zest.torque_source', 'requires reconstructed PD demand')
        check(all(recipe.terms[k].weight == 0 for k in ('feet_slip','feet_contact_force')),
              'reward.terms', 'contact rewards require measured/predicted contact forces, unavailable in the Warp state')
    else:
        check(c.reward.mimic is None, 'reward.mimic', 'unused nested reward recipe')
    check((c.train.checkpoint is None) == (c.train.resume_mode == 'none'), 'train.checkpoint', 'checkpoint must be selected exactly when a recovery mode is requested')
    check(c.train.resume_mode == 'none' or c.sim.backend == 'mujoco_warp', 'train.resume_mode', 'PhysX recovery is not supported')
    for key in ('encoder_hidden', 'decoder_hidden', 'critic_hidden', 'world_hidden'):
        values = c.network[key]
        check(bool(values) and all(type(v) is int and v > 0 for v in values), 'network.'+key, 'expected positive layer widths')
    if c.reward.kind != 'zest':
        check(math.isfinite(c.reward.soft_limit_factor) and 0 < c.reward.soft_limit_factor <= 1, 'reward.soft_limit_factor', 'expected (0,1]')
        for key in ('body_pos_std', 'body_ori_std', 'body_linvel_std', 'body_angvel_std', 'root_pos_std', 'root_ori_std'):
            check(math.isfinite(c.reward[key]) and c.reward[key] > 0, 'reward.'+key, 'expected positive scale')
        for key in ('action_rate_weight', 'joint_limit_weight'):
            check(math.isfinite(c.reward[key]) and c.reward[key] <= 0, 'reward.'+key, 'expected finite nonpositive penalty weight')
    check(0 <= c.algorithm.gamma < 1 and 0 <= c.algorithm.lam <= 1, 'algorithm.gamma/lam', 'invalid discount or lambda')
    check(math.isfinite(c.algorithm.exploration_std) and c.algorithm.exploration_std >= 0, 'algorithm.exploration_std', 'expected nonnegative finite std')
    a = c.algorithm
    if a.name == 'supermimic':
        for key in ('critic_epochs', 'critic_minibatches', 'lr_decay_updates'):
            check(type(a[key]) is int and a[key] > 0, 'algorithm.'+key, 'expected positive integer')
        check(a.ppo is None and all(a[k] is not None for k in ('world_model', 'replay', 'imagination', 'schedule')), 'algorithm', 'SuperMimic requires model/replay/imagination/schedule, not PPO options')
        for key in ('world_model.rollout_window', 'world_model.batches_per_update', 'world_model.batch_size',
                    'replay.capacity_vector_steps', 'imagination.horizon', 'imagination.batch_size'):
            v = OmegaConf.select(a, key)
            check(type(v) is int and v > 0, 'algorithm.'+key, 'expected positive integer')
        for key in ('warmup_vector_steps', 'world_only_updates'):
            v = a.schedule[key]
            check(type(v) is int and v >= 0, 'algorithm.schedule.'+key, 'expected nonnegative integer')
        try:
            rate = Fraction(a.schedule.updates_per_vector_step)
        except (ValueError, ZeroDivisionError):
            rate = 0
        check(rate > 0, 'algorithm.schedule.updates_per_vector_step', 'expected positive rational rate')
        check(a.replay.capacity_vector_steps > max(c.observation.history_length, a.world_model.rollout_window), 'algorithm.replay.capacity_vector_steps', 'must cover history and model windows')
        check(a.schedule.warmup_vector_steps >= a.world_model.rollout_window, 'algorithm.schedule.warmup_vector_steps', 'must provide a complete fitting window')
        for key in ('height_temperature', 'tilt_temperature'):
            check(math.isfinite(a.imagination[key]) and a.imagination[key] > 0, 'algorithm.imagination.'+key, 'expected positive finite temperature')
        check(c.execution.policy_microbatch <= a.imagination.batch_size, 'execution.policy_microbatch', 'cannot exceed logical imagination batch')
        check(a.imagination.batch_size*a.imagination.horizon % a.critic_minibatches == 0, 'algorithm.critic_minibatches', 'must divide imagined value training population')
    else:
        check(all(a[k] is None for k in ('critic_epochs', 'critic_minibatches', 'lr_decay_updates')), 'algorithm', 'model-based value-update fields do not apply to PPO')
        check(a.ppo is not None and all(a[k] is None for k in ('world_model', 'replay', 'imagination', 'schedule')), 'algorithm', 'PPO requires PPO options, not model-based options')
        for key in ('rollout_steps', 'epochs', 'minibatches'):
            v = a.ppo[key]
            check(type(v) is int and v > 0, 'algorithm.ppo.'+key, 'expected positive integer')
        check(c.train.num_envs*a.ppo.rollout_steps % a.ppo.minibatches == 0, 'algorithm.ppo.minibatches', 'must divide complete rollout')
        check(0 < a.ppo.clip < 1 and math.isfinite(a.ppo.entropy_coefficient) and a.ppo.entropy_coefficient >= 0, 'algorithm.ppo', 'invalid clip or entropy coefficient')
        check(a.exploration_std > 0, 'algorithm.exploration_std', 'PPO Gaussian std must be positive')


def resolved_contract(c):
    """Expose actual layout and normalization differences instead of hiding them."""
    n = len(c.robot.joint_names)
    from rl_infra.environment.robot.control import effective_reference_profile
    profile=effective_reference_profile(c.robot,c.action)
    return {
        'nominal_controls':{k:profile[k] for k in ('default_q','kp','kd','effort','action_scale')},
        'joint_count': len(c.robot.joint_names),
        'actor_observation_dim': 3*n + 6 + 6*int(c.observation.reference_orientation),
        'history_length': c.observation.history_length,
        'goal_dim': (15+2*n)*c.observation.future_frames,
        'action_dim': len(c.robot.joint_names),
        'control_dt': c.sim.control_dt,
        'actor_statistics_boundary': 'real_vector_step' if c.algorithm.name == 'supermimic' else 'rollout_boundary',
        'critic_statistics_source': 'real_start_and_imagined' if c.algorithm.name == 'supermimic' else 'real_rollout',
        'physical_verification': 'not_run',
        'training_implementation': 'mujoco_warp' if c.sim.backend == 'mujoco_warp' else 'not_implemented',
    }


def minimum_motion_frames(c):
    """One full usable window for every configured temporal consumer."""
    a = c.algorithm
    horizon = a.imagination.horizon if a.imagination is not None else 0
    window = a.world_model.rollout_window if a.world_model is not None else 0
    return max(c.observation.history_length + 1, c.observation.future_frames + 2,
               horizon + c.observation.history_length + 2, window + 1)
