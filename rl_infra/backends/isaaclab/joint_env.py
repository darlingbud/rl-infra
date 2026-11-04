"""Direct Isaac Lab joint-reference environment. Import only after AppLauncher."""
from pathlib import Path
import math
import xml.etree.ElementTree as ET

import numpy as np
import torch
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.actuators import IdealPDActuatorCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensor, ContactSensorCfg
import isaaclab.sim as sim
from isaaclab.utils import configclass

from rl_infra.environment.robot.robot_asset import contained
from rl_infra.learning.action.tensor import action_target
from rl_infra.learning.action.residual import standing_pose, history_value
from rl_infra.learning.observation.assembler import ObservationAssembler, reference_state
from rl_infra.learning.observation.spec import widths, layout
from rl_infra.environment.motion.sampling import reference_times, sample_motion_state, clip_batches, merge_clip_batches, motion_end_mask
from rl_infra.environment.motion.transform import align_yaw_offset, apply_transform, identity_yaw_offset
from rl_infra.learning.reward.tracking import TrackingState, evaluate as zest_reward
from rl_infra.environment.motion.loop import effective_loop, runtime_reference_arrays
from rl_infra.learning.metrics.tracking import RolloutMetrics
from rl_infra.environment.robot.quaternion import orientation_error_squared
from rl_infra.environment.robot.auxiliary import episode_measurement
from rl_infra.config.reward import tracking_names
from rl_infra.learning.initialization.sampling import episode_similarity


@configclass
class JointEnvCfg(DirectRLEnvCfg):
    robot_cfg: ArticulationCfg = None


def environment_config(c, asset, asset_path, motion, cache):
    # Rewrite a run-local copy so package:// mesh resolution is independent of ROS/cwd.
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=False)
    tree = ET.parse(contained(asset_path.parent, asset['entrypoint']))
    prefix = f"package://{asset['package_name']}/"
    for mesh in tree.getroot().iter('mesh'):
        mesh.attrib['filename'] = str(contained(asset_path.parent, mesh.attrib['filename'][len(prefix):]))
    adapted = cache/'sim.robot.urdf'
    tree.write(adapted, encoding='utf-8', xml_declaration=True)
    names = motion.arrays['joint_names'].tolist()
    from rl_infra.environment.robot.gains import actuator_gain, effort_limits
    kp, kd = actuator_gain(c.robot.stiffness,names), actuator_gain(c.robot.damping,names)
    effort = dict(zip(names,effort_limits(c.robot,asset,names)))
    armature = (None if c.sim.robot.armature is None else
                actuator_gain(c.sim.robot.armature,names,allow_zero=True))
    # 注意单位：IsaacLab 的 friction 是**无量纲**的静摩擦系数（见 IdealPDActuatorCfg 文档：
    # 它与"父子体之间传递的空间力"相乘得到最大静摩擦），所以接的是 joint_friction_coeff
    # （系数，scripts/physx_mu_from_motion.py 标定），而不是 N·m 的 joint_friction。
    coeff = actuator_gain(c.sim.robot.models.isaaclab.joint_friction_coeff,names,allow_zero=True)
    actuator = IdealPDActuatorCfg(joint_names_expr=names, stiffness=kp, damping=kd,
        friction=coeff, dynamic_friction=0.0, viscous_friction=0.0, armature=armature,
        effort_limit=effort,
        velocity_limit={n:asset['joints'][n]['velocity'] for n in names},
        effort_limit_sim=effort,
        velocity_limit_sim={n:asset['joints'][n]['velocity'] for n in names})
    if c.robot.actuator_kind == 'unitree_go2':
        from rl_infra.backends.isaaclab.actuator import Go2ActuatorCfg
        actuator = Go2ActuatorCfg(joint_names_expr=names,stiffness=kp,damping=kd,
            friction=coeff,dynamic_friction=0.0,viscous_friction=0.0,
            armature=armature,**dict(c.robot.torque_speed))
    material = sim.RigidBodyMaterialCfg(static_friction=c.sim.friction,dynamic_friction=c.sim.friction,
        friction_combine_mode=c.sim.material_combine_mode,restitution_combine_mode=c.sim.material_combine_mode)
    rigid = None
    if c.sim.robot.models.isaaclab.mimic_rigid_properties:
        rigid = sim.RigidBodyPropertiesCfg(disable_gravity=False,retain_accelerations=False,
            linear_damping=0.,angular_damping=0.,max_linear_velocity=1000.,max_angular_velocity=1000.,
            max_depenetration_velocity=1.)
    robot = ArticulationCfg(
        prim_path='/World/envs/env_.*/Robot',
        soft_joint_pos_limit_factor=c.robot.soft_joint_limit_factor,
        spawn=sim.UrdfFileCfg(asset_path=str(adapted), usd_dir=str(cache/'usd'), fix_base=c.sim.robot.models.isaaclab.fix_base,
                             activate_contact_sensors=True,
                             replace_cylinders_with_capsules=c.sim.robot.models.isaaclab.replace_cylinders_with_capsules,
                             rigid_props=rigid,
                             root_link_name=asset['base_body_name'], merge_fixed_joints=c.sim.robot.models.isaaclab.merge_fixed_joints,
                             joint_drive=sim.UrdfConverterCfg.JointDriveCfg(
                                 gains=sim.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)),
                             articulation_props=sim.ArticulationRootPropertiesCfg(
                                 enabled_self_collisions=c.sim.robot.models.isaaclab.self_collisions,
                                 solver_position_iteration_count=c.sim.solver_position_iterations,
                                 solver_velocity_iteration_count=c.sim.solver_velocity_iterations)),
        init_state=ArticulationCfg.InitialStateCfg(joint_pos={n: float(motion.arrays['joint_pos'][0,i]) for i,n in enumerate(names)}),
        actuators={'joints': actuator})
    return JointEnvCfg(decimation=c.sim.decimation, episode_length_s=c.task.episode_length_s,
        action_space=len(names), observation_space=layout(c.observation,'actor',
            widths(len(names),len(c.robot.keybody_names),0,0,len(c.observation.future_reference_offsets),len(tracking_names(c.reward))))['dimension'],
        # Critic width is resolved after PhysX loads the articulation.
        state_space=0,
        seed=c.train.seed, robot_cfg=robot,
        scene=InteractiveSceneCfg(num_envs=c.train.num_envs, env_spacing=c.sim.env_spacing, replicate_physics=True),
        sim=sim.SimulationCfg(dt=c.sim.dt, render_interval=c.sim.decimation, device=c.machine.device,
            physics_material=material if c.sim.robot.models.isaaclab.mimic_rigid_properties else sim.RigidBodyMaterialCfg(),
            physx=sim.PhysxCfg(gpu_max_rigid_patch_count=c.sim.gpu_max_rigid_patch_count)))


class JointReferenceEnv(DirectRLEnv):
    def _configure_gym_env_spaces(self):
        c = self.project_config
        self.observation_sizes = widths(len(self.motion.arrays['joint_names']),len(c.robot.keybody_names),
            len(self.robot.body_names),self.robot.root_physx_view.max_shapes,len(c.observation.future_reference_offsets),len(tracking_names(c.reward)))
        self.cfg.observation_space = layout(c.observation,'actor',self.observation_sizes)['dimension']
        self.cfg.state_space = layout(c.observation,'critic',self.observation_sizes)['dimension']
        super()._configure_gym_env_spaces()

    def __init__(self, cfg, project_config, motion, asset, rerun_options=None, *, evaluation_start_frames=None):
        self.project_config, self.motion, self.asset = project_config, motion, asset
        self.is_yaw_turn = project_config.task.provider == 'commanded_yaw_turn'
        self.training_iteration = 0
        self.collection_observer = None
        super().__init__(cfg)
        c = project_config
        # Resolve structured reward config once; OmegaConf lookups/interpolation
        # are not part of a control step. Keep the original config for snapshots.
        from omegaconf import OmegaConf
        self.reward_config = OmegaConf.to_object(c.reward)
        self.termination_settings = OmegaConf.to_object(c.termination)
        self.public_termination = c.termination.kind == 'height_tilt_v1'
        names = motion.arrays['joint_names'].tolist()
        from rl_infra.learning.action.scale import resolve_scale
        self.action_scale = torch.as_tensor(resolve_scale(c.action.scale,names),device=self.device,dtype=torch.float32)
        if set(names) != set(self.robot.joint_names):
            raise ValueError('Loaded articulation joints differ from motion/asset interface')
        self.joint_ids = [self.robot.joint_names.index(n) for n in names]
        # 多条轨迹：库把各条轨迹的参考数组首尾拼接成一张表（联合帧空间），每条 env 在 reset
        # 时锁定一条轨迹，之后只在自己那条轨迹内推进（与 MimicKit 的 motion_id 锁定一致）。
        # 采样时按轨迹切开再用单轨迹采样函数，所以插值不会跨过轨迹边界。
        self.library = motion
        self.clip_layout = motion.layout()
        self.total_frames = motion.frame_count
        self.evaluation_start_frames = None
        if evaluation_start_frames is not None:
            if c.initialization.start_mode != 'first':
                raise ValueError('Fixed evaluation starts require start_mode=first')
            starts=torch.as_tensor(evaluation_start_frames,device=self.device,dtype=torch.long)
            if starts.shape != (self.num_envs,) or not bool(((starts >= 0)&(starts < self.total_frames)).all()):
                raise ValueError('One valid reference frame per evaluation environment required')
            self.evaluation_start_frames=starts
        self.reference = {key: torch.cat([torch.tensor(np.array(clip.arrays[key]), device=self.device,
                                                       dtype=torch.float32)
                                          for clip in motion.clips], dim=0)
                          for key in ('joint_pos','joint_vel','body_pos_w','body_quat_w',
                                      'body_lin_vel_w','body_ang_vel_w','contact_state')}
        self.metadata = motion.metadata(self.device)
        # 逐轨迹常量都用张量：它们要拿 CUDA 上的轨迹/帧号来索引（numpy 数组索引 CUDA 张量会报错）。
        self.clip_starts = self.metadata['clip_starts']
        self.clip_frame_counts = self.metadata['frame_counts']
        self.clip_period_s = self.metadata['period_s']
        self.clip_periodic = self.metadata['periodic']
        self.base_index = motion.arrays['body_names'].tolist().index(asset['base_body_name'])
        self.frames = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)      # 轨迹内帧号
        self.clip_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)    # 锁定的轨迹
        self.global_frames = self.frames.clone()                                           # 联合帧号
        self.sample_dt = 1./float(motion.arrays['fps'])
        # 单值 frame_count 仍然保留：给与"哪条轨迹"无关的消费者（例如 foot amplitude 的帧空间上界）。
        self.frame_count = int(max(self.clip_layout))
        self.metrics = RolloutMetrics()
        self.diagnostics_enabled = (any(s.enabled for s in c.logging.values())
                                    or c.collection.enabled)
        self.metric_steps = torch.zeros(self.num_envs,device=self.device,dtype=torch.long)
        self.metric_returns = torch.zeros(self.num_envs,device=self.device) if self.diagnostics_enabled else None
        self.metric_worst_foot = torch.zeros(self.num_envs,device=self.device) if self.diagnostics_enabled else None
        self.adaptive_sampler = None
        self.rsi = c.initialization
        self.rsi_start_frames = self.frames.clone()          # 轨迹内帧号（相位时钟）
        self.rsi_start_global = self.frames.clone()          # 联合帧号（自适应桶的覆盖统计）
        # 多轨迹接续（motion.chain）：一条播完后把下一条的起点位姿对齐到机器人当前 base 位姿，
        # 机器人不被瞬移。默认 none = 每条 episode 只播一条；每段有自己的一套 (rsi_start_*,
        # metric_steps 作为"段内时钟")，整段的锚定在换轨/重置时确定。
        self.chain = c.motion.chain
        self.anchor_yaw, self.anchor_offset = identity_yaw_offset(self.num_envs, self.device)
        self.rsi_similarity_sum = torch.zeros(self.num_envs,device=self.device)
        if self.rsi.start_mode == 'adaptive':
            from rl_infra.learning.initialization.sampling import AdaptiveFrameSampler, TrackingSimilarity
            # 分桶的帧空间 = 所有轨迹的联合帧空间（这就是"RSI 采样范围 = 全部轨迹"）。
            self.adaptive_sampler = AdaptiveFrameSampler(self.clip_layout,float(motion.arrays['fps']),self.rsi,self.device)
            self.tracking_similarity = TrackingSimilarity(self.reward_config,self.step_dt)
        self.raw = torch.zeros(self.num_envs, len(names), device=self.device)
        self.previous = self.raw.clone()
        self.target = self.raw.clone()
        self.lower = torch.tensor([asset['joints'][n]['lower'] for n in names], device=self.device)
        self.upper = torch.tensor([asset['joints'][n]['upper'] for n in names], device=self.device)
        center = (self.lower+self.upper)/2
        half = (self.upper-self.lower)/2*c.robot.soft_joint_limit_factor
        self.action_lower,self.action_upper = center-half,center+half
        from rl_infra.environment.robot.gains import effort_limits
        self.effort = torch.tensor(effort_limits(c.robot,asset,names), device=self.device)
        self.transition_reward = (self.reward_config.zest is not None and
                                  self.reward_config.zest.input_semantics == 'control_transition_v1')
        if self.transition_reward:
            if c.action.squash != 'none' or c.action.clip != 20. or c.action.clip_target_to_limits:
                raise ValueError('control_transition_v1 requires unsquashed residual clip 20 and unprojected PD target')
            from rl_infra.environment.robot.gains import resolve_gain
            self.transition_kp = torch.as_tensor(resolve_gain(c.robot.stiffness,names),device=self.device)
            self.transition_kd = torch.as_tensor(resolve_gain(c.robot.damping,names),device=self.device)
        self.actuator_limit_buffer = torch.zeros_like(self.robot.data.computed_torque)
        torque_term = self.reward_config.terms.get('joint_torque_limit')
        self.use_actuator_reward_limit = bool(torque_term and torque_term.parameters.get('limit_source') == 'actuator')
        self.keybody_ids, self.reference_keybody_ids = [], []
        self.reference_keybody_contact_ids = []
        self.foot_ids = [self.robot.body_names.index(n) for n in c.task.foot_names]
        self.reference_foot_ids = [motion.arrays['body_names'].tolist().index(n) for n in c.task.foot_names]
        from rl_infra.learning.metrics.foot_amplitude import FootAmplitude
        self.foot_amplitude = (FootAmplitude(self.num_envs,len(self.foot_ids),self.frame_count,self.device,
                                            c.evaluation.foot_amplitude_axes)
                               if self.diagnostics_enabled and not self.is_yaw_turn else None)
        self.reward_keybody_names = (list(c.task.foot_names) if self.is_yaw_turn
                                     else list(c.reward.zest.keybody_names))
        self.keybody_ids = [self.robot.body_names.index(n) for n in self.reward_keybody_names]
        self.reference_keybody_ids = [motion.arrays['body_names'].tolist().index(n) for n in self.reward_keybody_names]
        self.reference_keybody_contact_ids = [motion.arrays['contact_names'].tolist().index(n) for n in self.reward_keybody_names]
        self.reward_contact_ids = [self.foot_contact.body_names.index(n) for n in self.reward_keybody_names]
        # AMP：判别输入历史 + 本 rollout 的逐帧判别输入（MimicKit amp_env 的两级缓冲）。
        self.disc_history = None
        self.disc_rollout = None
        self.amp_joint_axes = None
        if c.algorithm.name == 'amp_ppo':
            from rl_infra.learning.amp.expert import joint_axes_from_names
            from rl_infra.learning.amp.rollout import DiscObsHistory, RolloutDiscObservations
            self.amp_joint_axes = joint_axes_from_names(names)
            self.disc_history = DiscObsHistory(self.num_envs, c.amp.num_obs_steps,
                                               num_joints=len(self.joint_ids),
                                               num_key_bodies=len(self.keybody_ids),
                                               joint_axes=self.amp_joint_axes, device=self.device,
                                               control_dt=self.step_dt,
                                               duration_time=c.amp.duration_time,
                                               global_obs=c.amp.global_obs,
                                               root_height_obs=c.amp.root_height_obs,
                                               dof_vel_obs=c.amp.dof_vel_obs)
            self.disc_rollout = RolloutDiscObservations()
        # Binary contact validation is performed once during preflight.
        self.observation_assembler = ObservationAssembler(c.observation,self.observation_sizes,self.num_envs,self.device)
        self.tracking_names = tracking_names(self.reward_config)
        self.tracking_rewards = torch.ones(self.num_envs,len(self.tracking_names),device=self.device)
        self.command_target_yaw = torch.zeros(self.num_envs,device=self.device)
        self.command_anchor_xy = torch.zeros(self.num_envs,2,device=self.device)
        self.command_success_steps = torch.zeros(self.num_envs,dtype=torch.long,device=self.device)
        self._observation_step = -1
        self._cached_obs = None
        # Even nominal playback exposes actual physical parameters to the Critic.
        from rl_infra.backends.isaaclab.domain_randomization import DomainRandomization
        self.dr = DomainRandomization(self)
        self.assistance = None
        if c.assistive_wrench.enabled:
            from rl_infra.backends.isaaclab.assistive_wrench import AssistiveWrench
            self.assistance = AssistiveWrench(self)
        self.zero_assistance = None
        if self.assistance is None and any(n.startswith('assistive_') for n in c.observation.critic_terms):
            self.zero_assistance = torch.zeros(self.num_envs,7,device=self.device)
        self.rerun_observer = None
        if rerun_options is not None:
            from rl_infra.backends.isaaclab.rerun_observer import RerunTrainingObserver
            self.rerun_observer = RerunTrainingObserver(self,**rerun_options)

    def _setup_scene(self):
        c = self.project_config
        self.robot = Articulation(self.cfg.robot_cfg)
        # Offline static cuboid: no Nucleus/remote ground USD request.
        ground_size = max(c.sim.ground_size, math.ceil(math.sqrt(c.train.num_envs))*c.sim.env_spacing+2)
        ground = sim.CuboidCfg(size=(ground_size,ground_size,0.1),
                   collision_props=sim.CollisionPropertiesCfg(),
                   visual_material=sim.PreviewSurfaceCfg(diffuse_color=(0.45,0.45,0.45), roughness=0.8),
                   physics_material=sim.RigidBodyMaterialCfg(static_friction=c.sim.friction, dynamic_friction=c.sim.friction,
                       friction_combine_mode=c.sim.material_combine_mode,restitution_combine_mode=c.sim.material_combine_mode))
        height = self.motion.manifest['environment']['ground_height_m']
        ground.func('/World/Ground', ground, translation=(0.,0.,height-0.05))
        # Offline neutral lighting. A visible untextured dome washes out the sky.
        # Visual only: preserve ground collision geometry and physics material.
        light = sim.DistantLightCfg(color=(0.75,0.75,0.75), intensity=800.0)
        light.func('/World/light', light)
        sky_light = sim.DomeLightCfg(color=(0.13,0.13,0.13), intensity=200.0,
                                     visible_in_primary_ray=False)
        sky_light.func('/World/skyLight', sky_light)
        self.scene.clone_environments(copy_from_source=False)
        self.scene.filter_collisions(global_prim_paths=['/World/Ground'])
        self.scene.articulations['robot'] = self.robot
        self.base_contact = ContactSensor(ContactSensorCfg(
            prim_path=f'/World/envs/env_.*/Robot/{self.asset["base_body_name"]}',
            history_length=1, update_period=0.0))
        self.scene.sensors['base_contact'] = self.base_contact
        self.foot_contact = ContactSensor(ContactSensorCfg(
            prim_path='/World/envs/env_.*/Robot/.*_foot', history_length=1, update_period=0.0))
        self.scene.sensors['foot_contact'] = self.foot_contact

    def _pre_physics_step(self, actions):
        if self.transition_reward:
            self.transition_previous_qd = self.robot.data.joint_vel[:,self.joint_ids].clone()
        if self.is_yaw_turn:
            self.previous.copy_(history_value(self.raw,self.project_config.action))
            self.raw.copy_(actions)
            baseline = standing_pose(self.project_config.robot,self.robot.data.default_joint_pos[:,self.joint_ids])
            self.target = action_target(self.raw,baseline,self.project_config.action,
                                        self.action_lower,self.action_upper,scale=self.action_scale)
            self.dr.step()
            return
        # The action applies over [t,t+dt]; its residual baseline and subsequent
        # reward both target t+dt. Observation preview offsets are relative to t.
        times = reference_times(self.rsi_start_frames*self.sample_dt,self.metric_steps,[1],
            self.step_dt,self.project_config.task.episode_length_s,
            self.clip_period_s[self.clip_ids][:,None],
            periodic=self.clip_periodic[self.clip_ids][:,None],sample_dt=self.sample_dt)[:,0]
        reference = {}
        for _, mask, clip_reference in clip_batches(self.reference,self.clip_ids,self.clip_starts,self.clip_layout):
            merge_clip_batches(reference,mask,
                               sample_motion_state(clip_reference,times[mask],self.sample_dt))
        self.step_reference = apply_transform(reference, self.anchor_yaw,
                                              self.anchor_offset)
        self.frames = (times/self.sample_dt).floor().long().clamp(max=self.clip_frame_counts[self.clip_ids]-1)
        self.global_frames = self.clip_starts[self.clip_ids]+self.frames
        self.previous.copy_(history_value(self.raw,self.project_config.action))
        self.raw.copy_(actions)
        baseline = (standing_pose(self.project_config.robot,self.robot.data.default_joint_pos[:,self.joint_ids])
                    if self.project_config.action.kind == 'default_pose_residual'
                    else self.step_reference['joint_pos'])
        self.target = action_target(self.raw, baseline,
                                    self.project_config.action, self.action_lower, self.action_upper, scale=self.action_scale)
        self.dr.step()
        if self.assistance is not None:
            self.assistance.step(times)

    def set_training_iteration(self, iteration):
        self.training_iteration = iteration

    def _apply_action(self):
        self.robot.set_joint_position_target(self.target, joint_ids=self.joint_ids)

    def _get_dones(self):
        if self.is_yaw_turn:
            from rl_infra.environment.task.yaw_turn import evaluate_termination
            data,c = self.robot.data,self.project_config.task
            reasons = evaluate_termination(data.root_link_pos_w,data.root_link_quat_w,
                self.base_contact.data.net_forces_w,data.root_link_lin_vel_w,
                self.command_anchor_xy,c)
            failed = torch.stack(list(reasons.values())).any(0)
            timeout = self.episode_length_buf >= self.max_episode_length
            self._metric_failed,self._metric_timeout = failed,timeout
            self._termination_reasons = reasons
            if self.diagnostics_enabled:
                done=failed|timeout
                self.metrics.add('Episode/completed_count',done,mode='sum')
                for name,mask in reasons.items():
                    self.metrics.add(f'Termination/{name}_episode_fraction',mask[done])
                self.metrics.add('Termination/failure_episode_fraction',failed[done])
            return failed,timeout
        from rl_infra.environment.task.motion_tracking import evaluate_termination
        c = self.project_config.task
        data, ref = self.robot.data, self.step_reference
        if self.public_termination:
            from rl_infra.environment.task.motion_tracking import tracking_geometry
            errors,self.foot_error_vector = tracking_geometry(data.root_link_pos_w,
                ref['body_pos_w'][:,self.base_index]+self.scene.env_origins,
                data.root_link_quat_w,ref['body_quat_w'][:,self.base_index],
                data.body_link_pos_w[:,self.foot_ids],
                ref['body_pos_w'][:,self.reference_foot_ids]+self.scene.env_origins[:,None,:])
            from types import SimpleNamespace
            from rl_infra.environment.task.termination import failure_reasons
            current = SimpleNamespace(base_pos_w=data.root_link_pos_w,base_quat_w=data.root_link_quat_w)
            reference = SimpleNamespace(base_pos_w=ref['body_pos_w'][:,self.base_index]+self.scene.env_origins,
                                        base_quat_w=ref['body_quat_w'][:,self.base_index])
            shared_reasons = failure_reasons(current,reference,self.termination_settings)
            reasons = shared_reasons
        else:
            reasons,errors,self.foot_error_vector = evaluate_termination(
                data.root_link_pos_w,ref['body_pos_w'][:,self.base_index]+self.scene.env_origins,
                data.root_link_quat_w,ref['body_quat_w'][:,self.base_index],
                data.body_link_pos_w[:,self.foot_ids],
                ref['body_pos_w'][:,self.reference_foot_ids]+self.scene.env_origins[:,None,:],
                self.base_contact.data.net_forces_w,data.root_link_lin_vel_w,c)
        failed = torch.stack(list(reasons.values())).any(dim=0)
        timeout = self.episode_length_buf >= self.max_episode_length
        # 逐 env：闭合轨迹环绕、一次性轨迹播到末帧结束；库里混着两种也不会互相带偏。
        clip_end = motion_end_mask(self.frames, self.clip_ids, self.clip_frame_counts,
                                   self.clip_periodic,
                                   terminate_at_motion_end=c.terminate_at_motion_end)
        if self.chain == 'none':
            timeout |= clip_end
        # 接续模式下 clip_end 不是结束，而是"该换下一条轨迹"：换轨在 reward 尾部执行（不重置机器人）。
        self._metric_failed,self._metric_timeout = failed,timeout
        self._termination_reasons = reasons
        done = failed | timeout
        if self.diagnostics_enabled:
            self.metrics.add('Episode/completed_count',done,mode='sum')
            for name,mask in reasons.items():
                self.metrics.add(f'Termination/{name}_episode_fraction',mask[done])
            self.metrics.add('Termination/failure_episode_fraction',failed[done])
        return failed, timeout

    def _get_rewards(self):
        self._update_amp_disc_obs()
        if self.is_yaw_turn:
            return self._get_yaw_turn_rewards()
        config = self.reward_config
        components = {}
        if self.diagnostics_enabled:
            for name,value in self.foot_amplitude.update(
                    self.robot.data.body_link_pos_w[:,self.foot_ids],
                    self.step_reference['body_pos_w'][:,self.reference_foot_ids]+self.scene.env_origins[:,None,:]).items():
                self.metrics.add(name,value)
        data, ref = self.robot.data, self.step_reference
        current = TrackingState(
            base_pos_w=data.root_link_pos_w,
            base_quat_w=data.root_link_quat_w,
            base_ang_vel_w=data.root_link_ang_vel_w,
            base_lin_vel_w=data.root_link_lin_vel_w,
            joint_pos=data.joint_pos[:,self.joint_ids],
            keybody_pos_w=data.body_link_pos_w[:,self.keybody_ids],
            keybody_quat_w=data.body_link_quat_w[:,self.keybody_ids],
            joint_vel=data.joint_vel[:,self.joint_ids])
        reference = TrackingState(
            base_pos_w=ref['body_pos_w'][:,self.base_index]+self.scene.env_origins,
            base_quat_w=ref['body_quat_w'][:,self.base_index],
            base_ang_vel_w=ref['body_ang_vel_w'][:,self.base_index],
            base_lin_vel_w=ref['body_lin_vel_w'][:,self.base_index],
            joint_pos=ref['joint_pos'],
            keybody_pos_w=ref['body_pos_w'][:,self.reference_keybody_ids]+self.scene.env_origins[:,None,:],
            keybody_quat_w=ref['body_quat_w'][:,self.reference_keybody_ids],
            joint_vel=ref['joint_vel'],
            keybody_contact=ref['contact_state'][:,self.reference_keybody_contact_ids])
        torque = data.computed_torque if config.zest.torque_source == 'computed' else data.applied_torque
        effort_limit = self.effort
        if self.use_actuator_reward_limit and not self.transition_reward:
            for actuator in self.robot.actuators.values():
                limit = (actuator.available_effort if hasattr(actuator,'available_effort')
                         else actuator.effort_limit)
                self.actuator_limit_buffer[:,actuator.joint_indices] = limit
            effort_limit = self.actuator_limit_buffer[:,self.joint_ids]
        if self.transition_reward:
            from rl_infra.learning.reward.control_transition import evaluate_transition
            effort_limit = self.effort
            result, components, self.tracking_rewards = evaluate_transition(current,reference,
                history_value(self.raw,self.project_config.action),self.previous,self.transition_previous_qd,self.target,self.transition_kp,
                self.transition_kd,self.effort,self.action_lower,self.action_upper,config,self.step_dt,termination=self.termination_settings)
        else:
            result, components, self.tracking_rewards = zest_reward(current, reference, history_value(self.raw,self.project_config.action), self.previous,
                     data.joint_acc[:,self.joint_ids], torque[:,self.joint_ids],
                     self.action_lower, self.action_upper, -effort_limit, effort_limit, self.reset_terminated, config, self.step_dt,
                     foot_velocity_w=data.body_link_lin_vel_w[:,self.keybody_ids],
                     contact_force_w=self.foot_contact.data.net_forces_w[:,self.reward_contact_ids],
                     selected_tracking=self.tracking_names)
        if self.diagnostics_enabled:
            for name,value in components.items():
                self.metrics.add(f'Reward/{config.kind}/{name}',value)
            from rl_infra.learning.metrics.physical_tracking import errors
            for name, value in errors(current, reference).items():
                self.metrics.add(f'Tracking/physical_tracking_v1/{name}', value)
            world_foot_error = torch.linalg.vector_norm(current.keybody_pos_w-reference.keybody_pos_w,dim=-1)
            foot_error = self.foot_error_vector.norm(dim=-1)
            if self.project_config.task.foot_metric_frame != 'world':
                self.metrics.add('Tracking/foot_world_position_rms_m',world_foot_error,mode='rms')
            self.metrics.add('Tracking/foot_position_rms_m',foot_error,mode='rms')
            self.metric_worst_foot.copy_(torch.maximum(self.metric_worst_foot,foot_error.max(dim=-1).values))
            tracking_errors = {
                'base_position_m':(current.base_pos_w-reference.base_pos_w).norm(dim=-1),
                'base_orientation_rad':orientation_error_squared(current.base_quat_w,reference.base_quat_w).sqrt(),
                'base_linear_velocity_m_s':(current.base_lin_vel_w-reference.base_lin_vel_w).norm(dim=-1),
                'base_angular_velocity_rad_s':(current.base_ang_vel_w-reference.base_ang_vel_w).norm(dim=-1),
                'joint_position_rms_rad':current.joint_pos-reference.joint_pos,
                'joint_velocity_rms_rad_s':current.joint_vel-reference.joint_vel}
            for name,error in tracking_errors.items():
                self.metrics.add(f'Tracking/{name}',error,mode='rms' if 'rms' in name else 'mean')
            self.metrics.add('Tracking/base_position_max_m',tracking_errors['base_position_m'],mode='max')
            self.metrics.add('Tracking/base_orientation_max_rad',tracking_errors['base_orientation_rad'],mode='max')
            for index,name in enumerate(self.reward_keybody_names):
                self.metrics.add(f'Tracking/{name}_position_error_m',foot_error[:,index])
            self.metrics.add('Tracking/all_feet_within_2cm_fraction',(foot_error <= .02).all(-1))
        if self.diagnostics_enabled:
            self.metrics.add('Reward/total_per_step',result)
            if self.assistance is not None:
                self.metrics.add('Assistance/beta',self.assistance.beta)
                self.metrics.add('Assistance/force_norm_n',self.assistance.force.norm(dim=-1))
                self.metrics.add('Assistance/torque_norm_nm',self.assistance.torque.norm(dim=-1))
            residual = torch.tanh(self.raw) if self.project_config.action.squash == 'tanh' else self.raw
            if self.project_config.action.squash == 'tanh':
                self.metrics.add('Control/squash_saturation_fraction',residual.abs() >= .95)
            self.metrics.add('Control/residual_abs_rad',residual.abs()*self.action_scale)
            self.metrics.add('Control/joint_target_limit_fraction',(self.target <= self.action_lower+1e-6) | (self.target >= self.action_upper-1e-6))
            demand = self.robot.data.computed_torque[:,self.joint_ids]
            self.metrics.add('Control/torque_limit_fraction',demand.abs() > effort_limit)
        self.metric_steps += 1
        if self.diagnostics_enabled:
            self.metric_returns += result
        if self.rerun_observer is not None:
            self.rerun_observer.log(self)
        episode_end = self._metric_failed | self._metric_timeout
        segment_end = episode_end
        if self.chain != 'none':
            # 接续模式：播到本段末尾也算"这一段结束"，参与 RSI 覆盖统计，然后换轨。
            segment_end = segment_end | motion_end_mask(
                self.frames, self.clip_ids, self.clip_frame_counts, self.clip_periodic,
                terminate_at_motion_end=False)
        ids = segment_end.nonzero().flatten()
        if self.adaptive_sampler is not None:
            self.rsi_similarity_sum += self.tracking_similarity(components)
            motion_steps = None
            clip_frames = self.clip_frame_counts[self.clip_ids[ids]]
            clip_periodic = self.clip_periodic[self.clip_ids[ids]]
            if not bool(clip_periodic.all()) or self.project_config.task.terminate_at_motion_end:
                remaining_frames = clip_frames-1-self.rsi_start_frames[ids]
                # Starting on the last frame wraps on the first action;
                # the next terminal last frame is one full cycle away (闭合轨迹才有环绕).
                remaining_frames = torch.where(clip_periodic & (remaining_frames == 0),
                                               clip_frames, remaining_frames)
                motion_steps = torch.ceil(remaining_frames
                                         * (self.sample_dt/self.step_dt)).long()
            similarity = episode_similarity(
                self.rsi_similarity_sum[ids], self.metric_steps[ids],
                self.episode_length_buf[ids], self.max_episode_length,
                motion_steps=motion_steps)
            # 记录的是联合帧号：分桶是按"所有轨迹拼起来的帧空间"划分的。
            self.adaptive_sampler.record(self.rsi_start_global[ids],similarity)
            if self.diagnostics_enabled:
                self.metrics.add('Sampling/episode_similarity',similarity)
        if self.chain != 'none':
            # 只对"本段播完但这一集还没结束"的 env 换轨；失败/超时的照常走自动重置。
            switching = (segment_end & ~episode_end).nonzero().flatten()
            if switching.numel():
                self._switch_clip(switching)
        if self.diagnostics_enabled:
            self.metrics.add('Episode/duration_s',self.metric_steps[ids]*self.step_dt)
            self.metrics.add('Episode/return',self.metric_returns[ids])
            self.metrics.add('Episode/worst_foot_error_m',self.metric_worst_foot[ids])
        if self.collection_observer is not None:
            # DirectRLEnv resets after rewards; capture the actual terminal state
            # here, before either reference advancement or automatic reset.
            self.collection_observer.post_physics(self, result, components)
        return result

    def _get_yaw_turn_rewards(self):
        from rl_infra.learning.reward.yaw_turn import evaluate_reward
        data = self.robot.data
        torque = data.computed_torque[:,self.joint_ids]
        result,components,error,_ = evaluate_reward(
            root_pos=data.root_link_pos_w,root_quat=data.root_link_quat_w,
            root_ang_vel_b=data.root_link_ang_vel_b,root_lin_vel_b=data.root_link_lin_vel_b,
            gravity_b=data.projected_gravity_b,anchor_xy=self.command_anchor_xy,
            target_yaw=self.command_target_yaw,raw_action=self.raw,previous_action=self.previous,
            torque=torque,foot_velocity_w=data.body_link_lin_vel_w[:,self.keybody_ids],
            contact_force_w=self.foot_contact.data.net_forces_w[:,self.reward_contact_ids],
            config=self.reward_config,command=self.project_config.task.command)
        success_cfg = self.project_config.task.success
        within = ((error.abs() <= math.radians(float(success_cfg.yaw_error_deg)))
                  & (data.root_link_ang_vel_b[:,2].abs() <= float(success_cfg.yaw_rate_rad_s)))
        self.command_success_steps = torch.where(within,self.command_success_steps+1,
                                                 torch.zeros_like(self.command_success_steps))
        success_steps = max(1,math.ceil(float(success_cfg.hold_s)/self.step_dt))
        success = self.command_success_steps >= success_steps
        if self.diagnostics_enabled:
            for name,value in components.items(): self.metrics.add(f'Reward/yaw_turn/{name}',value)
            self.metrics.add('Task/yaw_error_deg',error.abs()*180/math.pi)
            self.metrics.add('Task/anchor_drift_m',(data.root_link_pos_w[:,:2]-self.command_anchor_xy).norm(dim=-1))
            self.metrics.add('Task/success_fraction',success)
            self.metrics.add('Reward/total_per_step',result)
            self.metric_returns += result
        self.metric_steps += 1
        if bool(self.project_config.task.command.resample_on_success) and success.any():
            self._reset_yaw_command(success.nonzero().flatten())
        if self.rerun_observer is not None: self.rerun_observer.log(self)
        ids=(self._metric_failed|self._metric_timeout).nonzero().flatten()
        if self.diagnostics_enabled:
            self.metrics.add('Episode/duration_s',self.metric_steps[ids]*self.step_dt)
            self.metrics.add('Episode/return',self.metric_returns[ids])
        if self.collection_observer is not None:
            self.collection_observer.post_physics(self,result,components)
        return result

    def _get_observations(self):
        if self._observation_step == self.common_step_counter:
            return self._cached_obs
        from rl_infra.environment.robot.quaternion import conjugate, rotate
        c, data = self.project_config, self.robot.data
        inverse = conjugate(data.root_link_quat_w)
        body_inverse = inverse[:,None,:].expand(-1,len(self.keybody_ids),-1)
        state = {
            'torso_ang_vel_b':data.root_link_ang_vel_b,
            'torso_gravity_b':data.projected_gravity_b,
            'joint_pos':data.joint_pos[:,self.joint_ids],
            'joint_vel':data.joint_vel[:,self.joint_ids],
            'last_action':history_value(self.raw,self.project_config.action),
        }
        if self.is_yaw_turn:
            from rl_infra.environment.task.yaw_turn import command_state
            error,_ = command_state(data.root_link_quat_w,self.command_target_yaw,
                c.task.command.turn_rate_max_rad_s,c.task.command.yaw_rate_gain)
            displacement = data.root_link_pos_w[:,:2]-self.command_anchor_xy
            displacement3 = torch.cat((displacement,torch.zeros(self.num_envs,1,device=self.device)),dim=-1)
            local_displacement = rotate(inverse,displacement3)[:,:2]
            state.update(command_yaw_error_sin=torch.sin(error)[:,None],
                         command_yaw_error_cos=torch.cos(error)[:,None],
                         command_turn_rate_limit=torch.full((self.num_envs,1),
                             float(c.task.command.turn_rate_max_rad_s),device=self.device))
            actor=self.dr.actor_state(state)
            state=dict(state)
            state.update(command_yaw_error_sin_gt=torch.sin(error)[:,None],
                         command_yaw_error_cos_gt=torch.cos(error)[:,None],
                         command_anchor_displacement_b=local_displacement,
                         base_lin_vel=data.root_link_lin_vel_b,
                         base_height=(data.root_link_pos_w[:,2]-self.scene.env_origins[:,2])[:,None],
                         base_contact_force_b=rotate(inverse,episode_measurement(self.base_contact.data.net_forces_w.sum(dim=1),self.metric_steps)),
                         keybody_contact_forces_b=rotate(body_inverse,
                            episode_measurement(self.foot_contact.data.net_forces_w[:,self.reward_contact_ids],self.metric_steps)).flatten(1),
                         keybody_positions_b=rotate(body_inverse,
                            data.body_link_pos_w[:,self.keybody_ids]-data.root_link_pos_w[:,None,:]).flatten(1),
                         keybody_linear_velocities_b=rotate(body_inverse,
                            data.body_link_lin_vel_w[:,self.keybody_ids]).flatten(1))
            state.update(self.dr.critic_state())
            observations=self.observation_assembler.assemble({'actor':actor,'critic':state},self.common_step_counter)
            self._cached_obs={'policy':observations['actor'],'critic':observations['critic']}
            self._observation_step=self.common_step_counter
            return self._cached_obs
        sample_dt = self.sample_dt
        # 参考观测逐轨迹分批：未来参考帧必须落在该 env 自己那条轨迹里（长度/周期都不同）。
        reference = {}
        for index, mask, clip_reference in clip_batches(self.reference,self.clip_ids,self.clip_starts,self.clip_layout):
            merge_clip_batches(reference,mask,reference_state(
                clip_reference,(self.rsi_start_frames*sample_dt)[mask],self.metric_steps[mask],
                c.observation,self.step_dt,c.task.episode_length_s,sample_dt,self.base_index,
                periodic=bool(self.clip_periodic[index])))
        # 参考观测同样落在该 env 的段锚定坐标系里（与步进参考、奖励、终止判定一致）。
        state.update(apply_transform(reference, self.anchor_yaw,
                                     self.anchor_offset))
        actor = self.dr.actor_state(state)
        state = dict(state)
        if 'reference_rotation_error_6d' in c.observation.critic_terms:
            from rl_infra.learning.observation.assembler import relative_rotation_6d
            state['reference_rotation_error_6d'] = relative_rotation_6d(
                data.root_link_quat_w, reference['reference_base_quat_w'])
        state.update({
            'base_lin_vel':data.root_link_lin_vel_b,
            'base_height':(data.root_link_pos_w[:,2]-self.scene.env_origins[:,2])[:,None],
            'base_contact_force_b':rotate(inverse,episode_measurement(self.base_contact.data.net_forces_w.sum(dim=1),self.metric_steps)),
            'keybody_contact_forces_b':rotate(body_inverse,
                episode_measurement(self.foot_contact.data.net_forces_w[:,self.reward_contact_ids],self.metric_steps)).flatten(1),
            'keybody_positions_b':rotate(body_inverse,
                data.body_link_pos_w[:,self.keybody_ids]-data.root_link_pos_w[:,None,:]).flatten(1),
            # Absolute velocity expressed in base, not velocity relative to base.
            'keybody_linear_velocities_b':rotate(body_inverse,
                data.body_link_lin_vel_w[:,self.keybody_ids]).flatten(1),
            'tracking_rewards':self.tracking_rewards,
            # 相位按每条 env 自己的轨迹周期归一化（各轨迹长度可以不同）。
            'task_phase':(((self.rsi_start_frames*sample_dt+self.metric_steps*self.step_dt)
                           % self.clip_period_s[self.clip_ids])
                          / self.clip_period_s[self.clip_ids])[:,None],
        })
        state.update(self.dr.critic_state())
        if self.assistance is not None:
            state.update(self.assistance.critic_state())
        elif self.zero_assistance is not None:
            state.update(assistive_force=self.zero_assistance[:,:3],
                         assistive_torque=self.zero_assistance[:,3:6],
                         assistive_wrench_scale=self.zero_assistance[:,6:])
        observations = self.observation_assembler.assemble(
            {'actor':actor,'critic':state},self.common_step_counter)
        self._cached_obs = {'policy':observations['actor'],'critic':observations['critic']}
        self._observation_step = self.common_step_counter
        return self._cached_obs

    def record_rollout_metrics(self):
        """Snapshot adaptive diagnostics once per rollout instead of every control step."""
        if self.adaptive_sampler is None or not self.diagnostics_enabled:
            return
        probabilities = self.adaptive_sampler.probabilities()
        self.metrics.set('Sampling/temperature',self.adaptive_sampler.temperature)
        self.metrics.set('Sampling/normalized_entropy',
                         -(probabilities*probabilities.log()).sum()/math.log(max(2,len(probabilities))))
        self.metrics.set_vector('Sampling/probability_bin_',probabilities)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        self.metric_steps[env_ids] = 0
        # 新 episode 从参考自身的坐标系开始（锚定 = 恒等）；接续时才建立逐 env 的锚定。
        self.anchor_yaw[env_ids], self.anchor_offset[env_ids] = identity_yaw_offset(
            len(env_ids), self.device)
        if self.diagnostics_enabled:
            self.metric_returns[env_ids] = 0
            self.metric_worst_foot[env_ids] = 0
        if self.foot_amplitude is not None:
            self.foot_amplitude.reset(env_ids)
        if self.evaluation_start_frames is not None:
            sampled = self.evaluation_start_frames[env_ids]
        elif self.adaptive_sampler is not None:
            sampled = self.adaptive_sampler.sample(len(env_ids))
        elif self.rsi.start_mode == 'random':
            sampled = torch.randint(self.total_frames, (len(env_ids),), device=self.device)
        else:
            sampled = torch.zeros(len(env_ids), dtype=torch.long, device=self.device)
        # 采样得到的是联合帧号：拆成 (轨迹, 轨迹内帧号)，本 episode 就锁定这条轨迹。
        clip_ids, frames = self.library.locate(sampled)
        self.clip_ids[env_ids] = clip_ids
        self.frames[env_ids] = frames
        self.rsi_start_frames[env_ids] = frames
        self.rsi_start_global[env_ids] = sampled
        self.global_frames[env_ids] = sampled
        self.rsi_similarity_sum[env_ids] = 0
        index = self.clip_starts[clip_ids]+frames           # 拼接参考表里的行号
        r = self.reference
        root = self.robot.data.default_root_state[env_ids].clone()
        root[:,:3] = r['body_pos_w'][index,self.base_index] + self.scene.env_origins[env_ids]
        root[:,3:7] = r['body_quat_w'][index,self.base_index]
        root[:,7:10] = r['body_lin_vel_w'][index,self.base_index]
        root[:,10:13] = r['body_ang_vel_w'][index,self.base_index]
        if self.is_yaw_turn:
            from rl_infra.environment.task.yaw_turn import normalize_motion_reset
            root = normalize_motion_reset(
                root,self.scene.env_origins[env_ids],
                normalize_xy=bool(self.rsi.normalize_world_xy),
                normalize_yaw=bool(self.rsi.normalize_world_yaw))
        q = self.robot.data.default_joint_pos[env_ids].clone()
        dq = self.robot.data.default_joint_vel[env_ids].clone()
        q[:,self.joint_ids], dq[:,self.joint_ids] = r['joint_pos'][index], r['joint_vel'][index]
        self.robot.write_root_pose_to_sim(root[:,:7], env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim(root[:,7:], env_ids=env_ids)
        self.robot.write_joint_state_to_sim(q,dq,env_ids=env_ids)
        self._fill_amp_disc_history(env_ids)
        self.raw[env_ids], self.previous[env_ids] = 0, 0
        baseline = (standing_pose(self.project_config.robot,self.robot.data.default_joint_pos[env_ids][:,self.joint_ids])
                    if self.project_config.action.kind == 'default_pose_residual' else r['joint_pos'][index])
        self.target[env_ids] = action_target(self.raw[env_ids], baseline,
                                            self.project_config.action, self.action_lower, self.action_upper, scale=self.action_scale)
        if self.is_yaw_turn:
            baseline=standing_pose(self.project_config.robot,self.robot.data.default_joint_pos[env_ids][:,self.joint_ids])
            self.target[env_ids]=action_target(self.raw[env_ids],baseline,self.project_config.action,
                                               self.action_lower,self.action_upper,scale=self.action_scale)
            self._reset_yaw_command(env_ids,root_pos=root[:,:3],root_quat=root[:,3:7])
        # reset() writes commands before the next action. Its PD target must
        # belong to the new pose, rather than startup defaults/the last episode.
        self.robot.set_joint_position_target(self.target[env_ids],joint_ids=self.joint_ids,env_ids=env_ids)
        self.dr.reset(env_ids)
        if self.assistance is not None:
            self.assistance.reset(env_ids)
        self.tracking_rewards[env_ids] = 1.
        self.observation_assembler.reset(env_ids)
        self._observation_step = -1

    def _reset_yaw_command(self,env_ids,root_pos=None,root_quat=None):
        from rl_infra.environment.task.yaw_turn import sample_yaw_delta,wrap_angle
        from rl_infra.environment.motion.transform import yaw_of_quat
        if root_pos is None:
            root_pos=self.robot.data.root_link_pos_w[env_ids]
            root_quat=self.robot.data.root_link_quat_w[env_ids]
        delta=sample_yaw_delta(len(env_ids),self.project_config.task.command,self.device)
        self.command_anchor_xy[env_ids]=root_pos[:,:2]
        self.command_target_yaw[env_ids]=wrap_angle(yaw_of_quat(root_quat)+delta)
        self.command_success_steps[env_ids]=0

    def _switch_clip(self, env_ids):
        """一次性轨迹播完 → 接续下一条，并把新轨迹起点位姿对齐到机器人当前 base 位姿。

        关键点：**不写机器人状态**。对齐只作用在参考侧（`anchor_*`），所以机器人从当前姿态
        继续、参考挪过来接上（对齐 xy 与朝向，不动高度）。本段随之开始：段内时钟归零、
        RSI 起点/相似度累加重置（这一段会作为独立样本参与 RSI 覆盖统计）。
        """
        count = len(env_ids)
        if self.chain == 'random' and self.adaptive_sampler is not None:
            sampled = self.adaptive_sampler.sample(count)
        else:
            # 顺序接续：下一条轨迹的第 0 帧（联合帧号 = 该轨迹的起点）。
            next_index = (self.clip_ids[env_ids]+1) % len(self.library.clips)
            sampled = self.clip_starts[next_index]
        clip_ids, frames = self.library.locate(sampled)
        rows = self.clip_starts[clip_ids]+frames
        source_pos = self.reference['body_pos_w'][rows, self.base_index]
        source_quat = self.reference['body_quat_w'][rows, self.base_index]
        target_pos = self.robot.data.root_link_pos_w[env_ids]-self.scene.env_origins[env_ids]
        target_quat = self.robot.data.root_link_quat_w[env_ids]
        yaw, offset = align_yaw_offset(source_pos, source_quat, target_pos, target_quat)
        self.anchor_yaw[env_ids], self.anchor_offset[env_ids] = yaw, offset
        self.clip_ids[env_ids], self.frames[env_ids] = clip_ids, frames
        self.rsi_start_frames[env_ids], self.rsi_start_global[env_ids] = frames, sampled
        self.global_frames[env_ids] = sampled
        self.rsi_similarity_sum[env_ids] = 0
        self.metric_steps[env_ids] = 0          # 段内时钟：相位从新轨迹的起点重新算

    def _update_amp_disc_obs(self):
        """每步写入当前帧并产出该步判别输入（MimicKit `_update_misc` + `_update_disc_obs`）。

        位置特征用**环境局部世界系**（减掉 env origin）——MimicKit 的 `get_root_pos` 同样不含环境偏移，
        否则判别器可以靠原点偏移区分策略数据与专家数据。
        """
        if self.disc_history is None:
            return
        data, origin = self.robot.data, self.scene.env_origins
        self.disc_history.push(root_pos=data.root_link_pos_w-origin,
                               root_quat=data.root_link_quat_w,
                               root_vel=data.root_link_lin_vel_w,
                               root_ang_vel=data.root_link_ang_vel_w,
                               joint_pos=data.joint_pos[:,self.joint_ids],
                               joint_vel=data.joint_vel[:,self.joint_ids],
                               key_pos=data.body_link_pos_w[:,self.keybody_ids]-origin[:,None,:])
        self.disc_rollout.push(self.disc_history.observations())

    def _fill_amp_disc_history(self, env_ids):
        """reset 时用参考轨迹的过去 T 帧填充判别历史（MimicKit `_reset_disc_hist`）。"""
        if self.disc_history is None or len(env_ids) == 0:
            return
        steps = self.disc_history.history_steps
        offsets = torch.arange(steps-1,-1,-1,device=self.device)
        # 历史帧不跨轨迹：下界夹到该 env 所属轨迹的起点（上界自然是当前帧）。
        starts = self.clip_starts[self.clip_ids[env_ids]][:,None]
        index = (self.global_frames[env_ids][:,None]-offsets[None,:]).clamp_min(starts)
        r, base, keys = self.reference, self.base_index, self.reference_keybody_ids
        self.disc_history.fill(env_ids,
            root_pos=r['body_pos_w'][index,base].transpose(0,1),
            root_quat=r['body_quat_w'][index,base].transpose(0,1),
            root_vel=r['body_lin_vel_w'][index,base].transpose(0,1),
            root_ang_vel=r['body_ang_vel_w'][index,base].transpose(0,1),
            joint_pos=r['joint_pos'][index].transpose(0,1),
            joint_vel=r['joint_vel'][index].transpose(0,1),
            key_pos=r['body_pos_w'][index][:,:,keys].transpose(0,1))

    def amp_obs_source(self):
        """AMP 算法用：取走本 rollout 的逐帧判别输入（取走即清空）。"""
        if self.disc_rollout is None:
            raise ValueError('AMP disc observations are not enabled')
        return self.disc_rollout

    def amp_motion_clips(self):
        """把库里**每条**轨迹各包成一个 AMP 专家 clip：判别器因此见到全部轨迹。

        与策略侧共用同一关节/key body 顺序与同一环境局部世界系；切片是视图，不复制数据。
        """
        from rl_infra.learning.amp.expert import MotionClip
        clips = []
        for index, clip in enumerate(self.library.clips):
            start, count = int(self.clip_starts[index]), int(self.clip_frame_counts[index])
            r = {name: value[start:start+count] for name, value in self.reference.items()}
            timestamps = torch.arange(count,device=self.device,dtype=torch.float32)*self.sample_dt
            clips.append(MotionClip(timestamps=timestamps,
                           joint_pos=r['joint_pos'], joint_vel=r['joint_vel'],
                           body_pos_w=r['body_pos_w'], body_quat_w=r['body_quat_w'],
                           body_lin_vel_w=r['body_lin_vel_w'], body_ang_vel_w=r['body_ang_vel_w'],
                           body_names=list(self.motion.arrays['body_names']),
                           joint_names=list(self.motion.arrays['joint_names']),
                           joint_axes=self.amp_joint_axes))
        return clips
