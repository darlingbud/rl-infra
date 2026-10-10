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

from rl_infra.artifacts.robot_asset import contained
from rl_infra.policy.tensor import action_target
from rl_infra.policy.observations import ObservationAssembler, widths, layout, reference_state, reference_times, sample_motion_state
from rl_infra.mdp.zest import TrackingState, evaluate as zest_reward
from rl_infra.motions.loop import effective_loop, runtime_reference_arrays
from rl_infra.learning.metrics import RolloutMetrics
from rl_infra.mdp.zest import orientation_error_squared
from rl_infra.config.reward import tracking_names
from rl_infra.motions.sampling import episode_similarity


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
    adapted = cache/'robot.urdf'
    tree.write(adapted, encoding='utf-8', xml_declaration=True)
    names = motion.arrays['joint_names'].tolist()
    from rl_infra.policy.gains import actuator_gain, effort_limits
    kp, kd = actuator_gain(c.robot.stiffness,names), actuator_gain(c.robot.damping,names)
    effort = dict(zip(names,effort_limits(c.robot,asset,names)))
    armature = (None if c.robot.armature is None else
                actuator_gain(c.robot.armature,names,allow_zero=True))
    # 注意单位：IsaacLab 的 friction 是**无量纲**的静摩擦系数（见 IdealPDActuatorCfg 文档：
    # 它与"父子体之间传递的空间力"相乘得到最大静摩擦），所以接的是 joint_friction_coeff
    # （系数，scripts/physx_mu_from_motion.py 标定），而不是 N·m 的 joint_friction。
    coeff = actuator_gain(c.robot.joint_friction_coeff,names,allow_zero=True)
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
    if c.robot.models.isaaclab.mimic_rigid_properties:
        rigid = sim.RigidBodyPropertiesCfg(disable_gravity=False,retain_accelerations=False,
            linear_damping=0.,angular_damping=0.,max_linear_velocity=1000.,max_angular_velocity=1000.,
            max_depenetration_velocity=1.)
    robot = ArticulationCfg(
        prim_path='/World/envs/env_.*/Robot',
        soft_joint_pos_limit_factor=c.robot.soft_joint_limit_factor,
        spawn=sim.UrdfFileCfg(asset_path=str(adapted), usd_dir=str(cache/'usd'), fix_base=c.robot.models.isaaclab.fix_base,
                             activate_contact_sensors=True,
                             replace_cylinders_with_capsules=c.robot.models.isaaclab.replace_cylinders_with_capsules,
                             rigid_props=rigid,
                             root_link_name=asset['base_body_name'], merge_fixed_joints=c.robot.models.isaaclab.merge_fixed_joints,
                             joint_drive=sim.UrdfConverterCfg.JointDriveCfg(
                                 gains=sim.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0, damping=0)),
                             articulation_props=sim.ArticulationRootPropertiesCfg(
                                 enabled_self_collisions=c.robot.models.isaaclab.self_collisions,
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
            physics_material=material if c.robot.models.isaaclab.mimic_rigid_properties else sim.RigidBodyMaterialCfg(),
            physx=sim.PhysxCfg(gpu_max_rigid_patch_count=c.sim.gpu_max_rigid_patch_count)))


class JointReferenceEnv(DirectRLEnv):
    def _configure_gym_env_spaces(self):
        c = self.project_config
        self.observation_sizes = widths(len(self.motion.arrays['joint_names']),len(c.robot.keybody_names),
            len(self.robot.body_names),self.robot.root_physx_view.max_shapes,len(c.observation.future_reference_offsets),len(tracking_names(c.reward)))
        self.cfg.observation_space = layout(c.observation,'actor',self.observation_sizes)['dimension']
        self.cfg.state_space = layout(c.observation,'critic',self.observation_sizes)['dimension']
        super()._configure_gym_env_spaces()

    def __init__(self, cfg, project_config, motion, asset, rerun_options=None):
        self.project_config, self.motion, self.asset = project_config, motion, asset
        self.training_iteration = 0
        self.collection_observer = None
        super().__init__(cfg)
        c = project_config
        # Resolve structured reward config once; OmegaConf lookups/interpolation
        # are not part of a control step. Keep the original config for snapshots.
        from omegaconf import OmegaConf
        self.reward_config = OmegaConf.to_object(c.reward)
        names = motion.arrays['joint_names'].tolist()
        from rl_infra.policy.action_scale import resolve_scale
        self.action_scale = torch.as_tensor(resolve_scale(c.action.scale,names),device=self.device,dtype=torch.float32)
        if set(names) != set(self.robot.joint_names):
            raise ValueError('Loaded articulation joints differ from motion/asset interface')
        self.joint_ids = [self.robot.joint_names.index(n) for n in names]
        loop = effective_loop(motion, c.motion.loop_mode,c.motion.loop_stationary_s, motion_config=c.motion)
        runtime_reference = runtime_reference_arrays(motion,loop)
        self.reference = {k: torch.tensor(np.array(v), device=self.device, dtype=torch.float32)
                          for k,v in runtime_reference.items() if k in ('joint_pos','joint_vel','body_pos_w','body_quat_w','body_lin_vel_w','body_ang_vel_w','contact_state')}
        self.base_index = motion.arrays['body_names'].tolist().index(asset['base_body_name'])
        self.frames = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.periodic = loop['mode'] == 'repeat'
        self.frame_count = int(loop['end_frame_exclusive'])
        self.sample_dt = 1./float(motion.arrays['fps'])
        self.period_s = self.frame_count*self.sample_dt
        self.reference = {name:value[:self.frame_count] for name,value in self.reference.items()}
        self.metrics = RolloutMetrics()
        self.diagnostics_enabled = (any(s.enabled for s in c.logging.values())
                                    or c.collection.enabled)
        self.metric_steps = torch.zeros(self.num_envs,device=self.device,dtype=torch.long)
        self.metric_returns = torch.zeros(self.num_envs,device=self.device) if self.diagnostics_enabled else None
        self.metric_worst_foot = torch.zeros(self.num_envs,device=self.device) if self.diagnostics_enabled else None
        self.adaptive_sampler = None
        self.rsi = c.rsi
        self.rsi_start_frames = self.frames.clone()
        self.rsi_similarity_sum = torch.zeros(self.num_envs,device=self.device)
        if self.rsi.start_mode == 'adaptive':
            from rl_infra.motions.sampling import AdaptiveFrameSampler, TrackingSimilarity
            self.adaptive_sampler = AdaptiveFrameSampler(self.frame_count,float(motion.arrays['fps']),self.rsi,self.device)
            self.tracking_similarity = TrackingSimilarity(self.reward_config,self.step_dt)
        self.raw = torch.zeros(self.num_envs, len(names), device=self.device)
        self.previous = self.raw.clone()
        self.target = self.raw.clone()
        self.lower = torch.tensor([asset['joints'][n]['lower'] for n in names], device=self.device)
        self.upper = torch.tensor([asset['joints'][n]['upper'] for n in names], device=self.device)
        center = (self.lower+self.upper)/2
        half = (self.upper-self.lower)/2*c.robot.soft_joint_limit_factor
        self.action_lower,self.action_upper = center-half,center+half
        from rl_infra.policy.gains import effort_limits
        self.effort = torch.tensor(effort_limits(c.robot,asset,names), device=self.device)
        self.actuator_limit_buffer = torch.zeros_like(self.robot.data.computed_torque)
        torque_term = self.reward_config.terms.get('joint_torque_limit')
        self.use_actuator_reward_limit = bool(torque_term and torque_term.parameters.get('limit_source') == 'actuator')
        self.keybody_ids, self.reference_keybody_ids = [], []
        self.reference_keybody_contact_ids = []
        self.foot_ids = [self.robot.body_names.index(n) for n in c.task.foot_names]
        self.reference_foot_ids = [motion.arrays['body_names'].tolist().index(n) for n in c.task.foot_names]
        from rl_infra.learning.foot_amplitude import FootAmplitude
        self.foot_amplitude = (FootAmplitude(self.num_envs,len(self.foot_ids),self.frame_count,self.device,
                                            c.evaluation.foot_amplitude_axes) if self.diagnostics_enabled else None)
        self.reward_keybody_names = list(c.reward.zest.keybody_names)
        self.keybody_ids = [self.robot.body_names.index(n) for n in self.reward_keybody_names]
        self.reference_keybody_ids = [motion.arrays['body_names'].tolist().index(n) for n in self.reward_keybody_names]
        self.reference_keybody_contact_ids = [motion.arrays['contact_names'].tolist().index(n) for n in self.reward_keybody_names]
        self.reward_contact_ids = [self.foot_contact.body_names.index(n) for n in self.reward_keybody_names]
        # AMP：判别输入历史 + 本 rollout 的逐帧判别输入（MimicKit amp_env 的两级缓冲）。
        self.disc_history = None
        self.disc_rollout = None
        self.amp_joint_axes = None
        if c.amp.enabled:
            from rl_infra.amp.expert import joint_axes_from_names
            from rl_infra.amp.rollout import DiscObsHistory, RolloutDiscObservations
            self.amp_joint_axes = joint_axes_from_names(names)
            self.disc_history = DiscObsHistory(self.num_envs, c.amp.num_obs_steps,
                                               num_joints=len(self.joint_ids),
                                               num_key_bodies=len(self.keybody_ids),
                                               joint_axes=self.amp_joint_axes, device=self.device,
                                               global_obs=c.amp.global_obs,
                                               root_height_obs=c.amp.root_height_obs,
                                               dof_vel_obs=c.amp.dof_vel_obs)
            self.disc_rollout = RolloutDiscObservations()
        # Binary contact validation is performed once during preflight.
        self.observation_assembler = ObservationAssembler(c.observation,self.observation_sizes,self.num_envs,self.device)
        self.tracking_names = tracking_names(self.reward_config)
        self.tracking_rewards = torch.ones(self.num_envs,len(self.tracking_names),device=self.device)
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
        # The action applies over [t,t+dt]; its residual baseline and subsequent
        # reward both target t+dt. Observation preview offsets are relative to t.
        times = reference_times(self.rsi_start_frames*self.sample_dt,self.metric_steps,[1],
            self.step_dt,self.project_config.task.episode_length_s,self.period_s,
            periodic=self.periodic,sample_dt=self.sample_dt)[:,0]
        self.step_reference = sample_motion_state(self.reference,times,self.sample_dt)
        self.frames = (times/self.sample_dt).floor().long().clamp(max=self.frame_count-1)
        self.previous.copy_(self.raw)
        self.raw.copy_(actions)
        self.target = action_target(self.raw, self.step_reference['joint_pos'],
                                    self.project_config.action, self.action_lower, self.action_upper, scale=self.action_scale)
        self.dr.step()
        if self.assistance is not None:
            self.assistance.step(times)

    def set_training_iteration(self, iteration):
        self.training_iteration = iteration

    def _apply_action(self):
        self.robot.set_joint_position_target(self.target, joint_ids=self.joint_ids)

    def _get_dones(self):
        from rl_infra.tasks.mimic import evaluate_termination
        c = self.project_config.task
        data, ref = self.robot.data, self.step_reference
        reasons,errors,self.foot_error_vector = evaluate_termination(
            data.root_link_pos_w,ref['body_pos_w'][:,self.base_index]+self.scene.env_origins,
            data.root_link_quat_w,ref['body_quat_w'][:,self.base_index],
            data.body_link_pos_w[:,self.foot_ids],
            ref['body_pos_w'][:,self.reference_foot_ids]+self.scene.env_origins[:,None,:],
            self.base_contact.data.net_forces_w,data.root_link_lin_vel_w,c)
        failed = torch.stack(list(reasons.values())).any(dim=0)
        timeout = self.episode_length_buf >= self.max_episode_length
        if not self.periodic or c.terminate_at_motion_end:
            timeout |= self.frames >= self.frame_count-1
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
        if self.use_actuator_reward_limit:
            for actuator in self.robot.actuators.values():
                limit = (actuator.available_effort if hasattr(actuator,'available_effort')
                         else actuator.effort_limit)
                self.actuator_limit_buffer[:,actuator.joint_indices] = limit
            effort_limit = self.actuator_limit_buffer[:,self.joint_ids]
        result, components, self.tracking_rewards = zest_reward(current, reference, self.raw, self.previous,
                 data.joint_acc[:,self.joint_ids], torque[:,self.joint_ids],
                 self.action_lower, self.action_upper, -effort_limit, effort_limit, self.reset_terminated, config, self.step_dt,
                 foot_velocity_w=data.body_link_lin_vel_w[:,self.keybody_ids],
                 contact_force_w=self.foot_contact.data.net_forces_w[:,self.reward_contact_ids],
                 selected_tracking=self.tracking_names)
        if self.diagnostics_enabled:
            for name,value in components.items():
                self.metrics.add(f'Reward/{config.kind}/{name}',value)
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
        ids = (self._metric_failed | self._metric_timeout).nonzero().flatten()
        if self.adaptive_sampler is not None:
            self.rsi_similarity_sum += self.tracking_similarity(components)
            motion_steps = None
            if not self.periodic or self.project_config.task.terminate_at_motion_end:
                remaining_frames = self.frame_count-1-self.rsi_start_frames[ids]
                if self.periodic:
                    # Starting on the last frame wraps on the first action;
                    # the next terminal last frame is one full cycle away.
                    remaining_frames = torch.where(remaining_frames == 0,
                                                   self.frame_count, remaining_frames)
                motion_steps = torch.ceil(remaining_frames
                                         * (self.sample_dt/self.step_dt)).long()
            similarity = episode_similarity(
                self.rsi_similarity_sum[ids], self.metric_steps[ids],
                self.episode_length_buf[ids], self.max_episode_length,
                motion_steps=motion_steps)
            self.adaptive_sampler.record(self.rsi_start_frames[ids],similarity)
            if self.diagnostics_enabled:
                self.metrics.add('Sampling/episode_similarity',similarity)
        if self.diagnostics_enabled:
            self.metrics.add('Episode/duration_s',self.metric_steps[ids]*self.step_dt)
            self.metrics.add('Episode/return',self.metric_returns[ids])
            self.metrics.add('Episode/worst_foot_error_m',self.metric_worst_foot[ids])
        if self.collection_observer is not None:
            # DirectRLEnv resets after rewards; capture the actual terminal state
            # here, before either reference advancement or automatic reset.
            self.collection_observer.post_physics(self, result, components)
        return result

    def _get_observations(self):
        if self._observation_step == self.common_step_counter:
            return self._cached_obs
        from rl_infra.mdp.zest import conjugate, rotate
        c, data = self.project_config, self.robot.data
        inverse = conjugate(data.root_link_quat_w)
        body_inverse = inverse[:,None,:].expand(-1,len(self.keybody_ids),-1)
        state = {
            'torso_ang_vel_b':data.root_link_ang_vel_b,
            'torso_gravity_b':data.projected_gravity_b,
            'joint_pos':data.joint_pos[:,self.joint_ids],
            'joint_vel':data.joint_vel[:,self.joint_ids],
            'last_action':self.raw,
        }
        sample_dt = 1./float(self.motion.arrays['fps'])
        state.update(reference_state(self.reference,self.rsi_start_frames*sample_dt,
            self.metric_steps,c.observation,self.step_dt,c.task.episode_length_s,sample_dt,self.base_index,periodic=self.periodic))
        actor = self.dr.actor_state(state)
        state = dict(state)
        state.update({
            'base_lin_vel':data.root_link_lin_vel_b,
            'base_height':(data.root_link_pos_w[:,2]-self.scene.env_origins[:,2])[:,None],
            'base_contact_force_b':rotate(inverse,self.base_contact.data.net_forces_w.sum(dim=1)),
            'keybody_contact_forces_b':rotate(body_inverse,
                self.foot_contact.data.net_forces_w[:,self.reward_contact_ids]).flatten(1),
            'keybody_positions_b':rotate(body_inverse,
                data.body_link_pos_w[:,self.keybody_ids]-data.root_link_pos_w[:,None,:]).flatten(1),
            # Absolute velocity expressed in base, not velocity relative to base.
            'keybody_linear_velocities_b':rotate(body_inverse,
                data.body_link_lin_vel_w[:,self.keybody_ids]).flatten(1),
            'tracking_rewards':self.tracking_rewards,
            'task_phase':((self.rsi_start_frames*sample_dt+self.metric_steps*self.step_dt)
                          .remainder(self.frame_count*sample_dt)/(self.frame_count*sample_dt))[:,None],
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
        if self.diagnostics_enabled:
            self.metric_returns[env_ids] = 0
            self.metric_worst_foot[env_ids] = 0
        if self.foot_amplitude is not None:
            self.foot_amplitude.reset(env_ids)
        if self.adaptive_sampler is not None:
            self.frames[env_ids] = self.adaptive_sampler.sample(len(env_ids))
        elif self.rsi.start_mode == 'random':
            self.frames[env_ids] = torch.randint(self.frame_count, (len(env_ids),), device=self.device)
        else:
            self.frames[env_ids] = 0
        self.rsi_start_frames[env_ids] = self.frames[env_ids]
        self.rsi_similarity_sum[env_ids] = 0
        frames = self.frames[env_ids]
        r = self.reference
        root = self.robot.data.default_root_state[env_ids].clone()
        root[:,:3] = r['body_pos_w'][frames,self.base_index] + self.scene.env_origins[env_ids]
        root[:,3:7] = r['body_quat_w'][frames,self.base_index]
        root[:,7:10] = r['body_lin_vel_w'][frames,self.base_index]
        root[:,10:13] = r['body_ang_vel_w'][frames,self.base_index]
        q = self.robot.data.default_joint_pos[env_ids].clone()
        dq = self.robot.data.default_joint_vel[env_ids].clone()
        q[:,self.joint_ids], dq[:,self.joint_ids] = r['joint_pos'][frames], r['joint_vel'][frames]
        self.robot.write_root_pose_to_sim(root[:,:7], env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim(root[:,7:], env_ids=env_ids)
        self.robot.write_joint_state_to_sim(q,dq,env_ids=env_ids)
        self._fill_amp_disc_history(env_ids)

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
        steps = self.disc_history.num_obs_steps
        offsets = torch.arange(steps-1,-1,-1,device=self.device)
        index = (self.frames[env_ids][:,None]-offsets[None,:]).clamp(0,self.frame_count-1)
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
        """把当前参考轨迹包成 AMP 专家 clip：与策略侧同一关节/key body 顺序、同一环境局部世界系。"""
        from rl_infra.amp.expert import MotionClip
        r = self.reference
        timestamps = torch.arange(self.frame_count,device=self.device,dtype=torch.float32)*self.sample_dt
        return [MotionClip(timestamps=timestamps,
                           joint_pos=r['joint_pos'], joint_vel=r['joint_vel'],
                           body_pos_w=r['body_pos_w'], body_quat_w=r['body_quat_w'],
                           body_lin_vel_w=r['body_lin_vel_w'], body_ang_vel_w=r['body_ang_vel_w'],
                           body_names=list(self.motion.arrays['body_names']),
                           joint_names=list(self.motion.arrays['joint_names']),
                           joint_axes=self.amp_joint_axes)]
        self.raw[env_ids], self.previous[env_ids] = 0, 0
        self.target[env_ids] = action_target(self.raw[env_ids], r['joint_pos'][frames],
                                            self.project_config.action, self.action_lower, self.action_upper, scale=self.action_scale)
        self.dr.reset(env_ids)
        if self.assistance is not None:
            self.assistance.reset(env_ids)
        self.tracking_rewards[env_ids] = 1.
        self.observation_assembler.reset(env_ids)
        self._observation_step = -1
