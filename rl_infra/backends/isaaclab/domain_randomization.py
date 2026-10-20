"""Unified reset-time physics DR, additive impulses and actor-only Gaussian noise."""
import math
import torch
from rl_infra.learning.dr.sampling import sample
from rl_infra.learning.dr.foot_force import FootForcePulses

NOISE_ORDER = ('torso_ang_vel_b','torso_gravity_b','joint_pos','joint_vel')


class DomainRandomization:
    def __init__(self, env):
        self.env, self.robot = env, env.robot
        self.config = env.project_config.randomization
        self.view = self.robot.root_physx_view
        self.base_id = self.robot.body_names.index(env.asset['base_body_name'])
        self.foot_ids = [self.robot.body_names.index(n) for n in env.project_config.robot.keybody_names]
        self.nominal = {key:getattr(self.view,'get_'+key)().clone()
                        for key in ('masses','inertias','coms','material_properties')}
        self.physical = {key:value.clone() for key,value in self.nominal.items()}
        self.gains = {name:{key:getattr(act,key).clone() for key in ('stiffness','damping')}
                      for name,act in self.robot.actuators.items()}
        self.non_nominal = torch.zeros(env.num_envs,dtype=torch.bool,device='cpu')
        self.env_strength = torch.zeros(env.num_envs,device=env.device)
        # DR 只有开/关：启用即满强度 1.0，没有课程升温。
        self.strength = 1. if self.config.enabled else 0.
        self.push_wait = torch.zeros(env.num_envs,device=env.device)
        self.push_delta = torch.zeros(env.num_envs,2,device=env.device)
        # No pulse state machine is allocated when the feature is disabled.
        self.pulses = (FootForcePulses(self.config.foot_force,env.num_envs,env.device,env.step_dt)
                       if self.config.enabled and self.config.foot_force.enabled else None)
        torque_config = getattr(self.config, 'base_torque', None)
        from rl_infra.learning.dr.base_torque import BaseTorquePulses
        self.torque_pulses = (BaseTorquePulses(torque_config, env.num_envs, env.device, env.step_dt)
                              if self.config.enabled and torque_config is not None
                              and torque_config.enabled else None)
        if self.torque_pulses is not None:
            self.wrench_forces = torch.zeros(env.num_envs, 5, 3, device=env.device)
            self.wrench_torques = torch.zeros_like(self.wrench_forces)
        # Bounded material palette: 64 sampled materials at full strength.
        self.palette = torch.stack([sample(self.config.dynamics[key],1.,(64,),'cpu')
                                    for key in ('static_friction','dynamic_friction','restitution')],dim=-1) if self.config.enabled else None
        self.noise_std = torch.tensor([self.config.observation_noise.std[n] for n in NOISE_ORDER],device=env.device)
        self.actual_noise_std = torch.zeros(env.num_envs,4,device=env.device)
        self.force_torque = torch.zeros(env.num_envs,4,3,device=env.device) if self.pulses else None
        self.privileged = {
            'dr_link_masses':self.nominal['masses'].to(env.device).clone(),
            'dr_shape_materials':self.nominal['material_properties'].flatten(1).to(env.device).clone(),
            'dr_base_com_offset_b':torch.zeros(env.num_envs,3,device=env.device),
            'dr_joint_stiffness':torch.zeros(env.num_envs,self.robot.num_joints,device=env.device),
            'dr_joint_damping':torch.zeros(env.num_envs,self.robot.num_joints,device=env.device),
        }
        for name,act in self.robot.actuators.items():
            indices = torch.arange(self.robot.num_joints,device=env.device)[act.joint_indices]
            for key,attr in (('dr_joint_stiffness','stiffness'),('dr_joint_damping','damping')):
                self.privileged[key][:,indices] = self.gains[name][attr]
        self.zero_foot_force = torch.zeros(env.num_envs,12,device=env.device)

    def critic_state(self):
        state = dict(self.privileged)
        for name in ('dr_joint_stiffness','dr_joint_damping'):
            state[name] = state[name][:,self.env.joint_ids]
        state.update(
            dr_applied_base_delta_v_xy_w=self.push_delta,
            dr_applied_foot_forces_w=self.pulses.force.flatten(1) if self.pulses else self.zero_foot_force,
            dr_observation_noise_std=self.actual_noise_std,
            dr_strength=self.env_strength[:,None])
        return state

    def actor_state(self, state):
        if not self.config.enabled or not self.config.observation_noise.enabled or self.strength == 0:
            return state
        result = dict(state)
        for name,std in self.config.observation_noise.std.items():
            if std > 0:
                result[name] = state[name]+torch.randn_like(state[name])*self.env_strength[:,None]*std
        return result

    def reset(self, ids):
        if not len(ids):
            return
        # Disabled DR has immutable nominal caches: no CPU transfer, random
        # sampling, PhysX setter or gain rewrite is needed on reset.
        if not self.config.enabled:
            return
        env,c,s = self.env,self.config,self.strength
        cpu_ids = ids.to(device='cpu',dtype=torch.long)
        n = len(ids)
        self.env_strength[ids] = s
        self.actual_noise_std[ids] = self.noise_std*s if c.observation_noise.enabled else 0.
        self.push_delta[ids] = 0
        if s > 0:
            mass_scale = sample(c.dynamics.mass_scale,s,self.nominal['masses'][cpu_ids].shape,'cpu',1.)
            masses = self.nominal['masses'][cpu_ids]*mass_scale
            coms = self.nominal['coms'][cpu_ids].clone()
            coms[:,self.base_id,0] += sample(c.base_com_offset.x,s,(n,),'cpu')
            nominal_material = self.nominal['material_properties'][cpu_ids]
            buckets = torch.randint(len(self.palette),nominal_material.shape[:-1],device='cpu')
            materials = nominal_material+s*(self.palette[buckets]-nominal_material)
            values = {'masses':masses,'inertias':self.nominal['inertias'][cpu_ids]*mass_scale[...,None],
                      'coms':coms,'material_properties':materials}
            write_ids = cpu_ids
        else:
            masses = self.nominal['masses'][cpu_ids]
            coms = self.nominal['coms'][cpu_ids]
            materials = self.nominal['material_properties'][cpu_ids]
            write_ids = cpu_ids[self.non_nominal[cpu_ids]]
            values = {k:v[write_ids] for k,v in self.nominal.items()}
        if len(write_ids):
            for key,value in values.items():
                self.physical[key][write_ids] = value
                getattr(self.view,'set_'+key)(self.physical[key],write_ids)
            self.non_nominal[write_ids] = s > 0
        self.privileged['dr_link_masses'][ids] = masses.to(env.device)
        self.privileged['dr_shape_materials'][ids] = materials.flatten(1).to(env.device)
        self.privileged['dr_base_com_offset_b'][ids] = (coms[:,self.base_id,:3]-self.nominal['coms'][cpu_ids,self.base_id,:3]).to(env.device)
        for name,act in self.robot.actuators.items():
            indices = torch.arange(self.robot.num_joints,device=env.device)[act.joint_indices]
            for attr,key in (('stiffness','dr_joint_stiffness'),('damping','dr_joint_damping')):
                nominal = self.gains[name][attr][ids]
                actual = nominal*sample(c.actuator[attr+'_scale'],s,nominal.shape,env.device,1.) if s>0 else nominal
                getattr(act,attr)[ids] = actual
                self.privileged[key][ids[:,None],indices[None,:]] = actual
        self.push_wait[ids] = sample(c.external_disturbance.interval_s,1.,(n,),env.device)
        if self.pulses:
            self.pulses.reset(ids)
        if self.torque_pulses is not None:
            self.torque_pulses.reset(ids)
        if self.pulses or self.torque_pulses is not None:
            self._write_force()

    def step(self):
        self.push_delta.zero_()
        if self.strength == 0 or not self.config.enabled:
            return
        if self.pulses:
            self.pulses.step(self.strength)
        if self.torque_pulses is not None:
            self.torque_pulses.step(self.strength)
        if self.pulses or self.torque_pulses is not None:
            self._write_force()
        self.push_wait -= self.env.step_dt
        ids = (self.push_wait <= 0).nonzero().flatten()
        if not len(ids):
            return
        angle = torch.rand(len(ids),device=self.env.device)*(2*math.pi)
        delta = torch.stack((angle.cos(),angle.sin()),dim=-1)*self.config.external_disturbance.vxy_m_s*self.strength
        velocity = self.robot.data.root_vel_w[ids].clone()
        velocity[:,:2] += delta
        self.robot.write_root_velocity_to_sim(velocity,env_ids=ids)
        self.push_delta[ids] = delta
        self.push_wait[ids] = sample(self.config.external_disturbance.interval_s,1.,(len(ids),),self.env.device)

    def _write_force(self):
        if getattr(self.env,'assistance',None) is not None:
            return  # Assistance writes the base and foot buffers together.
        torque_pulses = getattr(self, 'torque_pulses', None)
        if torque_pulses is not None:
            self.wrench_forces.zero_()
            self.wrench_torques.zero_()
            if self.pulses is not None:
                self.wrench_forces[:, 1:] = self.pulses.force
            self.wrench_torques[:, 0] = torque_pulses.torque
            self.robot.set_external_force_and_torque(
                forces=self.wrench_forces, torques=self.wrench_torques,
                body_ids=[self.base_id] + self.foot_ids, is_global=True)
            return
        force = self.pulses.force
        self.robot.set_external_force_and_torque(
            forces=force,torques=self.force_torque,body_ids=self.foot_ids,is_global=True)
