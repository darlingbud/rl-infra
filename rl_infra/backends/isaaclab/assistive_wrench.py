"""Training-only base assistance; one shared write with foot disturbance forces."""
import torch
from omegaconf import OmegaConf
from rl_infra.learning.dr.wrench_curriculum import assistance_scale, nominal_wrench, reference_acceleration, torque_at_com
from rl_infra.environment.robot.quaternion import rotate
from rl_infra.learning.observation.assembler import sample_uniform_reference


class AssistiveWrench:
    def __init__(self, env):
        self.env, self.robot = env,env.robot
        self.config = OmegaConf.to_object(env.project_config.assistive_wrench)
        self.base_id = env.dr.base_id
        # PhysX inertias are about body COM, expressed in link/actor axes.
        # Capture nominal parameters before any reset-time DR is applied.
        self.masses = env.dr.nominal['masses'][0].to(env.device).clone()
        self.mass = self.masses.sum()
        self.inertia = env.dr.nominal['inertias'][0,self.base_id].reshape(3,3).to(env.device).clone()
        self.nominal_com_b = env.dr.nominal['coms'][0,:,:3].to(env.device).clone()
        if not bool(torch.isfinite(self.mass) & (self.mass > 0)):
            raise ValueError('Assistance requires positive finite nominal total mass')
        if not bool(torch.isfinite(self.inertia).all()) or not bool((torch.linalg.eigvalsh(self.inertia)>0).all()):
            raise ValueError('Assistance requires positive definite nominal base inertia')
        self.gravity = torch.tensor(env.cfg.sim.gravity,device=env.device)
        self.beta = torch.zeros(env.num_envs,device=env.device)
        self.force = torch.zeros(env.num_envs,3,device=env.device)
        self.torque = torch.zeros_like(self.force)  # About base link origin, world axes.
        self.com_torque = torch.zeros_like(self.force)
        self.body_ids = [self.base_id]+env.dr.foot_ids
        self.forces = torch.zeros(env.num_envs,len(self.body_ids),3,device=env.device)
        self.torques = torch.zeros_like(self.forces)
        self.accel = reference_acceleration(env.reference['body_lin_vel_w'][:,env.base_index],
                                             env.sample_dt,env.periodic)
        self.ang_accel = reference_acceleration(env.reference['body_ang_vel_w'][:,env.base_index],
                                                 env.sample_dt,env.periodic)

    def reset(self, ids):
        sampler = self.env.adaptive_sampler
        bins = self.env.rsi_start_frames[ids]//sampler.bin_length
        self.beta[ids] = assistance_scale(sampler.counts[bins],self.config.eta,self.config.beta_max)
        self.force[ids] = 0
        self.torque[ids] = 0
        self.com_torque[ids] = 0
        self.write()

    def step(self, times):
        env,data,ref = self.env,self.robot.data,self.env.step_reference
        base_pos = data.body_link_pos_w[:,self.base_id]
        # Nominal-mass COM follows current joint configuration, excluding DR mass/COM shifts.
        nominal_coms = data.body_link_pos_w+rotate(data.body_link_quat_w,
                         self.nominal_com_b.expand(env.num_envs,-1,-1))
        com_offset = ((nominal_coms-base_pos[:,None,:])*self.masses[None,:,None]).sum(1)/self.mass
        force,torque = nominal_wrench(self.mass,self.inertia,self.gravity,
            base_pos,data.body_link_quat_w[:,self.base_id],data.body_link_lin_vel_w[:,self.base_id],
            data.body_link_ang_vel_w[:,self.base_id],
            ref['body_pos_w'][:,env.base_index]+env.scene.env_origins,
            ref['body_quat_w'][:,env.base_index],ref['body_lin_vel_w'][:,env.base_index],
            ref['body_ang_vel_w'][:,env.base_index],
            sample_uniform_reference(self.accel,times,env.sample_dt),
            sample_uniform_reference(self.ang_accel,times,env.sample_dt),com_offset,self.config)
        self.force.copy_(force*self.beta[:,None])
        self.torque.copy_(torque*self.beta[:,None])
        self.com_torque.copy_(torque_at_com(self.force,self.torque,
                                           data.body_com_pos_w[:,self.base_id]-base_pos))
        self.write()

    def write(self):
        self.forces[:,0] = self.force
        self.torques[:,0] = self.com_torque
        torque_pulses = getattr(self.env.dr, 'torque_pulses', None)
        if torque_pulses is not None:
            self.torques[:,0] += torque_pulses.torque
        if self.env.dr.pulses is not None:
            self.forces[:,1:] = self.env.dr.pulses.force
        # One call: a zero-valued subset must not disable another active wrench.
        self.robot.set_external_force_and_torque(self.forces,self.torques,
                                                body_ids=self.body_ids,is_global=True)

    def critic_state(self):
        return {'assistive_force':self.force,'assistive_torque':self.torque,
                'assistive_wrench_scale':self.beta[:,None]}
