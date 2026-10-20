"""Isaac Lab observer. All tensors are read-only; no reset or action mutations."""
import time

import numpy as np


def first(tensor):
    return tensor[0].detach().cpu().numpy().copy()


class IsaacCollector:
    def __init__(self, recorder, env):
        if env.num_envs != 1 or env.project_config.randomization.enabled:
            raise ValueError('Collection requires one nominal environment')
        self.recorder = recorder
        self.step = self.episode = self.cycle = 0
        self.pending = False
        self.foot_contacts = [env.foot_contact.body_names.index(n) for n in env.project_config.task.foot_names]

    def reference(self, env):
        from rl_infra.learning.observation.assembler import sample_motion_state
        r = sample_motion_state(env.reference,self.reference_time,env.sample_dt)
        b, feet = env.base_index, env.reference_foot_ids
        contacts = [env.motion.arrays['contact_names'].tolist().index(n) for n in env.project_config.task.foot_names]
        def item(key, index=None):
            value = r[key][0]
            if index is not None:
                value = value[index]
            return value.detach().cpu().numpy().copy()
        return dict(ref_q=item('joint_pos'), ref_dq=item('joint_vel'),
                    ref_base_pos_w=item('body_pos_w', b), ref_base_quat_w=item('body_quat_w', b),
                    ref_base_lin_vel_w=item('body_lin_vel_w', b), ref_base_ang_vel_w=item('body_ang_vel_w', b),
                    ref_foot_pos_w=item('body_pos_w', feet), ref_contact=item('contact_state', contacts))

    def state(self, env):
        d, ids = env.robot.data, env.joint_ids
        return dict(measured_q=first(d.joint_pos[:, ids]), measured_dq=first(d.joint_vel[:, ids]),
                    computed_torque=first(d.computed_torque[:, ids]), applied_torque=first(d.applied_torque[:, ids]),
                    tau_est=np.full(len(ids), np.nan),
                    base_pos_w=first(d.root_link_pos_w-env.scene.env_origins),
                    base_quat_w=first(d.root_link_quat_w), base_lin_vel_w=first(d.root_link_lin_vel_w),
                    base_ang_vel_w=first(d.root_link_ang_vel_w), gyro_b=first(d.root_link_ang_vel_b),
                    accelerometer_b=np.full(3, np.nan),
                    foot_pos_w=first(d.body_link_pos_w[:, env.foot_ids]-env.scene.env_origins[:, None, :]),
                    foot_force_w=first(env.foot_contact.data.net_forces_w[:, self.foot_contacts]),
                    battery_voltage=np.nan, motor_temperature=np.full(len(ids), np.nan))

    def ids(self, env, phase):
        return dict(self.clock, step=self.step, episode=self.episode,
                    phase=phase, host_monotonic_s=time.monotonic(),
                    sim_time_s=(self.step + (phase == 'post_physics'))*env.step_dt)

    def pre_action(self, env, observation, raw):
        if self.pending:
            raise RuntimeError('Previous action has no post-physics sample')
        self.pending = True
        from rl_infra.learning.observation.assembler import reference_times
        self.reference_time = reference_times(env.rsi_start_frames*env.sample_dt,env.metric_steps,[1],
            env.step_dt,env.project_config.task.episode_length_s,env.period_s,
            periodic=env.periodic,sample_dt=env.sample_dt)[:,0]
        start = float(env.rsi_start_frames[0])*env.sample_dt
        elapsed = int(env.metric_steps[0])
        self.cycle = int((start+(elapsed+1)*env.step_dt)/env.period_s) if env.periodic else 0
        self.clock = dict(episode_step=elapsed,start_phase_s=start,
                          reference_time_s=float(self.reference_time[0]),cycle=self.cycle,
                          frame=int(self.reference_time[0]/env.sample_dt)%env.frame_count)
        self.recorder.write('control', dict(self.ids(env, 'pre_action'),
                            **self.reference(env), **self.state(env),
                            obs=first(observation), action=first(raw),
                            state_age_s=0., feedback_seq=self.step, device_time_s=np.nan))

    def post_physics(self, env, reward, components):
        if not self.pending:
            raise RuntimeError('Post-physics sample without policy input')
        state, reference = self.state(env), self.reference(env)
        failed, timeout = bool(env._metric_failed[0]), bool(env._metric_timeout[0])
        row = dict(self.ids(env, 'post_physics'), **state, **reference,
                   target_q=first(env.target), sent_q=first(env.target),
                   kp=env.robot.actuators['joints'].stiffness[0].detach().cpu().numpy(),
                   kd=env.robot.actuators['joints'].damping[0].detach().cpu().numpy(),
                   reward=float(reward[0]), failed=failed, timeout=timeout,
                   reset_after_sample=failed or timeout,
                   joint_rms_rad=float(np.sqrt(np.mean((state['measured_q']-reference['ref_q'])**2))),
                   base_error_m=float(np.linalg.norm(state['base_pos_w']-reference['ref_base_pos_w'])),
                   foot_error_m=np.linalg.norm(state['foot_pos_w']-reference['ref_foot_pos_w'], axis=-1))
        row.update({'reward_'+k: float(v[0]) for k, v in components.items()})
        row.update({'termination_'+k: bool(v[0]) for k, v in env._termination_reasons.items()})
        self.recorder.write('post_physics', row)
        if failed or timeout:
            self.episode += 1
            self.cycle = 0
        self.step += 1
        self.pending = False
