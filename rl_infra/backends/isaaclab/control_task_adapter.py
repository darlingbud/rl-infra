"""Isaac Lab Go2 state adapter into shared reference-tracking task calculations.

State contains link-root p/quat/v/w, policy-order q/dq, actual PhysX joint
acceleration, computed torque, base contact force and four foot contact forces.
All world positions are environment-origin local. Auxiliary sensors are learned
outputs of the world model, never filled with zero during imagination.
Before the first physical step of an episode these measurements are unavailable
and captured as zero; subsequent imagined steps keep their predicted sensors.
"""
from pathlib import Path
from rl_infra.learning.action.residual import history_value
import torch
from rl_infra.environment.robot.quaternion import orientation_error_squared
from rl_infra.environment.task.reference_tracking.rotations import quat_to_mat, mat_to_quat
from rl_infra.environment.robot.foot_kinematics import FootKinematics
from rl_infra.environment.robot.robot_asset import contained
from rl_infra.environment.robot.auxiliary import episode_measurement
from rl_infra.environment.robot.state import RobotState
from rl_infra.learning.observation.assembler import ObservationAssembler, reference_state
from rl_infra.environment.motion.sampling import sample_motion_state, reference_times, motion_end_mask
from rl_infra.learning.reward.tracking import evaluate


def foot_boundary_disagreements(shared, physical, shared_error, physical_error, threshold, tolerance):
    """Hard comparisons can disagree where FP32 FK errors straddle a threshold.

    Only foot-position comparisons may differ, and both measured errors must
    lie within the same physical parity tolerance of the configured guard.
    """
    others=torch.stack([shared[k] == physical[k] for k in shared if k != 'foot_position']).all(0)
    return (others & (shared['foot_position'] != physical['foot_position'])
            & ((shared_error-threshold).abs() <= tolerance)
            & ((physical_error-threshold).abs() <= tolerance))


class IsaacLabGo2Adapter:
    def __init__(self, env, asset_path):
        self.env, self.c = env, env.project_config
        self.n = len(env.joint_ids)
        self.widths = tuple(RobotState.field_widths(self.n).values())
        self.state_dim = sum(self.widths)
        self.shared_task = env.reference_tracking_task
        self.fk = FootKinematics(contained(Path(asset_path).parent,env.asset['entrypoint']),
                                 env.motion.arrays['joint_names'].tolist())
        from rl_infra.learning.action.scale import resolve_scale
        self.action_scale=torch.tensor(resolve_scale(self.c.action.scale,env.motion.arrays['joint_names'].tolist()),
            device=env.reference['joint_pos'].device,dtype=torch.float32)
        self.reference_tables=[{k:v[int(start):int(start)+count] for k,v in env.reference.items()}
            for start,count in zip(env.motion.clip_starts,env.clip_layout)]
        self.periodic_flags=[clip.periodic for clip in env.motion.clips]
        self.context_names = list(env.dr.critic_state())
        self.context_widths = [env.dr.critic_state()[k].shape[-1] for k in self.context_names]
        self.context_dim = sum(self.context_widths)
        self.observation_assembler = ObservationAssembler(
            self.c.observation, env.observation_sizes, env.num_envs, env.device)

    @property
    def adaptive_sampler(self):
        return self.env.adaptive_sampler

    def observation_history_snapshot(self):
        """Capture the physical layout's full frame buffers for replay."""
        if not self.observation_assembler.histories:
            return None
        return self.env.observation_assembler.snapshot()

    def unpack(self, s):
        return tuple(s.split(self.widths, -1))

    def named_state(self, s):
        """Decode the learner/world-model vector into the shared named contract."""
        return RobotState.from_tensor(s, self.n)

    def capture_named_state(self):
        e=self.env; d=e.robot.data
        measured=lambda value: episode_measurement(value,e.metric_steps)
        from rl_infra.config.reward import torque_input_semantic
        torque = (
            d.computed_torque
            if torque_input_semantic(self.c.reward.zest) == "nominal_pd_demand"
            else d.applied_torque
        )
        return RobotState(
            root_position_w=(d.root_link_pos_w-e.scene.env_origins).clone(),
            root_orientation_wxyz=d.root_link_quat_w.clone(),
            root_linear_velocity_w=d.root_link_lin_vel_w.clone(),
            root_angular_velocity_w=d.root_link_ang_vel_w.clone(),
            joint_position=d.joint_pos[:,e.joint_ids].clone(),
            joint_velocity=d.joint_vel[:,e.joint_ids].clone(),
            joint_acceleration=measured(d.joint_acc[:,e.joint_ids]).clone(),
            joint_torque=measured(torque[:,e.joint_ids]).clone(),
            base_contact_force_w=measured(e.base_contact.data.net_forces_w.sum(1)).clone(),
            foot_contact_force_w=measured(
                e.foot_contact.data.net_forces_w[:,e.reward_contact_ids].flatten(1)
            ).clone(),
        )

    def capture(self):
        return self.capture_named_state().to_tensor()

    def context(self):
        return torch.cat([self.env.dr.critic_state()[k] for k in self.context_names],-1).clone()

    def clock(self):
        e=self.env
        return torch.stack((e.clip_ids.float(),e.rsi_start_frames.float()*e.sample_dt,
                            e.metric_steps.float()), -1).clone()

    @staticmethod
    def advance(clock, steps=1):
        return clock + clock.new_tensor([0,0,steps])

    def references(self, clock, *, observation=False):
        e=self.env; out={}
        # Clock IDs are reference metadata, never differentiable model state.
        # Transfer active IDs once; do not launch samplers for all unused clips.
        for i in clock[:,0].long().unique(sorted=True).tolist():
            count=e.clip_layout[i]
            mask=clock[:,0].long() == i
            arrays=self.reference_tables[i]
            if observation:
                fields=reference_state(arrays,clock[mask,1],clock[mask,2],self.c.observation,
                    e.step_dt,self.c.task.episode_length_s,e.sample_dt,e.base_index,
                    periodic=self.periodic_flags[i])
            else:
                times=reference_times(clock[mask,1],clock[mask,2],[0],e.step_dt,
                    self.c.task.episode_length_s,count*e.sample_dt,
                    periodic=self.periodic_flags[i],sample_dt=e.sample_dt)[:,0]
                fields=sample_motion_state(arrays,times,e.sample_dt)
            for key,value in fields.items():
                if key not in out:
                    out[key]=value.new_empty((len(clock),)+value.shape[1:])
                out[key][mask]=value
        return out

    def action_target(self,action,clock):
        from rl_infra.learning.action.tensor import action_target
        from rl_infra.learning.action.residual import standing_pose
        baseline=(standing_pose(self.c.robot,self.env.robot.data.default_joint_pos[0,self.env.joint_ids])
                  if self.c.action.kind == 'default_pose_residual'
                  else self.references(self.advance(clock))['joint_pos'])
        return action_target(action,baseline,self.c.action,self.env.action_lower,self.env.action_upper,scale=self.action_scale)

    def truncated(self,clock):
        e=self.env; clip=clock[:,0].long()
        times=reference_times(clock[:,1],clock[:,2],[0],e.step_dt,
            self.c.task.episode_length_s,e.clip_period_s[clip,None],
            periodic=e.clip_periodic[clip,None],sample_dt=e.sample_dt)[:,0]
        frames=(times/e.sample_dt).floor().long().clamp(max=e.clip_frame_counts[clip]-1)
        clip_end=motion_end_mask(frames,clip,e.clip_frame_counts,e.clip_periodic,
            terminate_at_motion_end=self.c.task.terminate_at_motion_end)
        import math
        return (clock[:,2] >= math.ceil(self.c.task.episode_length_s/e.step_dt)) | clip_end

    def bodies(self,s):
        p,q,v,w,j,dj,*_=self.unpack(s)
        lp,lr,lv,lw=self.fk.torch(j,dj,full=True)
        R=quat_to_mat(q); foot_offset=(R[:,None]@lp[...,None])[...,0]
        fp=p[:,None]+foot_offset
        fr=R[:,None]@lr
        fv=v[:,None]+torch.cross(w[:,None].expand_as(foot_offset),foot_offset,dim=-1)+(R[:,None]@lv[...,None])[...,0]
        return fp,mat_to_quat(fr),fv

    def terms(self,s,clock):
        state=self.named_state(s)
        fp,fq,fv=self.bodies(s)
        ref=self.references(clock)
        evaluation=self.shared_task.evaluate(
            state,ref,fp,fq,state.base_contact_force_w)
        return (evaluation.current,evaluation.reference,fv,evaluation.failed,
                evaluation.errors)

    def termination(self,current,reference,base_force):
        return self.shared_task.termination(current,reference,base_force)

    def reward(self,s,clock,action,previous,*,previous_joint_velocity=None):
        e=self.env
        current,reference,fv,failed,errors=self.terms(s,clock)
        state=self.named_state(s)
        if self.c.reward.zest.input_semantics == 'control_transition_v1':
            if previous_joint_velocity is None:
                raise ValueError('control_transition_v1 requires pre-transition joint velocity')
            from rl_infra.learning.reward.control_transition import evaluate_transition
            reward,components,tracking=evaluate_transition(current,reference,history_value(action,self.c.action),previous,
                previous_joint_velocity,self.action_target(action,self.advance(clock,-1)),
                e.transition_kp,e.transition_kd,e.effort,e.action_lower,e.action_upper,
                e.reward_config,e.step_dt,termination=self.c.termination)
        else:
            reward,components,tracking=evaluate(current,reference,history_value(action,self.c.action),previous,
                state.joint_acceleration,state.joint_torque,
                e.action_lower,e.action_upper,-e.effort,e.effort,failed,e.reward_config,e.step_dt,
                foot_velocity_w=fv,contact_force_w=state.foot_contact_force_w.reshape(-1,4,3),
                selected_tracking=e.tracking_names)
        return reward,tracking,failed,errors

    def survival(self,s,clock):
        """Smooth each native numerical failure guard; hard task remains unchanged.

        Dimensionless margins share all native thresholds. Product survival
        softens contact, z/xy/foot/orientation/speed rather than ignoring a guard.
        """
        state=self.named_state(s)
        p,q,v=state.root_position_w,state.root_orientation_wxyz,state.root_linear_velocity_w
        bf=state.base_contact_force_w
        current,reference,_,failed,err=self.terms(s,clock)
        if self.c.termination.kind == 'height_tilt_v1':
            from rl_infra.environment.task.termination import soft_failure
            from rl_infra.environment.task.termination import root_errors
            height,tilt,_,_=root_errors(current,reference)
            z=self.c.termination; temperature=self.c.algorithm.model.termination_temperature
            return 1-soft_failure(height,tilt,z.height_error_m,z.tilt_error,
                                  temperature*z.height_error_m,temperature*z.tilt_error)
        c=self.c.task; qw,qx,qy,qz=q.unbind(-1)
        roll=torch.atan2(2*(qw*qx+qy*qz),1-2*(qx.square()+qy.square()))
        pitch=torch.asin((2*(qw*qy-qz*qx)).clamp(-1+1e-6,1-1e-6))
        margins=torch.stack((1-bf.norm(dim=-1)/c.base_contact_force_n,
            1-err['base_height_error_m']/c.base_height_error_m,
            1-err['base_horizontal_error_m']/c.base_horizontal_error_m,
            1-roll.abs()/c.base_roll_pitch_rad,1-pitch.abs()/c.base_roll_pitch_rad,
            1-orientation_error_squared(q,reference.base_quat_w)/c.base_orientation_abort_rad**2,
            1-err['foot_position_max_m']/c.foot_position_error_m,
            1-v.norm(dim=-1)/c.base_speed_m_s),-1)
        return torch.sigmoid(margins/self.c.algorithm.model.termination_temperature).prod(-1)

    def observations(self,s,clock,last,context,tracking,*,history_state=None,
                     advance_history=False,return_history=False,
                     apply_observation_noise=True):
        e=self.env
        state=self.named_state(s)
        bf,ff=state.base_contact_force_w,state.foot_contact_force_w
        # Also applies when restoring replay recorded before reset validity was fixed.
        bf=episode_measurement(bf,clock[:,2]); ff=episode_measurement(ff,clock[:,2])
        fp,fq,fv=self.bodies(s)
        ref=self.references(clock,observation=True)
        phase=(((clock[:,1]+clock[:,2]*e.step_dt)%e.clip_period_s[clock[:,0].long()])/
               e.clip_period_s[clock[:,0].long()])[:,None]
        context_fields=dict(zip(self.context_names,context.split(self.context_widths,-1)))
        fields=self.shared_task.observations(
            state,ref,history_value(last,self.c.action),fp,fv,bf,
            ff.reshape(-1,4,3),tracking,phase,context_fields)
        randomization = getattr(self.env, 'dr', None)
        strength = getattr(randomization, 'env_strength', 1.0)
        actor_fields = (
            self.shared_task.actor_observations(fields, strength=strength)
            if apply_observation_noise else fields
        )
        organized,updated_history=self.observation_assembler.assemble_with_history(
            {'actor':actor_fields,'critic':fields},history_state,
            advance_history=advance_history)
        if return_history:
            return organized['actor'],organized['critic'],updated_history
        return organized['actor'],organized['critic']


class TransitionObserver:
    """Capture s1 and its critic observation before DirectRLEnv auto-reset."""
    def __init__(self, task):
        self.task=task
        self.last=None
        self.max_reward_error=0.
        self.max_foot_position_error=0.
        self.max_actor_error=0.
        self.max_critic_error=0.
        self.termination_boundary_disagreements=0

    @torch.no_grad()
    def check_observations(self,observations):
        e=self.task.env
        actor,critic=self.task.observations(self.task.capture(),self.task.clock(),
            e.raw,self.task.context(),e.tracking_rewards,
            history_state=e.observation_assembler.snapshot(),
            apply_observation_noise=False)
        actor_difference = actor - observations['policy']
        randomization = self.task.c.randomization
        noise = randomization.observation_noise
        if randomization.enabled and noise.enabled:
            # The live actor is intentionally perturbed. Keep parity strict on
            # every other policy field while excluding only selected noisy terms.
            allowed = torch.zeros_like(actor_difference, dtype=torch.bool)
            for entry in self.task.observation_assembler.layouts['actor']['terms']:
                if noise.std.get(entry['name'], 0.) > 0:
                    start, end = entry['offset'], entry['offset'] + entry['length']
                    allowed[:, start:end] = True
            actor_difference = actor_difference.masked_fill(allowed, 0)
        ae=actor_difference.abs().max().item()
        ce=(critic-observations['critic']).abs().max().item()
        self.max_actor_error=max(self.max_actor_error,ae)
        self.max_critic_error=max(self.max_critic_error,ce)
        if ae > 5e-4 or ce > 5e-4:
            raise RuntimeError(f'Go2 observation physical parity failed: actor={ae}, critic={ce}')

    @torch.no_grad()
    def post_physics(self,env,reward,components):
        s=self.task.capture(); clock=self.task.clock(); context=self.task.context()
        predicted,tracking,failed,errors=self.task.reward(s,clock,env.raw,env.previous,
            previous_joint_velocity=env.transition_previous_qd if env.transition_reward else None)
        mismatch=failed != env._metric_failed
        if mismatch.any():
            current,reference,_,_,_=self.task.terms(s,clock)
            reasons,_,_=self.task.termination(current,reference,self.task.unpack(s)[8])
            boundary=foot_boundary_disagreements(reasons,env._termination_reasons,
                errors['foot_position_max_m'],env.foot_error_vector.norm(dim=-1).amax(-1),
                self.task.c.task.foot_position_error_m,5e-4)
            if not bool((~mismatch | boundary).all()):
                ids=(mismatch & ~boundary).nonzero().flatten().tolist()
                raise RuntimeError(f'Go2 termination physical parity failed outside foot boundary: envs={ids}')
            self.termination_boundary_disagreements+=int(mismatch.sum())
            # Compare continuous reward terms using the authoritative PhysX
            # termination mask. Replay always retains the original native reward
            # and dones; imagination keeps the configured reconstructed guard.
            survival=self.task.env.reward_config.terms.get('survival')
            if survival is not None:
                predicted=predicted+(failed.float()-env._metric_failed.float())*survival.weight*env.step_dt
        _,critic,_=self.task.observations(s,clock,env.raw,context,env.tracking_rewards,
            history_state=env.observation_assembler.snapshot(),advance_history=True,
            return_history=True,apply_observation_noise=False)
        fp,_,_=self.task.bodies(s)
        foot_error=(fp-(env.robot.data.body_link_pos_w[:,env.keybody_ids]-env.scene.env_origins[:,None])).abs().max().item()
        reward_error=(predicted-reward).abs().max().item()
        self.max_reward_error=max(self.max_reward_error,reward_error)
        self.max_foot_position_error=max(self.max_foot_position_error,foot_error)
        if foot_error > 5e-4 or reward_error > 5e-4:
            ids=(failed != env._metric_failed).nonzero().flatten()
            detail=dict(indices=ids.tolist(),shared_failed=failed[ids].tolist(),
                physical_failed=env._metric_failed[ids].tolist(),
                physical_reasons={k:v[ids].tolist() for k,v in env._termination_reasons.items()},
                shared_errors={k:v[ids].tolist() for k,v in errors.items()})
            raise RuntimeError(f'Go2 FK/task physical parity failed: foot={foot_error}, reward={reward_error}, detail={detail}')
        if env.diagnostics_enabled:
            ended=env._metric_failed|env._metric_timeout
            env.metrics.add('Termination/failure_transition_fraction',env._metric_failed)
            env.metrics.add('Termination/timeout_transition_fraction',env._metric_timeout)
            env.metrics.add('Episode/success_episode_fraction',(~env._metric_failed)[ended])
            env.metrics.add('Control/raw_action_abs_mean',env.raw.abs())
            env.metrics.add('Control/torque_abs_nm',env.robot.data.computed_torque[:,env.joint_ids].abs())
            env.metrics.add('Control/joint_acceleration_rms_rad_s2',env.robot.data.joint_acc[:,env.joint_ids],mode='rms')
            for index,clip in enumerate(env.motion.clips):
                selected=env.clip_ids==index
                env.metrics.add(f'Motion/{clip.name}/transition_fraction',selected)
                env.metrics.add(f'Motion/{clip.name}/reward_per_step',reward[selected])
                env.metrics.add(f'Motion/{clip.name}/tracking_score',env.tracking_rewards[selected].mean(-1))
        self.last=dict(s1=s,clock1=clock,context=context,next_critic=critic,
            terminated=env._metric_failed.clone(),ended=(env._metric_failed|env._metric_timeout).clone(),
            reward=reward.clone(),tracking=env.tracking_rewards.clone())
