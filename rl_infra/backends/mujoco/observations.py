"""Current NumPy Actor contract; deploy requires neither Torch nor Isaac."""
import numpy as np
from rl_infra.environment.robot.kinematics import quaternion_matrix

def yaw_from_quaternion(quat):
    """World yaw from a normalized wxyz quaternion."""
    w,x,y,z = np.asarray(quat,float)
    return float(np.arctan2(2.*(w*z+x*y),1.-2.*(y*y+z*z)))


class CommandedYawObservation:
    """Deployment actor contract for the AMP commanded-yaw task.

    The command is relative to the heading measured at RL hand-off. Unlike
    :class:`ActorObservation`, this contract has no trajectory clock: its action
    baseline is the fixed default joint pose used to create the training robot.
    """
    def __init__(self, config, default_joint_pos, *, turn_rate_limit, action_config=None):
        self.c = config
        self.action_config=action_config
        self.default = np.asarray(default_joint_pos,float).copy()
        self.turn_rate_limit = float(turn_rate_limit)
        self.target_yaw = 0.
        self.command_deg = 0.
        # Compatibility with the SDK runner's reference-oriented diagnostics.
        self.sample_dt = 1.
        self.cached = self.cached_step = None

    def set_command(self, measured_quat, yaw_delta_deg):
        self.command_deg = float(yaw_delta_deg)
        self.target_yaw = yaw_from_quaternion(measured_quat)+np.deg2rad(self.command_deg)
        self.cached = self.cached_step = None

    def reset(self, **_):
        self.cached = self.cached_step = None

    def target_reference(self, _step):
        return self.default

    def times(self, _step, offsets):
        return np.zeros(len(offsets),float)

    def command(self, _step):
        # Only consumed by the optional velocity-estimator dashboard.
        return 0., self.target_yaw

    def build(self, *, step, base_quat, omega_body, q, dq, raw, **_):
        if self.cached_step == step:
            return self.cached
        if self.action_config is not None:
            from rl_infra.learning.action.numpy import history_value
            raw=history_value(raw,self.action_config)
        heading=yaw_from_quaternion(base_quat)
        error=np.arctan2(np.sin(self.target_yaw-heading),np.cos(self.target_yaw-heading))
        state = dict(torso_ang_vel_b=np.asarray(omega_body),
                     torso_gravity_b=quaternion_matrix(base_quat).T@np.array([0.,0.,-1.]),
                     joint_pos=np.asarray(q),joint_vel=np.asarray(dq),last_action=np.asarray(raw),
                     command_yaw_error_sin=np.array([np.sin(error)]),
                     command_yaw_error_cos=np.array([np.cos(error)]),
                     command_turn_rate_limit=np.array([self.turn_rate_limit]))
        pieces=[np.asarray(state[name]).reshape(-1) for name in self.c.actor_terms]
        result=np.concatenate(pieces).astype(np.float32)[None]
        if not np.isfinite(result).all():
            raise ValueError('Non-finite commanded-yaw observation')
        self.cached_step,self.cached=step,result
        return result


def sample(array, times, dt, quaternion=False, discrete=False):
    phase = np.asarray(times)/dt
    left = np.floor(phase).astype(np.int64)%len(array)
    a,b = array[left],array[(left+1)%len(array)]
    if discrete:
        return a
    t = (phase-np.floor(phase)).reshape(*phase.shape,*([1]*(array.ndim-1)))
    if not quaternion:
        return a+(b-a)*t
    a = a/np.linalg.norm(a,axis=-1,keepdims=True)
    b = b/np.linalg.norm(b,axis=-1,keepdims=True)
    dot = np.sum(a*b,axis=-1,keepdims=True)
    b = np.where(dot<0,-b,b)
    dot = np.clip(np.abs(dot),0,1)
    angle = np.arccos(dot)
    value = np.where(dot>.9995,a+(b-a)*t,
        (np.sin((1-t)*angle)*a+np.sin(t*angle)*b)/np.maximum(np.sin(angle),1e-8))
    return value/np.linalg.norm(value,axis=-1,keepdims=True)


class ActorObservation:
    def __init__(self, config, reference, names, *, control_dt, horizon_s, base_index,
                 periodic=True, start_phase_s=0., continuous=False, action_config=None):
        self.c,self.r,self.names = config,reference,list(names)
        self.action_config=action_config
        self.dt,self.horizon,self.base = float(control_dt),float(horizon_s),base_index
        self.sample_dt = 1./float(reference['fps'])
        self.period = len(reference['joint_pos'])*self.sample_dt
        self.periodic,self.start = periodic,float(start_phase_s)
        self.continuous = continuous
        self.history_terms = list(config.actor_history_terms)
        self.current_terms = [n for n in config.actor_terms if n not in self.history_terms]
        self.offsets = np.array(config.history_offsets,dtype=int)
        if self.dt<=0 or self.horizon<=0 or self.sample_dt<=0:
            raise ValueError('Actor reference requires positive clock durations')
        self.reset()

    def reset(self, *, start_phase_s=None):
        if start_phase_s is not None:
            self.start = float(start_phase_s)
        # Real deployment aligns the whole reference to the measured heading before reset().
        # Rebuild here so the cache always reflects that alignment. At the common
        # control_dt == motion_dt case, reference observations land exactly on recorded
        # frames and avoid per-step SLERP, matrix construction and temporary arrays.
        quat = np.asarray(self.r['body_quat_w'][:,self.base])
        inverse = np.swapaxes(quaternion_matrix(quat),-1,-2)
        gravity = np.zeros((len(quat),3),dtype=np.float64)
        gravity[:,2] = -1.
        self.reference_frames = {
            'reference_base_height':np.asarray(self.r['body_pos_w'][:,self.base,2:3]),
            'reference_base_lin_vel_b':np.einsum(
                'nij,nj->ni',inverse,np.asarray(self.r['body_lin_vel_w'][:,self.base])),
            'reference_base_ang_vel_b':np.einsum(
                'nij,nj->ni',inverse,np.asarray(self.r['body_ang_vel_w'][:,self.base])),
            'reference_gravity_b':np.einsum('nij,nj->ni',inverse,gravity),
            'reference_joint_pos':np.asarray(self.r['joint_pos']),
        }
        self.buffer,self.cached,self.cached_step = None,None,None

    def reference_fields(self, times):
        """Sample reference observations, using direct frame gathers when exact."""
        phase = np.asarray(times,dtype=np.float64)/self.sample_dt
        nearest = np.rint(phase)
        if np.all(np.abs(phase-nearest) <= 1.e-7):
            indices = nearest.astype(np.int64)%len(self.r['joint_pos'])
            return {name:value[indices] for name,value in self.reference_frames.items()}
        r = self.r
        position = sample(r['body_pos_w'][:,self.base],times,self.sample_dt)
        quat = sample(r['body_quat_w'][:,self.base],times,self.sample_dt,quaternion=True)
        inverse = np.swapaxes(quaternion_matrix(quat),-1,-2)
        local = lambda value: np.einsum('nij,nj->ni',inverse,value)
        return {
            'reference_base_height':position[:,2:3],
            'reference_base_lin_vel_b':local(sample(
                r['body_lin_vel_w'][:,self.base],times,self.sample_dt)),
            'reference_base_ang_vel_b':local(sample(
                r['body_ang_vel_w'][:,self.base],times,self.sample_dt)),
            'reference_gravity_b':local(np.tile([0.,0.,-1.],(len(times),1))),
            'reference_joint_pos':sample(r['joint_pos'],times,self.sample_dt),
        }

    def times(self, step, offsets):
        """Reference times for one control step.

        A closed loop wraps; a one-shot clip clamps on its final frame, so the reference
        ends in a hold and the policy keeps being asked to stand where it landed.
        """
        elapsed = step*self.dt
        segment = np.floor(elapsed/self.horizon)*self.horizon if self.continuous else 0.
        time = self.start+segment+np.clip(elapsed-segment+np.asarray(offsets)*self.dt,0,self.horizon)
        return time%self.period if self.periodic else np.clip(time,0,self.period-self.sample_dt)

    def target_reference(self, step):
        return sample(self.r['joint_pos'],self.times(step,[1]),self.sample_dt)[0]

    def frame_index(self, step, offset=0):
        return int(np.floor(self.times(step,[offset])[0]/self.sample_dt))%len(self.r['joint_pos'])

    def reference_quaternion(self, step):
        return sample(self.r['body_quat_w'][:,self.base],self.times(step,[0]),self.sample_dt,quaternion=True)[0]

    def build(self, *, step, base_quat, omega_body, q, dq, raw, base_pos=None):
        if self.cached_step == step:
            return self.cached
        if self.action_config is not None:
            from rl_infra.learning.action.numpy import history_value
            raw=history_value(raw,self.action_config)
        c,r = self.c,self.r
        times = self.times(step,[c.reference_time_offset_steps]+list(c.future_reference_offsets))
        fields = self.reference_fields(times)
        state = {name:value[0] for name,value in fields.items()}
        state.update(torso_ang_vel_b=omega_body,
                     torso_gravity_b=quaternion_matrix(base_quat).T@np.array([0.,0.,-1.]),
                     joint_pos=q,joint_vel=dq,last_action=raw)
        if 'reference_yaw_error_sincos' in c.actor_terms or 'reference_base_position_error_xy' in c.actor_terms:
            target = sample(r['body_quat_w'][:,self.base], times[:1], self.sample_dt, quaternion=True)[0]
            a = np.asarray(base_quat, dtype=float)
            a = a / np.linalg.norm(a)
            target = target / np.linalg.norm(target)
            aw, ax, ay, az = a * np.array([1., -1., -1., -1.])
            bw, bx, by, bz = target
            w = aw*bw-ax*bx-ay*by-az*bz
            x = aw*bx+ax*bw+ay*bz-az*by
            y = aw*by-ax*bz+ay*bw+az*bx
            z = aw*bz+ax*by-ay*bx+az*bw
            error = np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))
            state['reference_yaw_error_sincos'] = np.array([np.sin(error), np.cos(error)])
            if 'reference_base_position_error_xy' in c.actor_terms:
                if base_pos is None:
                    raise ValueError('Position-error observation requires measured base_pos in aligned world frame')
                target_pos = sample(r['body_pos_w'][:,self.base], times[:1], self.sample_dt)[0]
                forward = quaternion_matrix(target)[:2, 0]
                c_heading, s_heading = forward / np.sqrt(forward @ forward + 1e-9)
                dx, dy = (np.asarray(base_pos)-target_pos)[:2]
                state['reference_base_position_error_xy'] = np.array([c_heading*dx+s_heading*dy, -s_heading*dx+c_heading*dy])
        if c.future_reference_offsets:
            state['future_reference'] = np.concatenate(
                [fields[n][1:] for n in c.future_reference_terms],axis=-1).reshape(-1)
        pieces = [np.asarray(state[n]).reshape(-1) for n in self.current_terms]
        if self.history_terms:
            values = [np.asarray(state[n]).reshape(-1) for n in self.history_terms]
            frame = np.concatenate(values)
            if self.buffer is None:
                self.buffer = np.tile(frame,(1-self.offsets[0],1))
                self.cursor = 0
            else:
                if step != self.cached_step+1:
                    raise ValueError('Actor history requires contiguous control steps')
                self.cursor = (self.cursor+1)%len(self.buffer)
                self.buffer[self.cursor] = frame
            history = self.buffer[(self.cursor+self.offsets)%len(self.buffer)]
            pieces.extend(v.reshape(-1) for v in np.split(history,np.cumsum([len(v) for v in values])[:-1],axis=1))
        result = np.concatenate(pieces).astype(np.float32)[None]
        if not np.isfinite(result).all():
            raise ValueError('Non-finite observation')
        self.cached_step,self.cached = step,result
        return result
