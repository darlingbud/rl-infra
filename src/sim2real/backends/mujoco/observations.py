"""Current NumPy Actor contract; deploy requires neither Torch nor Isaac."""
import numpy as np
from sim2real.artifacts.kinematics import quaternion_matrix

REFERENCE = ('reference_base_height','reference_base_lin_vel_b','reference_base_ang_vel_b',
             'reference_gravity_b','reference_joint_pos')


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
                 periodic=True, start_phase_s=0., continuous=False):
        self.c,self.r,self.names = config,reference,list(names)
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
        self.buffer,self.cached,self.cached_step = None,None,None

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

    def build(self, *, step, base_quat, omega_body, q, dq, raw):
        if self.cached_step == step:
            return self.cached
        c,r = self.c,self.r
        times = self.times(step,[c.reference_time_offset_steps]+list(c.future_reference_offsets))
        position = sample(r['body_pos_w'][:,self.base],times,self.sample_dt)
        quat = sample(r['body_quat_w'][:,self.base],times,self.sample_dt,quaternion=True)
        inverse = np.stack([quaternion_matrix(value).T for value in quat])
        local = lambda value: np.einsum('nij,nj->ni',inverse,value)
        fields = {
            'reference_base_height':position[:,2:3],
            'reference_base_lin_vel_b':local(sample(r['body_lin_vel_w'][:,self.base],times,self.sample_dt)),
            'reference_base_ang_vel_b':local(sample(r['body_ang_vel_w'][:,self.base],times,self.sample_dt)),
            'reference_gravity_b':local(np.tile([0.,0.,-1.],(len(times),1))),
            'reference_joint_pos':sample(r['joint_pos'],times,self.sample_dt),
        }
        state = {name:value[0] for name,value in fields.items()}
        state.update(torso_ang_vel_b=omega_body,
                     torso_gravity_b=quaternion_matrix(base_quat).T@np.array([0.,0.,-1.]),
                     joint_pos=q,joint_vel=dq,last_action=raw)
        if c.future_reference_offsets:
            state['future_reference'] = np.concatenate([fields[n][1:] for n in REFERENCE],axis=-1).reshape(-1)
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
