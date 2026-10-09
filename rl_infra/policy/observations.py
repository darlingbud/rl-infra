"""New observation contract, sparse history and control-time reference sampling.

No backend imports. Training and deployment must share this layout and clock.
"""
import math
import torch


from rl_infra.policy.observation_spec import PROPRIOCEPTION, REFERENCE, widths, validate_observation, layout


class SparseHistory:
    def __init__(self, count, offsets, term_widths, device):
        if not offsets or offsets[-1] != 0 or offsets != sorted(set(offsets)):
            raise ValueError('Invalid sparse history offsets')
        self.offsets = torch.tensor(offsets,device=device,dtype=torch.long)
        self.widths = tuple(term_widths)
        if not self.widths or min(self.widths) <= 0:
            raise ValueError('History requires positive term widths')
        self.data = torch.zeros(count,1-offsets[0],sum(term_widths),device=device)
        self.pending = torch.ones(count,device=device,dtype=torch.bool)
        self.cursor = -1

    def reset(self, ids):
        self.pending[ids] = True

    def push(self, frame, *, advance=True):
        if frame.shape != (self.data.shape[0],self.data.shape[2]):
            raise ValueError('History frame shape mismatch')
        if advance or self.cursor < 0:
            self.cursor = (self.cursor+1)%self.data.shape[1]
        self.data[:,self.cursor] = frame
        self.data[self.pending] = frame[self.pending,None,:]
        self.pending.fill_(False)
        selected = self.data[:,(self.cursor+self.offsets)%self.data.shape[1]]
        return torch.cat([v.flatten(1) for v in selected.split(self.widths,dim=-1)],dim=-1)


class ObservationAssembler:
    """One explicit layout for noisy Actor and clean Critic state dictionaries.

    No fallback widths, history allocation when unused, or implicit zero-filled
    privileged fields. A repeated read in the same control step is cached.
    """
    def __init__(self, config, sizes, count, device, groups=('actor','critic')):
        validate_observation(config)
        self.layouts = {group:layout(config,group,sizes) for group in groups}
        self.history_terms = {group:list(getattr(config,group+'_history_terms')) for group in groups}
        self.current_terms = {group:[entry['name'] for entry in description['terms']
                                    if entry['history_offsets'] is None]
                              for group,description in self.layouts.items()}
        self.histories = {group:SparseHistory(count,list(config.history_offsets),
                                             [sizes[name] for name in names],device)
                          for group,names in self.history_terms.items() if names}
        self.sizes, self.count = sizes, count
        self.cached_step, self.cached = None, None
        self.history_step = None

    def reset(self, ids):
        for history in self.histories.values():
            history.reset(ids)
        self.cached_step, self.cached = None, None

    def _join(self, names, state):
        values = []
        for name in names:
            value = state[name]
            if value.shape != (self.count,self.sizes[name]):
                raise ValueError('Observation shape mismatch: '+name)
            values.append(value)
        return torch.cat(values,dim=-1)

    def assemble(self, states, step):
        if self.cached is not None and step == self.cached_step:
            return self.cached
        result = {}
        for group in self.layouts:
            pieces = []
            if self.current_terms[group]:
                pieces.append(self._join(self.current_terms[group],states[group]))
            if group in self.histories:
                pieces.append(self.histories[group].push(self._join(self.history_terms[group],states[group]),
                                                         advance=step != self.history_step))
            result[group] = torch.cat(pieces,dim=-1) if len(pieces)>1 else pieces[0]
        self.cached_step, self.cached = step, result
        self.history_step = step
        return result


def reference_observations(arrays, times, sample_dt, base_index):
    """Batched reference fields [environment, sample, width], in reference base.

    The trajectory is origin-local; base height does not include environment
    spacing. World velocities are rotated, not differentiated or made relative.
    """
    from rl_infra.mdp.zest import conjugate, rotate
    pos = sample_uniform_reference(arrays['body_pos_w'][:,base_index],times,sample_dt)
    quat = sample_uniform_reference(arrays['body_quat_w'][:,base_index],times,sample_dt,quaternion=True)
    inverse = conjugate(quat)
    gravity = torch.zeros_like(pos)
    gravity[...,2] = -1
    return {
        'reference_base_height':pos[...,2:3],
        'reference_base_lin_vel_b':rotate(inverse,sample_uniform_reference(arrays['body_lin_vel_w'][:,base_index],times,sample_dt)),
        'reference_base_ang_vel_b':rotate(inverse,sample_uniform_reference(arrays['body_ang_vel_w'][:,base_index],times,sample_dt)),
        'reference_gravity_b':rotate(inverse,gravity),
        'reference_joint_pos':sample_uniform_reference(arrays['joint_pos'],times,sample_dt),
    }


def reference_state(arrays, start_phase_s, elapsed_steps, config, control_dt, horizon_s, sample_dt, base_index, *, periodic=True):
    """Current reference plus step-major preview using one episode-aware clock."""
    offsets = [config.reference_time_offset_steps]+list(config.future_reference_offsets)
    times = reference_times(start_phase_s,elapsed_steps,offsets,control_dt,horizon_s,
                            arrays['joint_pos'].shape[0]*sample_dt,periodic=periodic,sample_dt=sample_dt)
    fields = reference_observations(arrays,times,sample_dt,base_index)
    state = {name:value[:,0] for name,value in fields.items()}
    if config.future_reference_offsets:
        state['future_reference'] = torch.cat([fields[name][:,1:] for name in REFERENCE],dim=-1).flatten(1)
    return state


def reference_times(start_phase_s, elapsed_steps, offsets, control_dt, horizon_s, period_s, *, periodic=True, sample_dt=None):
    """Clamp episode-relative time FIRST, then wrap the RSI-shifted clip phase.

    The episode terminal state at horizon_s is a valid last reference sample.
    Elapsed steps are actual episode progress, not a staggered timeout counter.
    """
    if not all(math.isfinite(v) and v > 0 for v in (control_dt,horizon_s,period_s)):
        raise ValueError('Reference clock requires positive finite durations')
    future = torch.as_tensor(offsets,device=start_phase_s.device,dtype=start_phase_s.dtype)
    time = ((elapsed_steps[:,None]+future)*control_dt).clamp(0,horizon_s)
    phase = start_phase_s[:,None]+time
    if periodic:
        return phase.remainder(period_s)
    if sample_dt is None or sample_dt <= 0:
        raise ValueError('Nonperiodic clock requires sample_dt')
    return phase.clamp(0,max(0.,period_s-sample_dt))


def sample_motion_state(arrays, times, sample_dt):
    """One batched reference snapshot shared by action, termination and reward."""
    return {name:sample_uniform_reference(value,times,sample_dt,
                quaternion=name == 'body_quat_w',discrete=name == 'contact_state')
            for name,value in arrays.items()}


def sample_uniform_reference(array, times, sample_dt, *, quaternion=False, discrete=False):
    """Sample a periodic array; arbitrary control/reference rate ratio is supported."""
    if array.shape[0] < 1 or not math.isfinite(sample_dt) or sample_dt <= 0:
        raise ValueError('Invalid reference sampling grid')
    phase = times/sample_dt
    left = phase.floor().long().remainder(array.shape[0])
    a = array[left]
    if discrete:
        return a
    b = array[(left+1)%array.shape[0]]
    fraction = (phase-phase.floor()).reshape(*times.shape,*([1]*(array.ndim-1)))
    if not quaternion:
        return a+(b-a)*fraction
    # Shortest-path SLERP; near identity use normalized lerp to avoid 0/0.
    a = a/a.norm(dim=-1,keepdim=True)
    b = b/b.norm(dim=-1,keepdim=True)
    dot = (a*b).sum(-1,keepdim=True)
    b = torch.where(dot < 0,-b,b)
    dot = dot.abs().clamp(max=1.)
    angle = torch.acos(dot)
    denominator = torch.sin(angle).clamp_min(1e-8)
    spherical = (torch.sin((1-fraction)*angle)*a+torch.sin(fraction*angle)*b)/denominator
    linear = a+(b-a)*fraction
    value = torch.where(dot > .9995,linear,spherical)
    return value/value.norm(dim=-1,keepdim=True)
