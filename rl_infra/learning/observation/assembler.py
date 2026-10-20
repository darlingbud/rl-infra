"""New observation contract, sparse history and control-time reference sampling.

No backend imports. Training and deployment must share this layout and clock.
"""
import math
import torch


from rl_infra.learning.observation.spec import PROPRIOCEPTION, REFERENCE, widths, validate_observation, layout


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
    from rl_infra.environment.robot.quaternion import conjugate, rotate
    pos = sample_uniform_reference(arrays['body_pos_w'][:,base_index],times,sample_dt)
    quat = sample_uniform_reference(arrays['body_quat_w'][:,base_index],times,sample_dt,quaternion=True)
    inverse = conjugate(quat)
    gravity = torch.zeros_like(pos)
    gravity[...,2] = -1
    return {
        # 辅助字段：不直接进入 Actor/future_reference；Isaac Lab 在施加轨迹锚定变换后，
        # 用它与仿真真实姿态计算 Critic-only 的相对旋转 6D。
        'reference_base_quat_w':quat,
        'reference_base_height':pos[...,2:3],
        'reference_base_lin_vel_b':rotate(inverse,sample_uniform_reference(arrays['body_lin_vel_w'][:,base_index],times,sample_dt)),
        'reference_base_ang_vel_b':rotate(inverse,sample_uniform_reference(arrays['body_ang_vel_w'][:,base_index],times,sample_dt)),
        'reference_gravity_b':rotate(inverse,gravity),
        'reference_joint_pos':sample_uniform_reference(arrays['joint_pos'],times,sample_dt),
    }


def relative_rotation_6d(actual_quat, reference_quat):
    """`actual⁻¹ ⊗ reference` 的 6D 旋转表示 `[R·x̂, R·ẑ]`。

    输入均为 wxyz、局部到世界的四元数。这里先在 SO(3) 上求相对旋转，绝不能把两个
    6D 表示直接相减。该特征包含真实 yaw，只能用于 Critic/训练诊断等特权通道。
    """
    from rl_infra.environment.robot.quaternion import conjugate, multiply, rotate
    actual = actual_quat / torch.linalg.vector_norm(actual_quat, dim=-1, keepdim=True).clamp_min(1e-12)
    reference = reference_quat / torch.linalg.vector_norm(reference_quat, dim=-1, keepdim=True).clamp_min(1e-12)
    error = multiply(conjugate(actual), reference)
    x_axis = torch.zeros_like(error[..., :3])
    z_axis = torch.zeros_like(error[..., :3])
    x_axis[..., 0] = 1
    z_axis[..., 2] = 1
    return torch.cat((rotate(error, x_axis), rotate(error, z_axis)), dim=-1)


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
    period_s (and periodic) may be per-environment tensors, since multiple clips
    in one library have different clip lengths.
    """
    if not all(math.isfinite(v) and v > 0 for v in (control_dt,horizon_s)):
        raise ValueError('Reference clock requires positive finite durations')
    future = torch.as_tensor(offsets,device=start_phase_s.device,dtype=start_phase_s.dtype)
    time = ((elapsed_steps[:,None]+future)*control_dt).clamp(0,horizon_s)
    return wrap_phase(start_phase_s[:,None]+time, period_s, periodic=periodic, sample_dt=sample_dt)


def wrap_phase(phase, period_s, *, periodic=True, sample_dt=None):
    """轨迹内时间语义的**唯一实现**：闭合轨迹取模环绕，一次性轨迹停在末帧。

    训练（episode 时钟）与可视化（播放游标）共用它，避免两边各写一份"环绕还是停住"
    的判定 —— 那正是过去预览与训练分叉的来源之一。`phase`/`period_s`/`periodic`
    可以逐 env（多条轨迹长度不同，也可能混着一次性轨迹）。
    """
    if torch.is_tensor(period_s):
        if not bool(((period_s > 0) & torch.isfinite(period_s)).all()):
            raise ValueError('Reference clock requires positive finite clip periods')
    elif not (math.isfinite(period_s) and period_s > 0):
        raise ValueError('Reference clock requires positive finite durations')
    if isinstance(periodic, torch.Tensor):
        if not bool(periodic.all()) and (sample_dt is None or sample_dt <= 0):
            raise ValueError('Nonperiodic clock requires sample_dt')
        follow = (period_s-sample_dt).clamp_min(0) if sample_dt else period_s
        return torch.where(periodic, phase.remainder(period_s), torch.minimum(phase, follow))
    if periodic:
        return phase.remainder(period_s)
    if sample_dt is None or sample_dt <= 0:
        raise ValueError('Nonperiodic clock requires sample_dt')
    if torch.is_tensor(period_s):
        return torch.minimum(phase, (period_s-sample_dt).clamp_min(0))
    return phase.clamp(0,max(0.,period_s-sample_dt))


def sample_motion_state(arrays, times, sample_dt):
    """One batched reference snapshot shared by action, termination and reward."""
    return {name:sample_uniform_reference(value,times,sample_dt,
                quaternion=name == 'body_quat_w',discrete=name == 'contact_state')
            for name,value in arrays.items()}


def motion_end_mask(frames, clip_ids, clip_frame_counts, clip_periodic, *, terminate_at_motion_end=False):
    """哪些 env 因为"参考轨迹播到尾帧"而该结束这一集。

    闭合轨迹（periodic）在末帧之后环绕回开头，不因末帧结束；一次性轨迹播到末帧即结束。
    `terminate_at_motion_end` 打开时闭合轨迹也在末帧结束（"只播一遍就重开"的用法）。
    判定是**逐 env**的：库里可以同时混有闭合轨迹与一次性轨迹，各按各的语义收尾。
    """
    reached = frames >= clip_frame_counts[clip_ids]-1
    if terminate_at_motion_end:
        return reached
    return reached & ~clip_periodic[clip_ids]


def merge_clip_batches(into, mask, values):
    """把某条轨迹小批的采样结果写回整批张量（首次出现时按该小批的形状/类型分配）。

    `into` 为空字典开始、逐轨迹累积；每条 env 恰好属于一条轨迹，所以不会漏填。
    """
    for name, value in values.items():
        if name not in into:
            into[name] = torch.zeros((int(mask.numel()),)+tuple(value.shape[1:]),
                                     dtype=value.dtype, device=value.device)
        into[name][mask] = value
    return into


def clip_batches(reference, clip_ids, clip_starts, clip_counts):
    """按 env 所属轨迹产出 `(轨迹号, 掩码, 该轨迹的参考表切片)`。

    参考表是把各轨迹首尾拼接而成的，需要按轨迹切开再用单轨迹的采样函数 —— 否则
    插值会跨过轨迹边界（例如第一条轨迹的末帧与第二条的首帧混合）。
    """
    for index, (start, count) in enumerate(zip(clip_starts, clip_counts)):
        mask = clip_ids == index
        if not bool(mask.any()):
            continue
        # 起点/长度可能是 numpy 标量、0 维张量或 CUDA 张量：一律转成 python int 再切片，
        # 否则张量切片会被 numpy/torch 来回转换（CUDA 张量转 numpy 会直接报错）。
        start, count = int(start), int(count)
        yield index, mask, {name: value[start:start+count] for name, value in reference.items()}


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
