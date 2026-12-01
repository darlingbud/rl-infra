"""Public task clock, interpolation and boundaries in seconds and clip-local frames."""
import math
import torch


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
        return torch.where(periodic, phase.remainder(period_s), torch.minimum(phase.clamp_min(0), follow))
    if periodic:
        return phase.remainder(period_s)
    if sample_dt is None or sample_dt <= 0:
        raise ValueError('Nonperiodic clock requires sample_dt')
    if torch.is_tensor(period_s):
        return torch.minimum(phase.clamp_min(0), (period_s-sample_dt).clamp_min(0))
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
    return interpolate(a,b,phase-phase.floor(),quaternion=quaternion)


def interpolate(a,b,fraction,*,quaternion=False):
    fraction = fraction.reshape(*fraction.shape,*([1]*(a.ndim-fraction.ndim)))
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


def offset_frames(frames, offsets, clip_id, clip_start, clip_end, *, boundary='clamp'):
    """Global concatenated frame indices; never interpolate across clips."""
    start,end = clip_start[clip_id[frames]],clip_end[clip_id[frames]]
    offsets = torch.as_tensor(offsets,device=frames.device,dtype=frames.dtype)
    value = frames[...,None]+offsets
    if boundary == 'clamp':
        return torch.maximum(start[...,None],torch.minimum(value,end[...,None]))
    if boundary == 'loop':
        return start[...,None]+(value-start[...,None]).remainder((end-start+1)[...,None])
    raise ValueError('Unknown reference boundary: '+boundary)


def sample_trajectory(arrays,times,clip_ids,starts,counts,sample_dt,*,boundary='clamp'):
    """Sample concatenated clips at clip-local seconds; neighbours stay in clip."""
    if boundary not in ('clamp','loop'):
        raise ValueError('Unknown reference boundary: '+boundary)
    start,count=starts[clip_ids],counts[clip_ids]
    phase=wrap_phase(times,count*sample_dt,periodic=boundary == 'loop',sample_dt=sample_dt)/sample_dt
    left=phase.floor().long().clamp_min(0)
    right=(left+1).remainder(count) if boundary == 'loop' else torch.minimum(left+1,count-1)
    left=torch.minimum(left,count-1)
    result={}
    for key,value in arrays.items():
        a,b=value[start+left],value[start+right]
        result[key]=a if key == 'contact_state' else interpolate(a,b,phase-phase.floor(),quaternion=key.endswith('_quat_w'))
    return result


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
