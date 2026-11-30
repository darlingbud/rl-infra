"""ZEST-style adaptive RSI with configurable frame bins."""
import math
import torch


from rl_infra.config.rsi import validate_rsi


def episode_similarity(similarity_sum, elapsed_steps, episode_clock, max_steps,
                       *, motion_steps=None):
    """Normalize by the available horizon, not the time survived.

    episode_clock includes the runner's initial stagger; elapsed_steps does not.
    Their difference recovers that offset without extra per-step buffers.
    motion_steps is the horizon from the RSI start to the terminal motion frame;
    looping episodes without motion-end termination must leave it unset.
    """
    horizon = elapsed_steps + (max_steps - episode_clock).clamp_min(0)
    if motion_steps is not None:
        horizon = torch.minimum(horizon, motion_steps.clamp_min(1))
    return (similarity_sum / horizon.clamp_min(1)).clamp(0, 1)


def episode_motion_horizon_steps(start_frames, clip_ids, clip_frame_counts,
                                 clip_periodic, *, max_steps, sample_dt,
                                 control_dt, terminate_at_motion_end):
    """Return the available transition horizon from each RSI start frame.

    Nonperiodic clips end at their last frame. Periodic clips only end at that
    boundary when ``terminate_at_motion_end`` is enabled; otherwise their
    available horizon is the episode budget. A periodic start on the final
    frame has one complete cycle available before its next terminal frame.
    """
    clip_frames = clip_frame_counts[clip_ids]
    periodic = clip_periodic[clip_ids]
    remaining_frames = clip_frames - 1 - start_frames
    if terminate_at_motion_end:
        remaining_frames = torch.where(
            periodic & (remaining_frames == 0), clip_frames, remaining_frames)
    motion_steps = torch.ceil(
        remaining_frames.clamp_min(0) * (sample_dt / control_dt)
    ).long()
    if not terminate_at_motion_end:
        motion_steps = torch.where(
            periodic,
            torch.full_like(motion_steps, int(max_steps)),
            motion_steps,
        )
    return motion_steps.clamp_min(1)


class AdaptiveFrameSampler:
    """ZEST 式自适应 RSI；分桶覆盖**所有轨迹**的联合帧空间。

    `layout` 是每条轨迹的帧数（`[T0, T1, ...]`；单条轨迹可直接传 int）。桶在联合帧空间
    上**按轨迹边界切开**，所以每个桶只属于一条轨迹、桶内帧号不会跨轨迹：

        layout=[4, 4], bin_length=3  →  桶: [0,1,2] [3] | [4,5,6] [7]

    因此"帧 ↔ 桶"仍是双射（用 `frame_to_bin` 精确映射，不靠整除），抽到一个帧号就同时
    确定了轨迹与轨迹内帧号 —— 这就是"RSI 采样范围 = 所有轨迹"的实现方式。
    """

    def __init__(self, layout, fps, config, device):
        validate_rsi(config)
        if isinstance(layout, int):
            layout = [layout]
        self.layout = [int(count) for count in layout]
        if not self.layout or any(count < 1 for count in self.layout):
            raise ValueError('RSI requires at least one frame per clip')
        self.fps = float(fps)
        self.frame_count = sum(self.layout)
        self.bin_length = config.bin_length
        self.config = config
        lengths = [-(-count//self.bin_length) for count in self.layout]
        starts, sizes = [], []
        offset = 0
        for count in self.layout:
            end = offset+count
            for start in range(offset, end, self.bin_length):
                starts.append(start)
                sizes.append(min(self.bin_length, end-start))
            offset = end
        self.bin_starts = torch.tensor(starts, device=device, dtype=torch.long)
        self.bin_sizes = torch.tensor(sizes, device=device, dtype=torch.long)
        self.bin_count = len(starts)
        # 每个桶属于哪条轨迹（诊断/按轨迹统计用）。
        self.bin_clips = torch.repeat_interleave(
            torch.arange(len(self.layout), device=device, dtype=torch.long),
            torch.tensor(lengths, device=device, dtype=torch.long))
        # 联合帧号 → 桶号：桶按帧顺序排列，repeat_interleave 即得精确映射（含跨轨迹边界）。
        self.frame_to_bin = torch.repeat_interleave(
            torch.arange(self.bin_count, device=device, dtype=torch.long), self.bin_sizes)
        self.counts = torch.full((self.bin_count,), float(config.initial_failure), device=device)
        self.temperature = config.base_temperature / math.log1p(self.bin_count)

    def record(self, start_frames, episode_similarity):
        """Update visited start bins once per batch of completed episodes.

        Average duplicates before EMA to keep the scale independent of parallel
        environment count. Unvisited bins retain their failure estimate.
        """
        if start_frames.numel() == 0:
            return
        bins = self.frame_to_bin[start_frames]
        failures = 1 - episode_similarity.clamp(0, 1)
        sums = torch.zeros_like(self.counts).scatter_add_(0, bins, failures)
        visits = torch.bincount(bins, minlength=self.bin_count)
        updated = (1-self.config.alpha)*self.counts + self.config.alpha*sums/visits.clamp_min(1)
        self.counts.copy_(torch.where(visits > 0, updated, self.counts))

    def record_episode(self, start_frames, similarity_sum, elapsed_steps,
                       episode_clock, max_steps, *, motion_steps=None):
        """Score completed episodes with the shared available-horizon rule."""
        score = episode_similarity(
            similarity_sum, elapsed_steps, episode_clock, max_steps,
            motion_steps=motion_steps,
        )
        self.record(start_frames, score)
        return score

    def probabilities(self):
        floor = self.config.uniform_floor_weight
        return (1-floor)*torch.softmax(self.counts/self.temperature, dim=0) + floor/self.bin_count

    def sample(self, count):
        if count == 0:
            return self.bin_starts[:0]
        bins = torch.multinomial(self.probabilities(), count, replacement=True)
        if self.bin_length == 1:
            return bins
        offsets = (torch.rand(count, device=self.counts.device)*self.bin_sizes[bins]).long()
        return self.bin_starts[bins]+offsets

    def state_dict(self):
        """v3：记录每条轨迹的帧数（layout），因此"轨迹集合/帧数"变化会被恢复时拦下。"""
        return {'format':'binned-rsi-v3','layout':list(self.layout),'bin_length':self.bin_length,
                'failure_ema':self.counts.detach().clone()}

    def load_state_dict(self, state):
        format_name = state.get('format')
        layout = state.get('layout')
        if format_name == 'binned-rsi-v2':
            # v2 只记录了单条轨迹的帧数，等价于 layout=[frame_count]，可直接迁移。
            layout = [state.get('frame_count')]
        if (format_name not in ('binned-rsi-v2', 'binned-rsi-v3')
                or list(layout or []) != list(self.layout)
                or state.get('bin_length') != self.bin_length):
            raise ValueError('RSI checkpoint does not match reference frame/bin layout')
        values = state['failure_ema'].to(device=self.counts.device,dtype=self.counts.dtype)
        if values.shape != self.counts.shape or not bool((torch.isfinite(values)&(values>=0)&(values<=1)).all()):
            raise ValueError('Invalid RSI failure EMA in checkpoint')
        self.counts.copy_(values)


class TrackingSimilarity:
    """Compile tracking selection once; no config traversal in the step loop."""
    def __init__(self, config, dt):
        from rl_infra.config.reward import tracking_names
        self.selected = tracking_names(config)
        if not self.selected:
            raise ValueError('Adaptive RSI requires a positive tracking reward')
        factor = dt if config.scale_by_dt else 1.0
        self.maximum = sum(config.terms[name].weight for name in self.selected)*factor

    def __call__(self, components):
        return (torch.stack([components[name] for name in self.selected]).sum(0)/self.maximum).clamp(0, 1)
