"""ZEST-style adaptive RSI with configurable frame bins."""
import math
import torch


from sim2real.config.rsi import validate_rsi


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


class AdaptiveFrameSampler:
    def __init__(self, frame_count, fps, config, device):
        validate_rsi(config)
        if frame_count < 1:
            raise ValueError('RSI requires at least one frame')
        self.frame_count = frame_count
        self.bin_length = config.bin_length
        self.bin_count = (frame_count + self.bin_length - 1) // self.bin_length
        self.config = config
        self.counts = torch.full((self.bin_count,), float(config.initial_failure), device=device)
        self.bin_starts = torch.arange(self.bin_count, device=device)*self.bin_length
        self.bin_sizes = (frame_count-self.bin_starts).clamp_max(self.bin_length)
        self.temperature = config.base_temperature / math.log1p(self.bin_count)

    def record(self, start_frames, episode_similarity):
        """Update visited start bins once per batch of completed episodes.

        Average duplicates before EMA to keep the scale independent of parallel
        environment count. Unvisited bins retain their failure estimate.
        """
        if start_frames.numel() == 0:
            return
        bins = start_frames // self.bin_length
        failures = 1 - episode_similarity.clamp(0, 1)
        sums = torch.zeros_like(self.counts).scatter_add_(0, bins, failures)
        visits = torch.bincount(bins, minlength=self.bin_count)
        updated = (1-self.config.alpha)*self.counts + self.config.alpha*sums/visits.clamp_min(1)
        self.counts.copy_(torch.where(visits > 0, updated, self.counts))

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
        return {'format':'binned-rsi-v2','frame_count':self.frame_count,'bin_length':self.bin_length,
                'failure_ema':self.counts.detach().clone()}

    def load_state_dict(self, state):
        if (state.get('format') != 'binned-rsi-v2' or state.get('frame_count') != self.frame_count
                or state.get('bin_length') != self.bin_length):
            raise ValueError('RSI checkpoint does not match reference frame/bin layout')
        values = state['failure_ema'].to(device=self.counts.device,dtype=self.counts.dtype)
        if values.shape != self.counts.shape or not bool((torch.isfinite(values)&(values>=0)&(values<=1)).all()):
            raise ValueError('Invalid RSI failure EMA in checkpoint')
        self.counts.copy_(values)


class TrackingSimilarity:
    """Compile tracking selection once; no config traversal in the step loop."""
    def __init__(self, config, dt):
        from sim2real.config.reward import tracking_names
        self.selected = tracking_names(config)
        if not self.selected:
            raise ValueError('Adaptive RSI requires a positive tracking reward')
        factor = dt if config.scale_by_dt else 1.0
        self.maximum = sum(config.terms[name].weight for name in self.selected)*factor

    def __call__(self, components):
        return (torch.stack([components[name] for name in self.selected]).sum(0)/self.maximum).clamp(0, 1)
