"""ZEST-style adaptive RSI, with one bin per reference frame."""
import math
import torch


from sim2real.config.rsi import validate_rsi


class AdaptiveFrameSampler:
    def __init__(self, frame_count, fps, config, device):
        validate_rsi(config)
        if frame_count < 1:
            raise ValueError('RSI requires at least one frame')
        self.frame_count = self.bin_count = frame_count
        self.config = config
        self.counts = torch.zeros(frame_count, device=device)
        self.temperature = config.base_temperature / math.log1p(frame_count)

    def record(self, start_frames, episode_similarity):
        """Update visited start bins once per batch of completed episodes.

        Average duplicates before EMA to keep the scale independent of parallel
        environment count. Unvisited bins retain their failure estimate.
        """
        if start_frames.numel() == 0:
            return
        failures = 1 - episode_similarity.clamp(0, 1)
        sums = torch.zeros_like(self.counts).scatter_add_(0, start_frames, failures)
        visits = torch.bincount(start_frames, minlength=self.bin_count)
        updated = (1-self.config.alpha)*self.counts + self.config.alpha*sums/visits.clamp_min(1)
        self.counts.copy_(torch.where(visits > 0, updated, self.counts))

    def probabilities(self):
        floor = self.config.uniform_floor_weight
        return (1-floor)*torch.softmax(self.counts/self.temperature, dim=0) + floor/self.bin_count

    def sample(self, count):
        return torch.multinomial(self.probabilities(), count, replacement=True)

    def state_dict(self):
        return {'format':'frame-rsi-v1','frame_count':self.frame_count,
                'failure_ema':self.counts.detach().clone()}

    def load_state_dict(self, state):
        if state.get('format') != 'frame-rsi-v1' or state.get('frame_count') != self.frame_count:
            raise ValueError('RSI checkpoint does not match reference frames')
        values = state['failure_ema'].to(device=self.counts.device,dtype=self.counts.dtype)
        if values.shape != self.counts.shape or not bool((torch.isfinite(values)&(values>=0)&(values<=1)).all()):
            raise ValueError('Invalid RSI failure EMA in checkpoint')
        self.counts.copy_(values)


class TrackingSimilarity:
    """Compile tracking selection once; no config traversal in the step loop."""
    def __init__(self, config, dt):
        self.selected = tuple(name for name,term in config.terms.items() if term.tracking and term.weight > 0)
        if not self.selected:
            raise ValueError('Adaptive RSI requires a positive tracking reward')
        factor = dt if config.scale_by_dt else 1.0
        self.maximum = sum(config.terms[name].weight for name in self.selected)*factor

    def __call__(self, components):
        return (torch.stack([components[name] for name in self.selected]).sum(0)/self.maximum).clamp(0, 1)
