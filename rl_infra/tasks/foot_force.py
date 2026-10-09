"""Independent per-environment curriculum-scaled pulses, in world coordinates."""
import math
import torch
from rl_infra.tasks.random_sampling import sample


class FootForcePulses:
    def __init__(self, config, count, device, dt):
        self.config, self.device, self.dt = config, device, dt
        self.force = torch.zeros(count, 4, 3, device=device)
        self.steps = torch.zeros(count, dtype=torch.long, device=device)
        self.wait = torch.zeros(count, device=device)
        self.reset(torch.arange(count, device=device))

    def reset(self, ids):
        self.force[ids] = 0
        self.steps[ids] = 0
        self.wait[ids] = sample(self.config.interval_s, 1., (len(ids),), self.device)

    def step(self, strength):
        self.steps.sub_(1).clamp_(min=0)
        self.force[self.steps == 0] = 0
        self.wait -= self.dt
        ids = (self.wait <= 0).nonzero().flatten()
        self.wait[ids] = sample(self.config.interval_s, 1., (len(ids),), self.device)
        if strength <= 0 or not self.config.enabled:
            self.force.zero_()
            self.steps.zero_()
            return ids[:0]
        direction = torch.randn(len(ids), 3, device=self.device)
        direction /= direction.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        magnitude = sample(self.config.magnitude_n, strength, (len(ids),), self.device)
        foot = torch.randint(4, (len(ids),), device=self.device)
        self.force[ids] = 0
        self.force[ids, foot] = direction * magnitude[:, None]
        self.steps[ids] = math.ceil(self.config.duration_s / self.dt)
        return ids
