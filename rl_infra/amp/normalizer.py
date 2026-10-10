"""判别输入的运行统计归一化器，对齐 MimicKit `mimickit/learning/normalizer.py`。

- 初值 `mean=0`、`std=1`、`count=0`；`min_std` 默认 `1e-4`（下限截在**方差**上）；`clip` 默认 `10`
- `record(x)` 累计样本数/和/平方和；`update()` 按样本数做加权滑动更新
- `normalize(x) = clamp((x - mean) / std, -clip, clip)`
- 更新节奏：MimicKit 的 `_need_normalizer_update()` 是 `sample_count < normalizer_samples`，
  默认 `normalizer_samples = 1e8` 恒成立 → **每轮都用新数据更新**；本实现把调用时机交给上层
  （trainer 每轮调用一次 `record` + `update`），不做内部节流。
"""
import torch
from torch import nn


class RunningNormalizer(nn.Module):
    def __init__(self, shape, *, clip=10.0, min_std=1e-4, dtype=torch.float32):
        super().__init__()
        if not clip or clip <= 0:
            raise ValueError('normalizer clip must be positive')
        if not min_std or min_std <= 0:
            raise ValueError('normalizer min_std must be positive')
        self.clip = float(clip)
        self.min_std = float(min_std)
        width = int(shape[-1] if isinstance(shape, (tuple, list, torch.Size)) else shape)
        if width <= 0:
            raise ValueError('normalizer shape must be a positive width')
        self.register_buffer('mean', torch.zeros(width, dtype=dtype))
        self.register_buffer('std', torch.ones(width, dtype=dtype))
        self.register_buffer('count', torch.zeros((), dtype=torch.long))
        self.register_buffer('_sum', torch.zeros(width, dtype=dtype))
        self.register_buffer('_sum_sq', torch.zeros(width, dtype=dtype))
        self._pending = 0

    def record(self, x):
        """累计一批样本（前导维度任意），不改变当前统计量。"""
        if x.shape[-1] != self.mean.shape[0]:
            raise ValueError('normalizer input width mismatch: %d != %d' % (x.shape[-1], self.mean.shape[0]))
        flat = x.detach().reshape(-1, x.shape[-1]).to(device=self.mean.device, dtype=self.mean.dtype)
        self._pending += flat.shape[0]
        self._sum += flat.sum(dim=0)
        self._sum_sq += torch.square(flat).sum(dim=0)
        return self

    def update(self):
        """把累计样本合并进统计量（MimicKit `Normalizer.update` 的等价形式）。"""
        if self._pending == 0:
            return self
        new_count = torch.as_tensor(self._pending, device=self.count.device, dtype=torch.long)
        new_mean = self._sum / new_count
        new_mean_sq = self._sum_sq / new_count
        total = self.count + new_count
        w_old = self.count.to(self.mean.dtype) / total.to(self.mean.dtype)
        w_new = new_count.to(self.mean.dtype) / total.to(self.mean.dtype)
        # 旧统计量用 mean/std 还原 mean_sq，避免额外状态。
        old_mean_sq = torch.square(self.std) + torch.square(self.mean)
        self.mean.copy_(w_old * self.mean + w_new * new_mean)
        mean_sq = w_old * old_mean_sq + w_new * new_mean_sq
        var = torch.clamp_min(mean_sq - torch.square(self.mean), self.min_std ** 2)
        self.std.copy_(torch.sqrt(var))
        self.count.copy_(total)
        self._sum.zero_()
        self._sum_sq.zero_()
        self._pending = 0
        return self

    def normalize(self, x):
        return torch.clamp((x - self.mean) / self.std, -self.clip, self.clip)

    def forward(self, x):
        return self.normalize(x)
