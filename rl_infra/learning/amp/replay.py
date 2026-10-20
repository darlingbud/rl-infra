"""判别器的策略样本 replay buffer，对齐 MimicKit `mimickit/learning/experience_buffer.py`
的用法（`ExperienceBuffer(buffer_length=disc_buffer_size, batch_size=1)`）。

- 容量 = `disc_buffer_size`（默认 200000 个样本）；写满后环形覆盖最旧样本
- `sample(n)`：无重复地跨整个"洗牌周期"取样（MimicKit 用乱序索引缓冲 + 取尽重洗）；
  周期用尽后自动重洗，因此连续多次 `sample` 不会重复同一批索引
- 只从**已写入**的样本中采样（容量未满时不会碰到未初始化槽位）
"""
import torch


class ReplayBuffer:
    def __init__(self, capacity, obs_dim, *, device='cpu', dtype=torch.float32):
        capacity = int(capacity)
        obs_dim = int(obs_dim)
        if capacity <= 0 or obs_dim <= 0:
            raise ValueError('replay capacity and obs_dim must be positive')
        self.capacity = capacity
        self.obs_dim = obs_dim
        self.data = torch.zeros(capacity, obs_dim, device=device, dtype=dtype)
        self.total_samples = 0
        self._head = 0
        self._order = torch.empty(0, dtype=torch.long, device=device)
        self._cursor = 0

    def __len__(self):
        return self.sample_count

    @property
    def sample_count(self):
        """当前可采样的样本数（= min(写入总数, 容量)）。"""
        return min(self.total_samples, self.capacity)

    @property
    def is_full(self):
        return self.total_samples >= self.capacity

    def push(self, obs):
        """写入若干样本（环形覆盖）。"""
        obs = obs.detach().reshape(-1, self.obs_dim).to(device=self.data.device, dtype=self.data.dtype)
        n = obs.shape[0]
        if n == 0:
            return self
        if n > self.capacity:
            obs = obs[-self.capacity:]
            n = obs.shape[0]
        first = min(n, self.capacity - self._head)
        self.data[self._head:self._head + first] = obs[:first]
        if first < n:
            self.data[:n - first] = obs[first:]
        self._head = (self._head + n) % self.capacity
        self.total_samples += n
        return self

    def sample(self, n):
        """无重复采样（周期内），返回 (n, obs_dim)。"""
        n = int(n)
        available = self.sample_count
        if available == 0:
            raise ValueError('replay buffer is empty')
        if n > available:
            raise ValueError('cannot sample %d from %d stored samples' % (n, available))
        out = torch.empty(n, self.obs_dim, device=self.data.device, dtype=self.data.dtype)
        filled = 0
        while filled < n:
            if self._cursor >= self._order.numel():
                # 只对已写入的槽位重洗；容量满时就是整个缓冲。
                self._order = torch.randperm(available, device=self.data.device)
                self._cursor = 0
            take = min(n - filled, self._order.numel() - self._cursor)
            idx = self._order[self._cursor:self._cursor + take]
            out[filled:filled + take] = self.data[idx]
            self._cursor += take
            filled += take
        return out

    def state_dict(self):
        return {'capacity': self.capacity, 'obs_dim': self.obs_dim, 'data': self.data.clone(),
                'total_samples': self.total_samples, 'head': self._head}

    def load_state_dict(self, state):
        if int(state['capacity']) != self.capacity or int(state['obs_dim']) != self.obs_dim:
            raise ValueError('replay buffer shape mismatch')
        self.data.copy_(state['data'])
        self.total_samples = int(state['total_samples'])
        self._head = int(state['head'])
        self._order = torch.empty(0, dtype=torch.long, device=self.data.device)
        self._cursor = 0
        return self
