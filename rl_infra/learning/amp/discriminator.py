"""AMP 判别器网络，对齐 MimicKit `mimickit/learning/amp_model.py::_build_disc`
与 `mimickit/learning/nets/fc_2layers_1024units.py`。

结构（MimicKit `disc_net: fc_2layers_1024units`）：
    Linear(obs_dim → 1024) + activation → Linear(1024 → 512) + activation → Linear(512 → 1)
注意层数：`fc_2layers_1024units` 的 `layer_sizes = [1024, 512]`（名字里的 1024 只指首层宽度）。

初始化（复用 `rl_infra/learning/network/initialization.py`，与 `configs/learning/amp/default.yaml` 的 init 段一致）：
- 隐藏层：权重保持 PyTorch 默认（kaiming_uniform），**bias 显式置 0**
- logit 头：权重 `uniform(-1, 1)`，**bias 置 0**

激活函数：MimicKit `base_model.__init__` 固定 `torch.nn.ReLU`，且 go2 的 agent 配置未覆盖，
本实现默认 `relu`，可按配置切换。
"""
from types import SimpleNamespace

import torch
from torch import nn

from rl_infra.learning.network.initialization import apply_init

ACTIVATIONS = {'relu': nn.ReLU, 'elu': nn.ELU, 'tanh': nn.Tanh}

# 隐藏层栈的"输出层"只要求 bias 归零、权重不动；logit 头按 MimicKit 取 ±1 均匀初始化。
_HIDDEN_STACK_OUTPUT = SimpleNamespace(scheme='default', scale=None, bias=0.0)
_LOGIT_OUTPUT = SimpleNamespace(scheme='uniform', scale=1.0, bias=0.0)


class AMPDiscriminator(nn.Module):
    """判别器：输入判别特征，输出单个 logit（越正越像专家数据）。"""

    def __init__(self, obs_dim, *, hidden_dims=(1024, 512), activation='relu',
                 hidden_bias=0.0, logit_output=None, device=None, dtype=None):
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError('unsupported discriminator activation: %r' % (activation,))
        widths = list(hidden_dims)
        if not widths or any(isinstance(w, bool) or not isinstance(w, int) or w <= 0 for w in widths):
            raise ValueError('discriminator hidden_dims must be positive integers')
        obs_dim = int(obs_dim)
        if obs_dim <= 0:
            raise ValueError('discriminator obs_dim must be positive')

        layers = []
        in_size = obs_dim
        for out_size in widths:
            layers += [nn.Linear(in_size, out_size), ACTIVATIONS[activation]()]
            in_size = out_size
        self.layers = nn.Sequential(*layers)
        self.logits = nn.Linear(in_size, 1)

        # 隐藏层：默认权重 + bias 0；logit 头：uniform ±1 + bias 0。
        apply_init(self.layers, _HIDDEN_STACK_OUTPUT, hidden_bias)
        apply_init(self.logits, logit_output if logit_output is not None else _LOGIT_OUTPUT, 0.0)

        self.obs_dim = obs_dim
        if device is not None or dtype is not None:
            self.to(device=device, dtype=dtype)

    def forward(self, disc_obs):
        """(B, obs_dim) → (B, 1) 判别 logit。"""
        return self.logits(self.layers(disc_obs))

    def logit_weight_square(self):
        """logit 头权重的平方和，对应 MimicKit `get_disc_logit_weights` 的 L2 正则项。"""
        return torch.sum(self.logits.weight ** 2)

    def disc_params(self):
        """判别器全部可训练参数（MimicKit `get_disc_params`）。"""
        return [p for p in self.parameters() if p.requires_grad]
