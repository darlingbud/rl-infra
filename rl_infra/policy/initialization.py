"""网络层初始化：隐藏层 bias 归零、输出层按配置尺度初始化（对齐 AMP 参考实现）。

约定：
- 隐藏层（输出层之前的 Linear）权重保持框架默认（PyTorch kaiming_uniform），只按需覆盖 bias；
- 输出层 = MLP 中最后一个 Linear，按 scheme 处理：default 不动、uniform ±scale、orthogonal gain=scale；
- 判别器（AMP）复用同一套函数，只是传入不同的 OutputInit。

本模块顶层不导入 torch：配置校验需要在没有 torch 的环境里复用 resolve_* 两个函数，
torch 只在真正做初始化时按需导入。
"""
import math

SCHEMES = ('default', 'uniform', 'orthogonal')


def resolve_output_init(spec):
    """校验并归一化 OutputInit，返回 (scheme, scale, bias)；非法配置抛 ValueError。"""
    scheme = spec.scheme
    if scheme not in SCHEMES:
        raise ValueError('expected scheme default / uniform / orthogonal, got %r' % (scheme,))
    scale = None
    if scheme != 'default':
        value = spec.scale
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError('scheme %s requires a positive finite scale' % scheme)
        scale = float(value)
    bias = spec.bias
    if bias is not None and (isinstance(bias, bool) or not isinstance(bias, (int, float)) or not math.isfinite(bias)):
        raise ValueError('bias must be a finite number or null')
    return scheme, scale, (None if bias is None else float(bias))


def resolve_hidden_bias(value, path):
    """校验隐藏层 bias 覆盖值（None = 保持框架默认）。"""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError('%s must be a finite number or null' % path)
    return float(value)


def _linear_layers(module):
    import torch.nn as nn
    return [m for m in module.modules() if isinstance(m, nn.Linear)]


def apply_init(module, output, hidden_bias):
    """按 OutputInit 初始化一个 MLP：隐藏层只覆盖 bias，最后一层按 scheme 覆盖权重与 bias。"""
    import torch.nn as nn

    scheme, scale, bias = resolve_output_init(output)
    hidden = resolve_hidden_bias(hidden_bias, 'hidden_bias')
    layers = _linear_layers(module)
    if not layers:
        raise ValueError('network init requires at least one Linear layer')
    for layer in layers[:-1]:
        if hidden is not None:
            nn.init.constant_(layer.bias, hidden)
    output_layer = layers[-1]
    if scheme == 'uniform':
        nn.init.uniform_(output_layer.weight, -scale, scale)
    elif scheme == 'orthogonal':
        nn.init.orthogonal_(output_layer.weight, gain=scale)
    if bias is not None:
        nn.init.constant_(output_layer.bias, bias)


def apply_network_init(policy, config):
    """按 network.init 覆盖新建策略的初始权重。

    只在新建策略时调用：full / weights_only / finetune 恢复会用检查点权重覆盖，
    所以这些项不参与契约（见 rl_infra/learning/preflight.py::contract_digest）。
    """
    init = config.network.init
    apply_init(policy.actor, init.actor_output, init.hidden_bias)
    apply_init(policy.critic, init.critic_output, init.hidden_bias)
