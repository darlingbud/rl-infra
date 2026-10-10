"""网络初始化：隐藏层 bias 归零、输出层按配置尺度初始化（对齐 AMP 参考实现）。"""
import unittest

import torch
from omegaconf import OmegaConf

from rl_infra.policy.initialization import apply_init, apply_network_init, resolve_output_init


AMP_INIT = {'hidden_bias': 0.0,
            'actor_output': {'scheme': 'uniform', 'scale': 0.01, 'bias': 0.0},
            'critic_output': {'scheme': 'default', 'scale': None, 'bias': 0.0}}


def network_config(init=None):
    return OmegaConf.create({'network': {'init': init or AMP_INIT}})


class DummyPolicy(torch.nn.Module):
    def __init__(self, actor_out=2):
        super().__init__()
        self.actor = torch.nn.Sequential(torch.nn.Linear(6, 8), torch.nn.ELU(), torch.nn.Linear(8, actor_out))
        self.critic = torch.nn.Sequential(torch.nn.Linear(6, 8), torch.nn.ELU(), torch.nn.Linear(8, 1))
        self.log_std = torch.nn.Parameter(torch.full((actor_out,), 0.7))


class NetworkInitTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_actor_hidden_bias_zeroed_and_output_small(self):
        policy = DummyPolicy()
        apply_network_init(policy, network_config())
        self.assertTrue(torch.equal(policy.actor[0].bias, torch.zeros_like(policy.actor[0].bias)))
        self.assertTrue(torch.equal(policy.actor[2].bias, torch.zeros_like(policy.actor[2].bias)))
        magnitudes = policy.actor[2].weight.abs()
        self.assertLessEqual(magnitudes.max().item(), 0.01)
        self.assertGreater(magnitudes.max().item(), 0.0)

    def test_critic_output_keeps_default_weight(self):
        policy = DummyPolicy()
        before = policy.critic[2].weight.detach().clone()
        apply_network_init(policy, network_config())
        self.assertTrue(torch.equal(policy.critic[2].weight, before))
        self.assertTrue(torch.equal(policy.critic[2].bias, torch.zeros_like(policy.critic[2].bias)))
        self.assertTrue(torch.equal(policy.critic[0].bias, torch.zeros_like(policy.critic[0].bias)))

    def test_noise_std_is_not_touched(self):
        policy = DummyPolicy()
        before = policy.log_std.detach().clone()
        apply_network_init(policy, network_config())
        self.assertTrue(torch.equal(policy.log_std, before))

    def test_discriminator_logit_spec(self):
        # configs/learning/amp/default.yaml：logit 层 uniform ±1 且 bias 归零。
        module = torch.nn.Sequential(torch.nn.Linear(6, 8), torch.nn.ELU(), torch.nn.Linear(8, 1))
        apply_init(module, OmegaConf.create({'scheme': 'uniform', 'scale': 1.0, 'bias': 0.0}), 0.0)
        self.assertLessEqual(module[2].weight.abs().max().item(), 1.0)
        self.assertEqual(module[2].bias.abs().max().item(), 0.0)
        self.assertTrue(torch.equal(module[0].bias, torch.zeros_like(module[0].bias)))

    def test_orthogonal_scheme_and_hidden_bias_none(self):
        module = torch.nn.Sequential(torch.nn.Linear(6, 8), torch.nn.ELU(), torch.nn.Linear(8, 4))
        default_bias = module[0].bias.detach().clone()
        apply_init(module, OmegaConf.create({'scheme': 'orthogonal', 'scale': 0.01, 'bias': None}), None)
        # 正交初始化：W 的每行单位正交，乘 gain 后 Frobenius 范数 = gain*sqrt(min(out,in))。
        self.assertAlmostEqual(torch.linalg.matrix_norm(module[2].weight).item(), 0.01 * 2.0, places=5)
        # hidden_bias=None 表示保持框架默认；bias=None 表示不覆盖输出层 bias。
        self.assertTrue(torch.equal(module[0].bias, default_bias))
        self.assertNotEqual(module[2].bias.abs().sum().item(), 0.0)

    def test_invalid_config_rejected(self):
        for spec in ({'scheme': 'nope', 'scale': 1.0, 'bias': None},
                     {'scheme': 'uniform', 'scale': None, 'bias': None},
                     {'scheme': 'uniform', 'scale': -1.0, 'bias': None},
                     {'scheme': 'default', 'scale': None, 'bias': float('nan')}):
            with self.assertRaises(ValueError):
                resolve_output_init(OmegaConf.create(spec))


if __name__ == '__main__':
    unittest.main()
