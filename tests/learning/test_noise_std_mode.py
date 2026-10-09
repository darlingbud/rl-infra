"""Actor 动作标准差的三种模式：fixed 冻结、constant 共享标量、variable 每动作独立。"""
import pytest
import torch

from rsl_rl.modules import ActorCritic
from rl_infra.policy.action_std import log_std_size, log_std_trainable, resolve_noise_std_mode

NUM_ACTIONS = 12
OBS_DIM = 8
INIT_STD = 0.5


def build(mode=None, trainable_alias=False, **extra):
    obs = {"policy": torch.zeros(1, OBS_DIM), "critic": torch.zeros(1, 9)}
    kwargs = dict(init_noise_std=INIT_STD, min_noise_std=0.0001, max_noise_std=2.0)
    if trainable_alias:
        kwargs["fixed_noise_std"] = True
    else:
        kwargs["std_mode"] = mode
    return ActorCritic(obs, {"policy": ["policy"], "critic": ["critic"]}, NUM_ACTIONS,
                       actor_hidden_dims=[16], critic_hidden_dims=[16], **kwargs)


def test_resolver_accepts_names_numbers_and_rejects_junk():
    assert resolve_noise_std_mode("FIXED") == "fixed"
    assert resolve_noise_std_mode(0) == "fixed"
    assert resolve_noise_std_mode(1) == "constant"
    assert resolve_noise_std_mode("2") == "variable"
    assert resolve_noise_std_mode(" variable ") == "variable"
    with pytest.raises(ValueError):
        resolve_noise_std_mode("learnable")
    assert log_std_size("constant", NUM_ACTIONS) == 1
    assert log_std_size("variable", NUM_ACTIONS) == NUM_ACTIONS
    assert log_std_trainable("fixed") is False
    assert log_std_trainable("constant") is True


def test_variable_mode_is_per_action_and_trainable():
    policy = build("variable")
    assert policy.std_mode == "variable"
    assert policy.log_std.shape == (NUM_ACTIONS,)
    assert policy.log_std.requires_grad
    policy.update_distribution(torch.zeros(3, OBS_DIM))
    assert policy.action_std.shape == (3, NUM_ACTIONS)
    assert torch.allclose(policy.action_std[0], torch.full((NUM_ACTIONS,), INIT_STD))


def test_constant_mode_shares_one_learnable_scalar():
    policy = build("constant")
    assert policy.std_mode == "constant"
    assert policy.log_std.numel() == 1
    assert policy.log_std.requires_grad
    policy.update_distribution(torch.zeros(4, OBS_DIM))
    std = policy.action_std
    assert std.shape == (4, NUM_ACTIONS)
    assert torch.allclose(std, torch.full_like(std, INIT_STD))


def test_fixed_mode_is_frozen_at_init_value():
    policy = build("fixed")
    assert policy.std_mode == "fixed"
    assert policy.log_std.requires_grad is False
    policy.update_distribution(torch.zeros(2, OBS_DIM))
    assert torch.allclose(policy.action_std, torch.full((2, NUM_ACTIONS), INIT_STD))


def test_legacy_fixed_flag_still_means_fixed():
    policy = build(trainable_alias=True)
    assert policy.std_mode == "fixed"
    assert policy.log_std.requires_grad is False


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        build("constant_std")
