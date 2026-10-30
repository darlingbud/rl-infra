"""The Hydra recipe must actually reach the shared tensor implementations."""
import torch

from rl_infra.config.runtime import compose_experiment
from rl_infra.learning.action.reference_tracking import transform
from rl_infra.learning.normalization.reference import RunningNorm
from rl_infra.learning.runtime.tracking.factory import make_learner, make_schedule, make_task
from rl_infra.learning.network.reference_tracking import RunningNorm as NetworkRunningNorm
from tests.tracking.test_source_reference import fixture_motion


def config(name, *extra):
    return compose_experiment(overrides=[
        'experiment='+name, 'execution.compile=false', 'execution.precision=fp32',
        'network.encoder_hidden=[16]', 'network.decoder_hidden=[16]',
        'network.world_hidden=[16]', 'network.critic_hidden=[16]', 'network.latent_dim=4',
        'train.num_envs=2', 'observation.history_length=3', 'observation.future_frames=2',
        'normalization.epsilon=0.02', 'normalization.max_count=100', *extra,
    ]).config


def test_factory_preserves_same_initial_policy_and_critic():
    _, motion = fixture_motion()
    sm = config('supermimic_g1_reference')
    ppo = config('ppo_g1_reference')
    kin, _ = fixture_motion()
    mdp = make_task(sm, kin, motion, device='cpu')
    torch.manual_seed(4)
    model = make_learner(sm, motion, mdp, device='cpu')
    torch.manual_seed(4)
    control = make_learner(ppo, motion, mdp, device='cpu')
    for name in ('pi', 'critic'):
        left, right = getattr(model, name).state_dict(), getattr(control, name).state_dict()
        assert left.keys() == right.keys()
        for key in left:
            torch.testing.assert_close(left[key], right[key], atol=0, rtol=0)
    assert model.pi.obs_norm.eps == control.pi.obs_norm.eps == 0.02
    assert model.pi.obs_norm.max_count == 100
    assert model.wm.out_norm.eps == sm.normalization.world_output_epsilon
    assert model.pi.enc[0].out_features == 16
    assert control.gamma == ppo.algorithm.gamma
    assert control.clip == ppo.algorithm.ppo.clip
    assert make_schedule(sm).config.physical_envs == 2


def test_task_uses_configured_reward_noise_and_termination():
    c = config('supermimic_g1_reference', 'observation.noise=false', 'reward.root_pos_std=0.7',
               'task.height_error_m=0.4', 'algorithm.imagination.height_temperature=0.03')
    kin, motion = fixture_motion()
    task = make_task(c, kin, motion, device='cpu')
    assert task.cfg.root_pos_std == 0.7 and task.cfg.term_height == 0.4
    assert task.obs_noise.count_nonzero() == 0
    model = make_learner(c, motion, task, device='cpu')
    assert model.args.height_temperature == 0.03
    state = list(motion.ref_state(torch.tensor([3, 4])))
    state[0] = (state[0]+0.01).requires_grad_(True)
    action = torch.ones(2, 29, requires_grad=True)
    reward = task.reward(tuple(state), torch.tensor([3, 4]), action, torch.zeros_like(action))
    reward.sum().backward()
    assert torch.isfinite(state[0].grad).all() and state[0].grad.abs().sum() > 0
    assert torch.isfinite(action.grad).all() and action.grad.abs().sum() > 0


def test_running_norm_update_has_no_graph_but_forward_is_differentiable():
    assert RunningNorm is NetworkRunningNorm
    norm = RunningNorm(3, max_count=4)
    values = torch.arange(12.).reshape(4, 3).requires_grad_()
    norm.update(values)
    assert not norm.mean.requires_grad and not norm.var.requires_grad
    before = norm.mean.clone()
    norm.update(torch.ones(2, 3)*100)
    assert torch.equal(norm.mean, before)
    norm(values).sum().backward()
    assert torch.isfinite(values.grad).all() and values.grad.abs().sum() > 0


def test_common_action_mapping_keeps_raw_sample_and_returns_executed_target():
    raw = torch.full((2, 29), 30., requires_grad=True)
    context = torch.zeros(2, 33)
    executed, target = transform(raw, context)
    assert (raw == 30).all() and (executed == 20).all()
    assert target.shape == raw.shape and torch.isfinite(target).all()
    _, changed = transform(torch.zeros_like(raw), context)
    assert not torch.equal(target, changed)


def test_noise_configuration_does_not_mutate_another_task_or_source_defaults():
    from rl_infra.environment.task.reference_tracking.mdp import OBS_NOISE
    kin, motion = fixture_motion()
    original = OBS_NOISE.clone()
    quiet = make_task(config('ppo_g1_reference', 'observation.noise=false'), kin, motion, device='cpu')
    noisy = make_task(config('ppo_g1_reference', 'observation.noise=true'), kin, motion, device='cpu')
    assert not quiet.obs_noise.any()
    torch.testing.assert_close(OBS_NOISE, original)
    torch.testing.assert_close(noisy.obs_noise, original[:noisy.obs_dim])
    assert noisy.obs_noise.any()


def test_network_precision_belongs_to_each_instance():
    from rl_infra.learning.network.reference_tracking import Policy, Critic, WorldModel
    fp32 = Policy(93,146,hist=3,encoder_hidden=[8],decoder_hidden=[8])
    bf16 = Policy(93,146,hist=3,encoder_hidden=[8],decoder_hidden=[8],amp_dtype=torch.bfloat16)
    assert fp32.amp_dtype is None and bf16.amp_dtype is torch.bfloat16
    assert Critic(10,hidden=[8]).amp_dtype is None
    assert WorldModel(hidden=[8]).amp_dtype is None
    assert torch.isfinite(fp32(torch.zeros(2,3,93),torch.zeros(2,146))).all()
