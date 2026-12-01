"""The Hydra recipe must actually reach the shared tensor implementations."""
import torch

from rl_infra.config.experiment import compose_experiment
from rl_infra.learning.action.reference_tracking import transform
from rl_infra.learning.normalization.reference import RunningNorm
from rl_infra.learning.runtime.tracking.factory import make_learner, make_schedule, make_task
from tests.support.reference import fixture_motion


from tests.support.reference import config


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


def test_factory_constructs_the_opt_in_odometry_trainer_from_resolved_settings():
    from omegaconf import OmegaConf

    recipe = config('supermimic_g1_reference')
    OmegaConf.set_readonly(recipe, False)
    recipe.algorithm.odometry.enabled = True
    recipe.algorithm.odometry.history_length = 5
    recipe.algorithm.odometry.hidden_dims = [12, 8]
    recipe.algorithm.odometry.sequence_length = 7
    kin, motion = fixture_motion()
    task = make_task(recipe, kin, motion, device='cpu')

    learner = make_learner(recipe, motion, task, device='cpu')

    assert learner.odometry.history_length == 5
    assert learner.odometry.sequence_length == 7
    assert learner.odometry.estimator.history_length == 5
    assert learner.odometry.estimator.network[0].out_features == 12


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
    kin, motion = fixture_motion()
    base = config('ppo_g1_reference', 'observation.noise=true')
    quiet = make_task(config('ppo_g1_reference', 'observation.noise=false'), kin, motion, device='cpu')
    noisy = make_task(base, kin, motion, device='cpu')
    assert not quiet.obs_noise.any()
    n = noisy.num_joints
    values = (base.observation.noise_std if base.observation.noise_distribution == 'gaussian'
              else base.observation.noise_half_width)
    expected = torch.tensor(
        [values['joint_position']] * n + [values['joint_velocity']] * n
        + [values['angular_velocity']] * 3 + [values['gravity']] * 3
        + [values['previous_action']] * n + [values['reference_orientation']] * 6
    )[:noisy.obs_dim]
    torch.testing.assert_close(noisy.obs_noise, expected)
    assert noisy.obs_noise.any()
    # 重复构造同一配置不得互相污染
    again = make_task(base, kin, motion, device='cpu')
    torch.testing.assert_close(again.obs_noise, noisy.obs_noise)


def test_network_precision_belongs_to_each_instance():
    from rl_infra.model.network.actor.reference_tracking import Policy
    from rl_infra.model.network.critic.reference_tracking import Critic
    from rl_infra.model.network.world_model.reference_tracking import WorldModel
    fp32 = Policy(93,146,hist=3,encoder_hidden=[8],decoder_hidden=[8])
    bf16 = Policy(93,146,hist=3,encoder_hidden=[8],decoder_hidden=[8],amp_dtype=torch.bfloat16)
    assert fp32.amp_dtype is None and bf16.amp_dtype is torch.bfloat16
    assert Critic(10,hidden=[8]).amp_dtype is None
    assert WorldModel(hidden=[8]).amp_dtype is None
    assert torch.isfinite(fp32(torch.zeros(2,3,93),torch.zeros(2,146))).all()


def test_task_constructor_rejects_incomplete_training_settings():
    """Invalid training recipes fail before a learner or backend consumes them."""
    from dataclasses import fields, replace
    import pytest
    from rl_infra.environment.task.reference_tracking.mdp import MDP, TaskSettings

    recipe = config('supermimic_g1_reference')
    kinematics, motion = fixture_motion()
    task = make_task(recipe, kinematics, motion, device='cpu')
    settings = TaskSettings(**{field.name: getattr(task, field.name) for field in fields(TaskSettings)})
    invalid_settings = (
        (replace(settings, action_scale=torch.ones(1)), 'Action scale'),
        (replace(settings, obs_noise=torch.zeros(1)), 'Observation noise'),
        (replace(settings, zest_reward=object(), reward_actuation=None), 'Mimic reward'),
    )
    for invalid, message in invalid_settings:
        with pytest.raises(ValueError, match=message):
            MDP(kinematics, motion, task.default_q, task.cfg,
                reference_orientation=task.reference_orientation, settings=invalid)
