"""Independent reward arithmetic, rollout gradients and safe bootstrap targets."""
from types import SimpleNamespace

import pytest
import torch

from rl_infra.config.experiment import compose_experiment
from rl_infra.learning.runtime.tracking.factory import load_task, make_learner
from rl_infra.learning.algorithm.supermimic.learner import ReferenceLearner
from rl_infra.environment.task.reference_tracking.rotations import so3_exp, mat_to_quat
from rl_infra.environment.task.reference_tracking.mdp import flatten_state


@pytest.fixture(scope='module')
def task(tmp_path_factory):
    torch.set_num_threads(1)
    ex = compose_experiment(overrides=['experiment=supermimic_go2_warp54_mimic_smoke',
        'execution.precision=fp32','network.encoder_hidden=[16]','network.decoder_hidden=[16]',
        'network.world_hidden=[16]','network.critic_hidden=[16]'])
    _, motion, mdp = load_task(ex.config, ex.paths(), tmp_path_factory.mktemp('mimic'), device='cpu')
    return ex, motion, mdp


def test_recipe_matches_existing_mimic_weights_and_parameters(task):
    ex, _, mdp = task
    original = compose_experiment(overrides=['experiment=mimic_control_transition']).config.reward
    assert ex.config.reward == original
    assert mdp.max_step_reward == pytest.approx(.23)


def test_transition_reward_matches_independent_terms_and_gradients(task):
    _, motion, mdp = task
    f = torch.tensor([10,20]); ref = motion.ref_state(f)
    state = [x.detach().clone() for x in ref]
    state[0] += torch.tensor([.03,-.02,.01])
    state[1] = so3_exp(torch.tensor([[.04,.02,.03]]).expand(2,-1)) @ state[1]
    state[4] = (state[4]+.03).requires_grad_(True)
    state[5] = (state[5]+.5).requires_grad_(True)
    previous_state = tuple(x.clone() for x in ref)
    action = torch.full((2,12),8.,requires_grad=True)
    previous = torch.ones_like(action)
    context = torch.zeros(2,16); context[:,1:13] = .02
    reward, terms = mdp.reward(tuple(state),f,action,previous,terms=True,
                              previous_state=previous_state,context=context)
    current_feet = mdp.kin.forward(*state)[0][:,1:]
    ref_feet = mdp.kin.forward(*ref)[0][:,1:]
    local = (state[1][:,None].transpose(-1,-2)@(current_feet-state[0][:,None])[...,None]).squeeze(-1)
    target = (ref[1][:,None].transpose(-1,-2)@(ref_feet-ref[0][:,None])[...,None]).squeeze(-1)
    foot_e2 = (local-target).square().sum(-1).square().mean(-1).sqrt()
    expected = {
        'base_position': .06*torch.exp(-(state[0]-ref[0]).square().sum(-1)/.1**2),
        'base_orientation': torch.full((2,), .06*torch.exp(-torch.tensor(.04**2+.02**2+.03**2)/.2**2)),
        'joint_position': .03*torch.exp(-(state[4]-ref[4]).square().mean(-1)/.2**2),
        'keybody_position': .06*torch.exp(-foot_e2/.02**2),
        'action_smoothness': -.006*(action-previous).norm(dim=-1),
        'joint_acceleration': -.0000002*((state[5]-previous_state[5])/.02).norm(dim=-1),
        'joint_position_limit': -.02*((mdp.soft_lo-state[4]).clamp_min(0)+(state[4]-mdp.soft_hi).clamp_min(0)).sum(-1),
        'survival': torch.full((2,),.02),
    }
    a = mdp.reward_actuation
    torque = a['kp']*(motion.q[f]+.02+a['action_scale']*action-state[4])-a['kd']*state[5]
    expected['joint_torque_limit'] = -.002*(torque.abs()-.9*a['effort']).clamp_min(0).sum(-1)
    for k,v in expected.items(): torch.testing.assert_close(terms[k],v,atol=2e-7,rtol=2e-5)
    torch.testing.assert_close(reward,sum(expected.values()),atol=2e-7,rtol=2e-5)
    assert terms['joint_torque_limit'].lt(0).all()
    reward.sum().backward()
    for x in (action,state[4],state[5]):
        assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    # At exactly identical rotations the SO(3) kernel must also have finite gradients.
    state = list(ref); state[1] = state[1].clone().requires_grad_()
    mdp.reward(tuple(state),f,action.detach(),previous,previous_state=ref,context=context).sum().backward()
    assert torch.isfinite(state[1].grad).all()


def test_bound_preserves_negative_values_and_restoring_regression_gradient():
    obj = SimpleNamespace(args=SimpleNamespace(bound_bootstrap=True,gamma=.99),
                          mdp=SimpleNamespace(max_step_reward=.23))
    raw = torch.tensor([-100.,10.,1000.],requires_grad=True)
    bounded = ReferenceLearner.bootstrap_value(obj,raw,diagnostics=True)
    torch.testing.assert_close(bounded,torch.tensor([-100.,10.,23.]))
    bounded.sum().backward()
    torch.testing.assert_close(raw.grad,torch.tensor([1.,1.,0.]))
    assert obj.last_value_diagnostics['critic_bootstrap_clipped_fraction'] == pytest.approx(1/3)
    # Only bootstraps are bounded; an overestimated raw prediction still trains down.
    raw.grad = None
    (raw-bounded.detach()).square().mean().backward()
    assert raw.grad[-1] > 0
    obj.args.bound_bootstrap = False
    assert ReferenceLearner.bootstrap_value(obj,raw) is raw


@pytest.mark.parametrize('microbatch',[4,8])
def test_full_and_micro_rollouts_accept_transition_context(task,microbatch):
    ex,motion,mdp = task
    torch.manual_seed(71)
    learner = make_learner(ex.config,motion,mdp,device='cpu')
    learner.args.pi_microbatch = microbatch
    f = torch.arange(8)+50
    context = torch.zeros(8,16); context[:,0] = 1.
    for _ in range(14):
        learner.buffer.add(dict(s=flatten_state(motion.ref_state(f)),a=torch.zeros(8,12),xi=context,
            f=f,s1=flatten_state(motion.ref_state(f+1)),r=torch.zeros(8),ep_step=f-50,
            done=torch.zeros(8,dtype=torch.bool),a_prev=torch.zeros(8,12)))
        f += 1
    values = learner.policy_update()
    assert all(torch.isfinite(v).all() for v in values)
    assert learner.last_value_diagnostics['critic_value_upper_bound'] == pytest.approx(23.)


def test_contact_penalties_cannot_silently_use_missing_forces():
    with pytest.raises(ValueError,match='contact rewards require'):
        compose_experiment(overrides=['experiment=supermimic_go2_warp54_mimic',
            'reward.terms.feet_slip.weight=-.1'])


def test_ppo_common_entry_and_supermimic_adapter_match_all_terms_and_gradients(task):
    from rl_infra.learning.reward.control_transition import evaluate_transition, failure_reasons
    from rl_infra.learning.reward.tracking import TrackingState
    _,motion,mdp=task
    f=torch.tensor([10,20]);ref=motion.ref_state(f)
    state=list(x.clone() for x in ref)
    state[0]=state[0]+torch.tensor([[0.,0.,0.],[0.,0.,.16]]) # second sample fails common height test
    state[4]=(state[4]+.02).requires_grad_();state[5]=(state[5]+.3).requires_grad_()
    action=torch.tensor([[30.]*12,[-30.]*12],requires_grad=True)
    previous=torch.full((2,12),25.);xi=torch.zeros(2,16);xi[:,1:13]=.01
    def tracking(s):
        p,r,v,w,q,qd=s;bp,br,_,_=mdp.kin.forward(*s)
        return TrackingState(p,mat_to_quat(r),w,v,q,bp[:,1:],mat_to_quat(br[:,1:]),joint_vel=qd)
    current,target=tracking(state),tracking(ref);act=mdp.reward_actuation
    pd_target=motion.q[f]+.01+act['action_scale']*action.clamp(-20,20)
    direct,terms,_=evaluate_transition(current,target,action,previous,ref[5],pd_target,
        act['kp'],act['kd'],act['effort'],mdp.soft_lo,mdp.soft_hi,mdp.zest_reward,mdp.reward_dt,termination=mdp.termination_settings)
    wrapped,wrapped_terms=mdp.reward(tuple(state),f,action,previous,terms=True,previous_state=ref,context=xi)
    assert terms.keys()==wrapped_terms.keys()
    for k in terms:torch.testing.assert_close(terms[k],wrapped_terms[k],rtol=1e-5,atol=1e-7)
    torch.testing.assert_close(direct,wrapped)
    for left,right in zip(torch.autograd.grad(direct.sum(),(action,state[4],state[5]),retain_graph=True),
                          torch.autograd.grad(wrapped.sum(),(action,state[4],state[5]))):
        torch.testing.assert_close(left,right)
    assert mdp.termination(tuple(state),f).tolist()==[False,True]
    assert terms['survival'].tolist()==pytest.approx([.02,0.])


def test_old_mimic_semantics_are_preserved_and_new_recipe_is_explicit():
    old=compose_experiment(overrides=['experiment=mimic']).config
    new=compose_experiment(overrides=['experiment=mimic_control_transition']).config
    assert old.reward.zest.input_semantics=='backend_native'
    assert old.action.clip is None
    assert new.reward.zest.input_semantics=='control_transition_v1'
    assert new.action.clip==20. and not new.action.clip_target_to_limits


@pytest.mark.parametrize('experiment',['supermimic_go2_warp54_mimic',
    'supermimic_go2_warp54_mimic_smoke','supermimic_go2_ballet_turn_2cm'])
def test_single_public_reward_schema_config_and_override_for_all_algorithms(experiment):
    from omegaconf import OmegaConf
    from rl_infra.config.schema import Reward
    override='reward.terms.joint_position.weight=0.7'
    ppo=compose_experiment(overrides=['experiment=mimic_control_transition',override]).config.reward
    supermimic=compose_experiment(overrides=['experiment='+experiment,override]).config.reward
    assert OmegaConf.get_type(ppo) is Reward
    assert OmegaConf.get_type(supermimic) is Reward
    assert OmegaConf.to_container(ppo,resolve=True)==OmegaConf.to_container(supermimic,resolve=True)
    assert 'mimic' not in supermimic
    assert 'body_pos_std' not in supermimic
    assert supermimic.terms.joint_position.weight==.7


def test_public_reward_remains_strict_despite_selecting_schema_by_kind():
    with pytest.raises(ValueError,match='not in .Reward'):
        compose_experiment(overrides=['experiment=supermimic_go2_warp54_mimic','++reward.typo_weight=1'])
