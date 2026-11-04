"""Reference-at-t+dt drive, and identical controls in fitted/imagined dynamics."""
import pytest
import torch
import os

from rl_infra.config.runtime import compose_experiment
from rl_infra.learning.runtime.tracking.factory import load_task, make_learner
from rl_infra.learning.action.reference_tracking import transform
from rl_infra.environment.task.reference_tracking.mdp import flatten_state, normalize_xi


@pytest.fixture(scope='module')
def task(tmp_path_factory):
    torch.set_num_threads(1)
    ex=compose_experiment(overrides=['experiment=supermimic_go2_warp54_mimic_smoke',
        'execution.precision=fp32','network.encoder_hidden=[16]','network.decoder_hidden=[16]',
        'network.world_hidden=[16]','network.critic_hidden=[16]'])
    _,motion,mdp=load_task(ex.config,ex.paths(),tmp_path_factory.mktemp('ref-residual'),device='cpu')
    return ex,motion,mdp


def test_zero_residual_tracks_next_reference_and_wm_control_matches_pd(task):
    _,motion,mdp=task
    f=torch.tensor([10,30]);xi=torch.zeros(2,16);xi[:,1:13]=.007
    a=torch.zeros(2,12,requires_grad=True)
    executed,target=transform(a,xi,profile=mdp.actuation_profile,reference_q=motion.q[f+1])
    torch.testing.assert_close(target,motion.q[f+1]+.007)
    effective=mdp.world_action(executed,f)
    torch.testing.assert_close(mdp.default_q+xi[:,1:13]+mdp.action_scale*effective,target)
    effective.sum().backward()
    torch.testing.assert_close(a.grad,torch.ones_like(a))
    # Same residual at different references must not be identical WM controls.
    end=motion.clip_end[:2]
    torch.testing.assert_close(mdp.world_action(a.detach(),end),
        (motion.q[end]-mdp.default_q)/mdp.action_scale)
    with pytest.raises(ValueError,match='frame indices'):
        mdp.world_action(a,None)


def test_clamp_applies_to_residual_before_reference_is_added(task):
    _,motion,mdp=task
    f=torch.tensor([10,30]);raw=torch.full((2,12),25.);xi=torch.zeros(2,16)
    a,target=transform(raw,xi,profile=mdp.actuation_profile,reference_q=motion.q[f+1])
    torch.testing.assert_close(a,torch.full_like(a,20.))
    torch.testing.assert_close(target,motion.q[f+1]+mdp.action_scale*20.)
    torch.testing.assert_close(mdp.default_q+mdp.action_scale*mdp.world_action(a,f),target)


def test_fitting_and_imagination_feed_same_effective_actions(task):
    ex,motion,mdp=task
    learner=make_learner(ex.config,motion,mdp,device='cpu')
    frames=torch.arange(10,18)[None].expand(2,-1)
    states=torch.stack([flatten_state(motion.ref_state(frames[:,i])) for i in range(8)],1)
    a=torch.randn(2,8,12);xi=torch.zeros(2,8,16)
    seen=[];original=learner.wm.step
    def capture(state,action,context):
        seen.append(action.detach().clone())
        return original(state,action,context)
    learner.wm.step=capture
    learner._wm_rollout(states,a,xi,frames)
    for t,actual in enumerate(seen):torch.testing.assert_close(actual,mdp.world_action(a[:,t],frames[:,t]))
    seen.clear()
    frame=frames[:,0];state=motion.ref_state(frame);context=xi[:,0]
    history=mdp.obs(state,a[:,0],context,frame)[:,None].expand(-1,10,-1)
    _,residual,_,_,_=learner._imag_step(state,history,a[:,0],frame,context,normalize_xi(context),motion.goal(frame,10))
    torch.testing.assert_close(seen[0],mdp.world_action(residual,frame))


def test_frame_indices_follow_sampled_replay_windows(task):
    ex,motion,mdp=task;learner=make_learner(ex.config,motion,mdp,device='cpu')
    for t in range(12):
        frame=torch.arange(8)+50+t
        learner.buffer.add(dict(s=flatten_state(motion.ref_state(frame)),s1=flatten_state(motion.ref_state(frame+1)),
            a=torch.zeros(8,12),a_prev=torch.zeros(8,12),xi=torch.zeros(8,16),f=frame,
            ep_step=torch.full((8,),t),done=torch.zeros(8,dtype=torch.bool),r=torch.zeros(8)))
    window=learner.buffer.sample_windows(8,8,include_frames=True)
    torch.testing.assert_close(window['f'][:,1:]-window['f'][:,:-1],torch.ones(8,7,dtype=torch.long))
    assert all(torch.isfinite(v).all() for v in learner.wm_update())


@pytest.mark.skipif(os.environ.get('TRACKING_GPU_TESTS')!='1',reason='opt-in CUDA physical PD target check')
def test_physical_pd_target_uses_next_frame_and_reward_uses_same_drive(tmp_path):
    from rl_infra.backends.mujoco_warp.tracking import WarpTrackingBackend
    from rl_infra.environment.task.reference_tracking.mdp import unflatten_state
    ex=compose_experiment(overrides=['experiment=supermimic_go2_warp54_mimic_smoke'])
    c=ex.config;model,motion,mdp=load_task(c,ex.paths(),tmp_path,device='cuda:0')
    env=WarpTrackingBackend(model,motion,mdp,2,device='cuda:0',evaluation=True,
        capture_graph=True,control_substeps=c.sim.control_substeps,execution_clip=c.action.execution_clip)
    frame=torch.tensor([40,70],device='cuda:0')
    env.reset(torch.arange(2,device='cuda:0'),frames=frame)
    transition=env.step(torch.zeros(2,12,device='cuda:0'))
    expected=motion.q[frame+1]+transition['xi'][:,1:13]
    torch.testing.assert_close(transition['pd_target'],expected)
    torch.testing.assert_close(env.ctrl,expected)
    next_state=unflatten_state(transition['s1']);a=mdp.reward_actuation
    torque=a['kp']*(expected-next_state[4])-a['kd']*next_state[5]
    penalty=-.1*c.sim.control_dt*(torque.abs()-.9*a['effort']).clamp_min(0).sum(-1)
    torch.testing.assert_close(transition['terms']['joint_torque_limit'],penalty)
    equivalent=mdp.default_q+mdp.action_scale*mdp.world_action(transition['a'],frame)+transition['xi'][:,1:13]
    torch.testing.assert_close(equivalent,transition['pd_target'])
