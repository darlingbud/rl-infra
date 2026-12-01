"""Go2 task and optimizer invariants without importing Isaac Sim."""
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from omegaconf import OmegaConf
from rl_infra.config.experiment import compose_experiment,ConfigurationError
from rl_infra.learning.preflight import preflight
from rl_infra.backends.isaaclab.control_task_adapter import IsaacLabGo2Adapter
from rl_infra.backends.isaaclab.control_task_adapter import foot_boundary_disagreements
from rl_infra.learning.algorithm.go2_shared.learner import Learner
from rl_infra.learning.algorithm.go2_shared.replay import Replay
from rl_infra.model.network.world_model.go2 import Dynamics
from rl_infra.config.reward import tracking_names


from tests.support.go2 import config, task, task_for, physical


def test_capture_excludes_reset_caches_and_preserves_first_physical_step(task):
    s,_=physical(task)
    e=task.env
    e.metric_steps=torch.tensor([0,1,0,5])
    e.scene=SimpleNamespace(env_origins=torch.zeros(4,3))
    e.reward_contact_ids=list(range(4))
    d=SimpleNamespace(root_link_pos_w=s[:,:3],root_link_quat_w=s[:,3:7],
        root_link_lin_vel_w=s[:,7:10],root_link_ang_vel_w=s[:,10:13],
        joint_pos=s[:,13:25],joint_vel=s[:,25:37],
        joint_acc=torch.full((4,12),123.),computed_torque=torch.full((4,12),98.))
    e.robot=SimpleNamespace(data=d)
    base=torch.full((4,1,3),13878.)
    feet=torch.full((4,4,3),999.)
    e.base_contact=SimpleNamespace(data=SimpleNamespace(net_forces_w=base))
    e.foot_contact=SimpleNamespace(data=SimpleNamespace(net_forces_w=feet))
    reset=torch.tensor([True,False,True,False])
    captured=task.capture()
    torch.testing.assert_close(captured[:,:37],s[:,:37])
    assert (captured[reset,37:]==0).all()
    assert (captured[~reset,37:49]==123.).all()
    assert (captured[~reset,49:61]==98.).all()
    assert (captured[~reset,61:64]==13878.).all()
    assert (captured[~reset,64:]==999.).all()
    # Readout must not overwrite PhysX caches, including other environments.
    assert (d.computed_torque==98.).all() and (base==13878.).all()
    e.metric_steps[0]=1
    assert (task.capture()[0,49:61]==98.).all()


def test_reset_auxiliaries_cannot_enter_model_or_critic(task):
    s,clock=physical(task);clock[:,2]=torch.tensor([0,1,0,5])
    s[:,37:]=13878.
    clean=s.clone();clean[clock[:,2]==0,37:]=0
    action=torch.zeros(4,12);ctx=task.context();model=Dynamics(task,task.c)
    torch.testing.assert_close(model.inputs(s,action,ctx,clock),model.inputs(clean,action,ctx,clock))
    actor,critic=task.observations(s,clock,action,ctx,torch.ones(4,4))
    clean_actor,clean_critic=task.observations(clean,clock,action,ctx,torch.ones(4,4))
    torch.testing.assert_close(actor,clean_actor)
    torch.testing.assert_close(critic,clean_critic)
    # A measured high force in a real transition must remain visible.
    measured_clock=clock.clone();measured_clock[:,2]=1
    assert not torch.equal(model.inputs(s,action,ctx,measured_clock),model.inputs(clean,action,ctx,measured_clock))


@pytest.mark.parametrize('override',['assistive_wrench.enabled=true',
    'robot.actuator_kind=unitree_go2',
    'algorithm.model.world_window=100','normalization.world_output_floor.contact_force=0'])
def test_unsupported_combinations_fail_before_simulation(override):
    with pytest.raises(ConfigurationError): config(extra=[override])


def test_physical_randomization_is_accepted_before_simulation():
    experiment = config(extra=[
        'randomization.enabled=true',
        'randomization.dynamics.mass_scale=[0.8,1.2]',
    ])
    assert experiment.config.randomization.enabled


def test_shared_go2_accepts_an_explicit_history_observation_layout():
    experiment=config(extra=['model/observation@observation=mimic_history10'])
    assert experiment.config.observation.history_length > 1
    assert experiment.config.observation.actor_history_terms


def offset_history_experiment(method='ppo_go2_shared'):
    terms='[torso_ang_vel_b,torso_gravity_b,joint_pos,joint_vel,last_action,' \
          'reference_base_height,reference_base_lin_vel_b,reference_base_ang_vel_b,' \
          'reference_gravity_b,reference_joint_pos,reference_yaw_error_sincos,' \
          'reference_base_position_error_xy,future_reference]'
    return config(method,extra=[
        'model/observation@observation=mimic_history10_future10',
        'observation.future_reference_terms=[reference_joint_pos,reference_base_height]',
        f'observation.actor_terms={terms}',
    ])


def task_observation(task):
    state,clock=physical(task)
    action=torch.zeros(4,12)
    reward,tracking,terminated,_=task.reward(state,clock,action,action)
    history=task.observation_assembler.snapshot()
    actor,critic,history=task.observations(
        state,clock,action,task.context(),tracking,history_state=history,
        advance_history=True,return_history=True)
    return state,clock,action,reward,tracking,terminated,actor,critic,history


def test_ppo_updates_on_parameterized_history_future_yaw_xy_layout():
    experiment=offset_history_experiment()
    task=task_for(experiment)
    state,clock,action,reward,tracking,terminated,actor,critic,history=task_observation(task)
    from rl_infra.learning.observation.spec import layout
    expected_actor=layout(task.c.observation,'actor',task.observation_assembler.sizes)['dimension']
    expected_critic=layout(task.c.observation,'critic',task.observation_assembler.sizes)['dimension']
    assert actor.shape == (4,expected_actor)
    assert critic.shape == (4,expected_critic)
    assert actor.shape[-1] != 64
    learner=Learner(task,actor.shape[-1],critic.shape[-1],task.c,'cpu')
    with torch.no_grad():
        sampled,logp=learner.act(actor)
    rollout=[dict(actor=actor,critic=critic,action=sampled,logp=logp,reward=reward,
                  next_critic=critic,terminated=terminated,ended=terminated)
             for _ in range(4)]
    learner.ppo(rollout)
    assert learner.actor_updates > 0
    assert learner.actor.norm.mean.numel() == expected_actor
    assert history['actor'].shape[1] > task.c.observation.history_length


@pytest.mark.parametrize("algorithm", ["ppo", "supermimic"])
def test_learner_updates_ignore_nested_transition_logging_metadata(algorithm):
    experiment = config(
        "ppo_go2_shared" if algorithm == "ppo" else "supermimic_go2")
    task = task_for(experiment)
    state, clock, action, reward, tracking, terminated, actor, critic, _ = task_observation(task)
    learner = Learner(task, actor.shape[-1], critic.shape[-1], task.c, "cpu")
    with torch.no_grad():
        sampled, logp = learner.act(actor)
    transition = {
        "s0": state,
        "s1": state,
        "clock": clock,
        "previous": action,
        "tracking0": tracking,
        "context": task.context(),
        "actor": actor,
        "critic": critic,
        "action": sampled,
        "logp": logp,
        "reward": reward,
        "next_critic": critic,
        "terminated": terminated,
        "ended": terminated,
        "public_metrics": {
            "randomization": {"mass_kg": torch.ones(actor.shape[0])},
        },
    }

    for vector_steps in range(1, 5):
        learner.observe_real_transition(transition, vector_steps)
    if algorithm == "ppo":
        learner.finish_iteration()

    assert learner.actor_updates > 0
    assert learner.critic_updates > 0
    if algorithm == "supermimic":
        assert learner.world_updates > 0


def test_supermimic_imagination_advances_explicit_sparse_history():
    task=task_for(offset_history_experiment('supermimic_go2'))
    state,clock,action,reward,tracking,terminated,actor,critic,history=task_observation(task)
    learner=Learner(task,actor.shape[-1],critic.shape[-1],task.c,'cpu')
    learner.replay.add(
        s0=state,s1=state,clock=clock,previous=action,tracking0=tracking,
        context=task.context(),actor=actor,critic=critic,action=action,
        logp=torch.zeros(4),reward=reward,next_critic=critic,
        terminated=terminated,ended=terminated,
        actor_history=history['actor'],critic_history=history['critic'])
    metrics=learner.imagine()
    assert learner.actor_updates == learner.critic_updates == 1
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())


@pytest.mark.parametrize("policy_gradient", [False, True])
@pytest.mark.parametrize("predicted_branch", [False, True, "mixed"])
@pytest.mark.parametrize("imagination_horizon", [1, 2])
def test_imagined_policy_update_routes_estimator_gradient_without_coupling_real_supervision(
    policy_gradient, predicted_branch, imagination_horizon,
):
    experiment = config(
        "supermimic_go2_warp54_mimic_odometry_smoke",
        extra=[
            "machine.device=cpu",
            f"algorithm.odometry.policy_gradient={str(policy_gradient).lower()}",
            "algorithm.odometry.truth_steps=0",
            "algorithm.odometry.ramp_steps=0",
            "algorithm.model.warmup_steps=1",
            "algorithm.model.world_window=1",
            "algorithm.model.world_batch=4",
            "algorithm.model.imagination_batch=4",
            f"algorithm.model.imagination_horizon={imagination_horizon}",
        ],
    )
    task = task_for(experiment)
    state, clock = physical(task)
    state[:, 0] += 0.1
    previous = torch.zeros(4, 12)
    context = task.context()
    reward, tracking, terminated, _ = task.reward(
        state, clock, previous, previous)
    actor, critic = task.observations(
        state, clock, previous, context, tracking)
    from rl_infra.learning.observation.spec import layout

    actor_layout = layout(
        task.c.observation, "actor", task.observation_assembler.sizes)
    learner = Learner(
        task,
        actor.shape[-1],
        critic.shape[-1],
        task.c,
        "cpu",
        odometry_layout=actor_layout,
    )
    from rl_infra.learning.algorithm.supermimic.odometry import odometry_features

    features = odometry_features(
        actor, previous, task.n, actor_layout=actor_layout)
    history = features[:, None].expand(
        -1, learner.odometry.history_length, -1).clone()
    learner.replay.add(
        s0=state,
        s1=state.clone(),
        clock=clock,
        previous=previous,
        tracking0=tracking,
        context=context,
        actor=actor,
        critic=critic,
        action=previous,
        logp=torch.zeros(4),
        reward=reward,
        next_critic=critic,
        terminated=terminated,
        ended=terminated,
        odometry_history=history,
        odometry_origin=state[:, :2].clone(),
        odometry_displacement=torch.zeros(4, 2),
        odometry_predicted=(torch.tensor([False, True, False, True]) if predicted_branch == "mixed"
                            else torch.full((4,), predicted_branch, dtype=torch.bool)),
        odometry_selected_position=state[:, :2].clone(),
        odometry_policy_history=history.clone(),
        odometry_policy_displacement_before=torch.zeros(4, 2),
        odometry_policy_yaw=torch.zeros(4),
        odometry_policy_valid=torch.ones(4, dtype=torch.bool),
    )
    estimator_before = {
        name: value.detach().clone()
        for name, value in learner.odometry.estimator.state_dict().items()
    }
    policy_before = {
        name: value.detach().clone()
        for name, value in learner.actor.state_dict().items()
    }
    real_history_before = learner.odometry.history.clone()
    real_displacement_before = learner.odometry.integrator.displacement.clone()

    # Observe the actual learner boundary, including replay's sampled row order.
    original_step = learner.world.step

    def moving_step(*args):
        next_state = original_step(*args).clone()
        next_state[:, 0] = next_state[:, 0] + 1.0
        return next_state

    learner.world.step = moving_step
    original_advance = learner._advance_imagined_odometry
    original_replace = learner._with_estimated_tracking_position
    selected = {}

    def advance(*args):
        selected["predicted"] = args[-1]
        result = original_advance(*args)
        selected["estimate"] = args[-2] + result[1]
        return result

    def replace(observations, current_state, position):
        mask = selected["predicted"]
        torch.testing.assert_close(position[~mask], current_state[~mask, :2])
        torch.testing.assert_close(position[mask], selected["estimate"][mask])
        result = original_replace(observations, current_state, position)
        torch.testing.assert_close(result[~mask], observations[~mask])
        return result

    learner._advance_imagined_odometry = advance
    learner._with_estimated_tracking_position = replace
    torch.manual_seed(77)
    first_metrics = learner.imagine()
    second_metrics = learner.imagine()
    assert all(
        torch.isfinite(torch.tensor(value))
        for metrics in (first_metrics, second_metrics)
        for value in metrics.values()
    )
    assert any(
        not torch.equal(policy_before[name], value)
        for name, value in learner.actor.state_dict().items()
    )
    estimator_changed = any(
        not torch.equal(estimator_before[name], value)
        for name, value in learner.odometry.estimator.state_dict().items()
    )
    assert estimator_changed is (policy_gradient and bool(predicted_branch))
    torch.testing.assert_close(learner.odometry.history, real_history_before)
    torch.testing.assert_close(
        learner.odometry.integrator.displacement, real_displacement_before)


def test_world_targets_roundtrip_and_zero_error(task):
    state,clock=physical(task); model=Dynamics(task,task.c)
    target=state.clone(); target[:,:3]+=.01; target[:,13:25]+=.02
    target[:,37:49]+=2; target[:,49:61]+=3; target[:,61:]+=4
    delta=model.targets(state,target)
    with torch.no_grad(): model.out_norm.mean.copy_(delta[0])
    result=model.step(state,torch.zeros(4,12),task.context(),clock)
    torch.testing.assert_close(result,target,atol=2e-6,rtol=1e-5)
    torch.testing.assert_close(model.error(result,target),torch.zeros(4,75),atol=3e-6,rtol=0)
    assert torch.isfinite(torch.autograd.grad(model.error(result,target).square().mean(),
        model.net[-1].weight)[0]).all()


def test_observation_dimensions_and_differentiable_physical_task(task):
    state,clock=physical(task); state.requires_grad_()
    a=torch.ones(4,12,requires_grad=True)*.01
    reward,tracking,failed,_=task.reward(state,clock,a,torch.zeros_like(a))
    actor,critic=task.observations(state,clock,a,task.context(),tracking)
    from rl_infra.learning.observation.spec import layout
    expected=layout(task.c.observation,'actor',task.observation_assembler.sizes)['dimension']
    assert actor.shape == (4,expected)
    assert critic.shape[-1] > actor.shape[-1] and not failed.any()
    loss=reward.mean()+task.survival(state,clock).mean()+critic.square().mean()
    grad=torch.autograd.grad(loss,state)[0]
    assert torch.isfinite(grad).all()
    assert grad.abs().sum() > 0


def test_replay_windows_and_resume_boundary():
    r=Replay(5)
    for t in range(9):
        r.add(s0=torch.full((2,1),float(t)),ended=torch.tensor([t==6,t==7]))
    for _ in range(5):
        b=r.sample(30,2)
        assert torch.equal(b['s0'][1]-b['s0'][0],torch.ones(30,1))
        torch.testing.assert_close(b['mask'][1],(~b['ended'][0]).float())
    restored=Replay(5); restored.load_state_dict(r.state_dict())
    assert restored.data['ended'][(restored.cursor-1)%5].all()


def test_termination_parity_allows_only_nearby_foot_boundary_roundoff():
    shared={'foot_position':torch.tensor([True,True,True,False,True]),
            'base_contact':torch.tensor([False,False,True,False,False])}
    native={'foot_position':torch.tensor([False,False,False,True,False]),
            'base_contact':torch.zeros(5,dtype=torch.bool)}
    allowed=foot_boundary_disagreements(shared,native,
        torch.tensor([.0800006,.081,.0800006,.0799994,.0800006]),
        torch.tensor([.0799994,.0799994,.0799994,.0800006,.079]),.08,5e-4)
    # Both directions are legitimate; distant errors and other guards are not.
    assert allowed.tolist() == [True,False,False,True,False]


def test_model_and_actor_updates_preserve_model_freeze(task):
    torch.manual_seed(42)
    s,clock=physical(task); prev=torch.zeros(4,12); ctx=task.context()
    reward,tracking,terminated,_=task.reward(s,clock,prev,prev)
    actor,critic=task.observations(s,clock,prev,ctx,tracking)
    learner=Learner(task,actor.shape[-1],critic.shape[-1],task.c,'cpu')
    for i in range(3):
        b=dict(s0=s,s1=s,clock=clock,previous=prev,tracking0=tracking,context=ctx,
            actor=actor,critic=critic,action=prev,logp=torch.zeros(4),reward=reward,
            next_critic=critic,terminated=terminated,ended=terminated)
        learner.replay.add(**b); clock=task.advance(clock)
    metrics=learner.fit_world()
    before={k:v.clone() for k,v in learner.world.state_dict().items()}
    metrics.update(learner.imagine())
    assert learner.actor_updates == learner.critic_updates == learner.world_updates == 1
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    assert metrics['actor_grad'] > 0
    for k,v in learner.world.state_dict().items(): torch.testing.assert_close(v,before[k])
    state=learner.training_state()
    restored=Learner(task,actor.shape[-1],critic.shape[-1],task.c,'cpu'); restored.restore(state)
    torch.testing.assert_close(restored.actor(actor),learner.actor(actor))
    assert restored.world_updates == 1


def test_supermimic_model_step_fits_world_and_updates_from_real_transition():
    experiment=config(extra=['algorithm.model.warmup_steps=1',
                             'algorithm.model.world_window=1'])
    task=task_for(experiment)
    state,clock=physical(task)
    action=torch.zeros(4,12)
    context=task.context()
    reward,tracking,terminated,_=task.reward(state,clock,action,action)
    actor,critic=task.observations(state,clock,action,context,tracking)
    learner=Learner(task,actor.shape[-1],critic.shape[-1],task.c,'cpu')
    before_actor={key:value.clone() for key,value in learner.actor.state_dict().items()}
    before_world={key:value.clone() for key,value in learner.world.state_dict().items()}
    transition=dict(
        s0=state,s1=state.clone(),clock=clock,previous=action,tracking0=tracking,
        context=context,actor=actor,critic=critic,action=action,logp=torch.zeros(4),
        reward=reward,next_critic=critic,terminated=terminated,ended=terminated,
    )

    metrics=learner.model_step(transition,vector_steps=1)

    assert learner.world_updates > 0
    assert learner.actor_updates > 0 and learner.critic_updates > 0
    assert metrics['world_loss'] >= 0
    assert metrics['actor_grad'] > 0 and metrics['critic_grad'] > 0
    assert any(not torch.equal(value,before_actor[key])
               for key,value in learner.actor.state_dict().items())
    assert any(not torch.equal(value,before_world[key])
               for key,value in learner.world.state_dict().items())


def test_world_update_ignores_targets_after_episode_end(task,monkeypatch):
    s,clock=physical(task); prev=torch.zeros(4,12); ctx=task.context()
    _,tracking,_,_=task.reward(s,clock,prev,prev)
    actor,critic=task.observations(s,clock,prev,ctx,tracking)
    first=Learner(task,64,critic.shape[-1],task.c,'cpu')
    # Hold calibration fixed to isolate the valid-prefix loss and its gradient.
    for norm in (first.world.in_norm,first.world.out_norm):
        norm.count.fill_(norm.max_count)
    second=Learner(task,64,critic.shape[-1],task.c,'cpu')
    second.load_state_dict(first.state_dict())
    target=s.clone(); target[:,13]+=.005
    batch=dict(s0=s[None].expand(2,-1,-1).clone(),
               s1=target[None].expand(2,-1,-1).clone(),
               action=prev[None].expand(2,-1,-1),context=ctx[None].expand(2,-1,-1),
               clock=torch.stack((clock,task.advance(clock))),mask=torch.tensor([[1.]*4,[0.]*4]))
    changed={k:v.clone() for k,v in batch.items()}
    changed['s1'][1,:,13:25]+=10  # New-episode targets must not steer this rollout.
    monkeypatch.setattr(first.replay,'sample',lambda *args:batch)
    monkeypatch.setattr(second.replay,'sample',lambda *args:changed)
    a=first.fit_world(); b=second.fit_world()
    assert a['world_loss']>0
    assert a['world_loss']==b['world_loss']
    for x,y in zip(first.world.parameters(),second.world.parameters()):
        torch.testing.assert_close(x,y,rtol=0,atol=0)


def test_ppo_has_no_world_model(task):
    c=config('ppo_go2_shared').config
    s,clock=physical(task); a=torch.zeros(4,12); ctx=task.context()
    reward,tracking,term,_=task.reward(s,clock,a,a)
    x,cx=task.observations(s,clock,a,ctx,tracking)
    learner=Learner(task,x.shape[-1],cx.shape[-1],c,'cpu')
    assert learner.world is learner.replay is None
    with torch.no_grad(): action,logp=learner.act(x)
    rollout=[dict(actor=x,critic=cx,action=action,logp=logp,reward=reward,
                  next_critic=cx,terminated=term,ended=term) for _ in range(4)]
    metrics=learner.ppo(rollout)
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    assert learner.actor_updates > 0


def test_shared_clip_and_time_limit_clock(task):
    # Periodic clips do not truncate on wrapping unless explicitly requested.
    clock=torch.zeros(4,3); clock[:,1]=task.env.clip_period_s[0]-.02
    assert not task.truncated(clock).any()
    from copy import deepcopy
    mutable=deepcopy(task.c); OmegaConf.set_readonly(mutable,False)
    task.c=mutable
    task.c.task.terminate_at_motion_end=True
    assert task.truncated(clock).all()
    # Starting on the last frame then wrapping is a new cycle, not an end.
    assert not task.truncated(task.advance(clock)).any()
    task.c.task.terminate_at_motion_end=False
    clock[:,1]=0; clock[:,2]=499
    assert not task.truncated(clock).any()
    assert task.truncated(task.advance(clock)).all()
    task.env.clip_periodic.fill_(False)
    clock[:,2]=0; clock[:,1]=task.env.clip_period_s[0]
    assert task.truncated(clock).all()


def test_model_ignores_world_xy_and_yaw(task):
    from rl_infra.environment.robot.quaternion import multiply,rotate
    s,clock=physical(task); clock[:,2]=1; ctx=task.context(); action=torch.zeros(4,12)
    model=Dynamics(task,task.c)
    q=torch.tensor([[.9238795,0.,0.,.3826834]]).expand(4,-1)
    moved=s.clone(); moved[:,:3]=rotate(q,s[:,:3])+torch.tensor([5.,-7.,0.])
    moved[:,3:7]=multiply(q,s[:,3:7])
    moved[:,7:10]=rotate(q,s[:,7:10]); moved[:,10:13]=rotate(q,s[:,10:13])
    moved[:,61:64]=rotate(q,s[:,61:64])
    moved[:,64:]=rotate(q[:,None].expand(-1,4,-1),s[:,64:].reshape(-1,4,3)).flatten(1)
    torch.testing.assert_close(model.inputs(s,action,ctx,clock),model.inputs(moved,action,ctx,clock),atol=2e-5,rtol=1e-5)


def test_imagined_time_limit_bootstraps_then_cuts_episode(task,monkeypatch):
    s,clock=physical(task); zero=torch.zeros(4,12); ctx=task.context()
    _,tracking,term,_=task.reward(s,clock,zero,zero)
    x,cx=task.observations(s,clock,zero,ctx,tracking)
    learner=Learner(task,x.shape[-1],cx.shape[-1],task.c,'cpu')
    with torch.no_grad():
        for module in (learner.actor.net,learner.critic.net):
            for p in module.parameters(): p.zero_()
        learner.critic.net[-1].bias.fill_(2.)
    learner.replay.add(s0=s,clock=clock,previous=zero,context=ctx,tracking0=tracking,
                      actor=x,critic=cx,ended=term)
    monkeypatch.setattr(task,'truncated',lambda clock:torch.ones(len(clock),dtype=torch.bool))
    with torch.no_grad():
        s1=learner.world.step(s,zero,ctx,clock); c1=task.advance(clock)
        r,_,_,_=task.reward(s1,c1,zero,zero)
        expected=-(r+task.c.algorithm.gamma*task.survival(s1,c1)*2).mean()
    metrics=learner.imagine()
    assert metrics['actor_loss'] == pytest.approx(float(expected),abs=2e-5)
    assert metrics['imagined_survival'] == 0.


def test_model_conditions_on_exact_reference_residual_target(task):
    from rl_infra.learning.action.tensor import action_target
    from rl_infra.learning.action.scale import resolve_scale
    s,clock=physical(task); a=torch.randn(4,12)*.1; ctx=task.context()
    ref=task.references(task.advance(clock))['joint_pos']
    expected=action_target(a,ref,task.c.action,task.env.action_lower,task.env.action_upper,
        scale=a.new_tensor(resolve_scale(task.c.action.scale,task.env.motion.arrays['joint_names'].tolist())))
    model=Dynamics(task,task.c)
    features=model.inputs(s,a,ctx,clock)
    torch.testing.assert_close(features[:,-task.context_dim-12:-task.context_dim],expected)
    original=task.references
    def shifted(clock,**kwargs):
        result=original(clock,**kwargs)
        result['joint_pos']=result['joint_pos']+.1
        return result
    from unittest.mock import patch
    with patch.object(task,'references',shifted):
        changed=model.inputs(s,a,ctx,clock)
    assert not torch.equal(features,changed)


def test_algorithms_initialize_identical_policy_and_value(task):
    s,clock=physical(task); a=torch.zeros(4,12)
    _,tracking,_,_=task.reward(s,clock,a,a)
    x,cx=task.observations(s,clock,a,task.context(),tracking)
    torch.manual_seed(42); sm=Learner(task,x.shape[-1],cx.shape[-1],task.c,'cpu')
    torch.manual_seed(42); ppo=Learner(task,x.shape[-1],cx.shape[-1],config('ppo_go2_shared').config,'cpu')
    for kind in ('actor','critic'):
        for k,v in getattr(sm,kind).state_dict().items():
            torch.testing.assert_close(v,getattr(ppo,kind).state_dict()[k])


def test_normalization_changes_invalidate_full_restore_contract():
    from rl_infra.learning.preflight import contract_digest
    first=config(); _,_,policy,_=preflight(first)
    changed=config(extra=['normalization.epsilon=0.02'])
    assert contract_digest(first.config,policy) != contract_digest(changed.config,policy)
    changed=config(extra=['normalization.world_output_floor.contact_force=2.0'])
    assert contract_digest(first.config,policy) != contract_digest(changed.config,policy)


def test_public_world_model_control_feature_is_executed_residual(task):
    from rl_infra.learning.action.residual import history_value
    c=OmegaConf.create(OmegaConf.to_container(task.c,resolve=True))
    c.action.previous_action='executed';c.action.clip=20.;c.action.squash='none'
    task.c=c
    world=Dynamics(task,c)
    s,clock=physical(task);context=task.context()
    raw=torch.full((4,12),100.)
    saturated=world.inputs(s,raw,context,clock)
    at_limit=world.inputs(s,torch.full_like(raw,20.),context,clock)
    torch.testing.assert_close(saturated,at_limit)


@pytest.mark.parametrize("switch", [False, True])
@pytest.mark.parametrize("steps,fraction", [(1, 0.), (4, .5), (6, 1.)])
def test_odometry_restore_preserves_global_phase_and_rejects_recipe_change(switch, steps, fraction):
    from copy import deepcopy
    from rl_infra.learning.observation.spec import layout
    experiment = config("supermimic_go2_warp54_mimic_odometry_smoke", extra=[
        "machine.device=cpu", "algorithm.model.warmup_steps=1",
        "algorithm.model.world_window=1", "algorithm.odometry.truth_steps=1",
        "algorithm.odometry.ramp_steps=4",
        f"algorithm.odometry.policy_gradient={str(switch).lower()}"])
    task = task_for(experiment)
    s, clock = physical(task)
    _, tracking, _, _ = task.reward(s, clock, torch.zeros(4,12), torch.zeros(4,12))
    actor, critic = task.observations(s, clock, torch.zeros(4,12), task.context(), tracking)
    def make():
        return Learner(task, actor.shape[-1], critic.shape[-1], task.c, 'cpu',
            odometry_layout=layout(task.c.observation, 'actor', task.observation_assembler.sizes))
    original = make()
    original.real_vector_steps = steps
    original.input_schedule.predicted.fill_(True)
    saved = deepcopy(original.training_state())
    restored = make()
    restored.odometry.integrator.origin_xy.fill_(8)
    restored.odometry.trajectory_squared_error.fill_(5)
    restored.odometry.trajectory_coordinate_count.fill_(6)
    restored.odometry.history.fill_(9)
    restored.odometry.integrator.displacement.fill_(7)
    restored.odometry.sequences[0].append({})
    restored.restore(saved)
    assert not restored.odometry.history.any()
    assert not restored.odometry.integrator.displacement.any()
    assert not any(restored.odometry.sequences)
    assert not restored.odometry.integrator.origin_xy.any()
    assert not restored.odometry.trajectory_squared_error.any()
    assert not restored.odometry.trajectory_coordinate_count.any()
    assert not restored.input_schedule.predicted.any()
    assert torch.equal(restored.input_schedule.generator.get_state(), saved["input_schedule"]["generator_state"])
    assert restored.real_vector_steps == steps
    assert restored.input_schedule.target_fraction(steps)[1] == fraction
    OmegaConf.set_readonly(task.c, False)
    task.c.algorithm.odometry.policy_gradient = not switch
    with pytest.raises(ValueError, match='odometry.*configuration'):
        make().restore(saved)
