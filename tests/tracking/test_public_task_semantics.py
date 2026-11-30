from types import SimpleNamespace
import pytest
import torch
from rl_infra.learning.action.residual import construct
from rl_infra.environment.motion.sampling import offset_frames
from rl_infra.environment.task.reference_tracking.task import ReferenceTrackingTask
from rl_infra.environment.task.termination import boundaries, failure_reasons, soft_failure
from rl_infra.config.runtime import compose_experiment


def test_reference_and_standing_residual_share_processing_and_gradient():
    a=torch.tensor([[50.,-.5]],requires_grad=True)
    options=dict(scale=torch.tensor([.1,.2]),calibration=torch.tensor([[.01,-.02]]),clip=20.)
    stand=torch.tensor([[0.,1.]]);ref=torch.tensor([[.2,.3]])
    e,s=construct(a,stand,**options);er,r=construct(a,ref,**options)
    torch.testing.assert_close(e,er);torch.testing.assert_close(r-s,ref-stand)
    r.sum().backward();torch.testing.assert_close(a.grad,torch.tensor([[0.,.2]]))
    _,clipped=construct(a,ref,**options,clip_target_to_limits=True,lower=torch.tensor([-.1,-.1]),upper=torch.tensor([.1,.1]))
    assert (clipped.abs()<=.1).all()
    e,_=construct(a,ref,scale=1.,squash='tanh');assert (e.abs()<=1).all()


def test_multi_clip_future_never_crosses_boundary():
    f=torch.tensor([0,2,3,6]);ids=torch.tensor([0,0,0,1,1,1,1]);starts=torch.tensor([0,3]);ends=torch.tensor([2,6])
    assert offset_frames(f,[-1,0,1,5],ids,starts,ends).tolist()==[[0,0,1,2],[1,2,2,2],[3,3,4,6],[5,6,6,6]]
    assert offset_frames(f,[1],ids,starts,ends,boundary='loop').flatten().tolist()==[1,0,4,3]


def test_failure_timeout_and_end_are_independent():
    q=torch.tensor([[1.,0,0,0]])
    current=SimpleNamespace(base_pos_w=torch.tensor([[0.,0.,.3]]),base_quat_w=q)
    ref=SimpleNamespace(base_pos_w=torch.zeros(1,3),base_quat_w=q)
    cfg=SimpleNamespace(height_error_m=.15,tilt_error=.8)
    reason=failure_reasons(current,ref,cfg);assert reason['base_height'].item()
    b=boundaries(reason['base_height'],torch.tensor([5]),5,torch.tensor([2]),torch.tensor([2]))
    assert all(v.item() for v in b.values())
    h=torch.tensor([.3],requires_grad=True)
    soft_failure(h,torch.zeros(1),.15,.8,.02,.04).sum().backward();assert h.grad.item()>0


def test_public_threshold_override_reaches_both_algorithms():
    for recipe in ('mimic_control_transition','supermimic_go2_warp54_mimic'):
        c=compose_experiment(overrides=['experiment='+recipe,'termination.height_error_m=.21']).config
        assert c.termination.height_error_m==.21


def test_task_actor_noise_uses_shared_gaussian_sample_in_declared_sensor_units():
    config = SimpleNamespace(
        enabled=True,
        observation_noise=SimpleNamespace(
            enabled=True,
            distribution="gaussian",
            actor_only=True,
            std={
                "torso_ang_vel_b": 0.1,
                "torso_gravity_b": 0.015,
                "joint_pos": 0.005,
                "joint_vel": 0.25,
            },
        ),
    )
    task = ReferenceTrackingTask(
        SimpleNamespace(), SimpleNamespace(), termination_kind="backend_native",
        base_index=0, keybody_indices=(), contact_indices=(),
        randomization_config=config,
    )
    actor_fields = {
        "torso_ang_vel_b": torch.zeros(1, 3),
        "torso_gravity_b": torch.zeros(1, 3),
        "joint_pos": torch.zeros(1, 2),
        "joint_vel": torch.zeros(1, 2),
        "last_action": torch.ones(1, 2),
    }
    standard_normal_sample = {
        name: torch.full_like(value, 2.)
        for name, value in actor_fields.items() if name != "last_action"
    }

    observed = task.actor_observations(
        actor_fields, samples=standard_normal_sample)

    torch.testing.assert_close(
        observed["torso_ang_vel_b"], torch.full((1, 3), 0.2))
    torch.testing.assert_close(
        observed["torso_gravity_b"], torch.full((1, 3), 0.03))
    torch.testing.assert_close(
        observed["joint_pos"], torch.full((1, 2), 0.01))
    torch.testing.assert_close(
        observed["joint_vel"], torch.full((1, 2), 0.5))
    torch.testing.assert_close(observed["last_action"], actor_fields["last_action"])
    for name, value in actor_fields.items():
        expected = (
            torch.zeros_like(value)
            if name != "last_action"
            else torch.ones_like(value)
        )
        torch.testing.assert_close(value, expected)


def test_disabled_task_actor_noise_returns_clean_fields_without_sampling(monkeypatch):
    config = SimpleNamespace(
        enabled=False,
        observation_noise=SimpleNamespace(
            enabled=True, distribution="gaussian", actor_only=True,
            std={"torso_ang_vel_b": 0.1},
        ),
    )
    task = ReferenceTrackingTask(
        SimpleNamespace(), SimpleNamespace(), termination_kind="backend_native",
        base_index=0, keybody_indices=(), contact_indices=(),
        randomization_config=config,
    )
    fields = {"torso_ang_vel_b": torch.ones(1, 3)}

    def unexpected_sample(*_args, **_kwargs):
        raise AssertionError("disabled actor noise must not sample")

    monkeypatch.setattr(torch, "randn_like", unexpected_sample)
    assert task.actor_observations(fields) is fields


def test_public_native_ppo_has_no_world_model_algorithm_configuration():
    from rl_infra.config.runtime import compose_experiment
    c=compose_experiment(overrides=['experiment=ppo_go2_control_transition']).config
    assert c.algorithm.name=='mimic_ppo' and c.algorithm.model is None


def test_public_transition_rejects_unbounded_physical_residuals():
    from rl_infra.config.runtime import ConfigurationError
    with pytest.raises(ConfigurationError,match='execution clip 20'):
        compose_experiment(overrides=['experiment=mimic_control_transition','action.clip=null'])
