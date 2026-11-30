from types import SimpleNamespace
import math
import pytest
import torch
from rl_infra.learning.action.residual import construct
from rl_infra.environment.motion.sampling import offset_frames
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


@pytest.mark.parametrize(
    ("termination_kind", "expected"),
    [
        ("height_tilt_v1", (1. / (1. + math.exp(-(.15 - .1) / (.15 * .5))))
         * (1. / (1. + math.exp(-(.8 / (.8 * .5)))))),
        ("backend_native", (1. / (1. + math.exp(-2.))) ** 3 / 32.),
    ],
)
def test_shared_supermimic_survival_preserves_each_failure_protocol(
    termination_kind, expected,
):
    from rl_infra.learning.algorithm.supermimic.survival import soft_survival

    q = torch.tensor([[1., 0., 0., 0.]])
    current = SimpleNamespace(
        base_pos_w=torch.tensor([[0., 0., .1]]),
        base_quat_w=q,
    )
    reference = SimpleNamespace(
        base_pos_w=torch.zeros(1, 3),
        base_quat_w=q,
    )
    velocity = torch.tensor([[1., 0., 0.]], requires_grad=True)
    state = SimpleNamespace(
        root_position_w=current.base_pos_w,
        root_orientation_wxyz=q,
        root_linear_velocity_w=velocity,
        base_contact_force_w=torch.tensor([[10., 0., 0.]]),
    )
    task = SimpleNamespace(
        base_contact_force_n=10.,
        base_height_error_m=.1,
        base_horizontal_error_m=.2,
        base_roll_pitch_rad=1.,
        base_orientation_abort_rad=1.,
        foot_position_error_m=.3,
        base_speed_m_s=1.,
    )
    termination = SimpleNamespace(height_error_m=.15, tilt_error=.8)
    errors = {
        "base_height_error_m": torch.tensor([.1]),
        "base_horizontal_error_m": torch.tensor([.2]),
        "foot_position_max_m": torch.tensor([.3]),
    }

    result = soft_survival(
        state, current, reference, errors, task, termination, .5,
        termination_kind=termination_kind,
    )

    assert result.item() == pytest.approx(expected)
    if termination_kind == "backend_native":
        result.sum().backward()
        assert torch.isfinite(velocity.grad).all()
        assert velocity.grad.abs().sum() > 0


def test_public_threshold_override_reaches_both_algorithms():
    for recipe in ('mimic_control_transition','supermimic_go2_warp54_mimic'):
        c=compose_experiment(overrides=['experiment='+recipe,'termination.height_error_m=.21']).config
        assert c.termination.height_error_m==.21


def test_public_native_ppo_has_no_world_model_algorithm_configuration():
    from rl_infra.config.runtime import compose_experiment
    c=compose_experiment(overrides=['experiment=ppo_go2_control_transition']).config
    assert c.algorithm.name=='mimic_ppo' and c.algorithm.model is None


def test_public_transition_rejects_unbounded_physical_residuals():
    from rl_infra.config.runtime import ConfigurationError
    with pytest.raises(ConfigurationError,match='execution clip 20'):
        compose_experiment(overrides=['experiment=mimic_control_transition','action.clip=null'])
