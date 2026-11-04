"""Protocol tests use heterogeneous samples so mean(RMSE) != global RMS."""
from types import SimpleNamespace
import torch
import pytest
from rl_infra.learning.metrics.physical_tracking import errors, reduce_transitions, valid_transition_mask
from rl_infra.learning.metrics.tracking import RolloutMetrics


def state(joints):
    b, n = joints.shape
    return SimpleNamespace(base_pos_w=torch.zeros(b,3), base_quat_w=torch.tensor([[1.,0,0,0]]).expand(b,-1),
        base_lin_vel_w=torch.zeros(b,3),base_ang_vel_w=torch.zeros(b,3),joint_pos=joints,
        joint_vel=torch.zeros(b,n),keybody_pos_w=torch.zeros(b,4,3))


def test_public_metric_batch_partition_and_gradient():
    q=torch.tensor([[0.,0.],[3.,4.],[1.,2.]],requires_grad=True)
    values=errors(state(q),state(torch.zeros_like(q)))
    expected=torch.tensor([0.,(12.5)**.5,(2.5)**.5])*(180/torch.pi)
    torch.testing.assert_close(values['joint_position_rmse_deg'],expected)
    for chunks in ([3],[1,2],[2,1]):
        metrics=RolloutMetrics()
        start=0
        for size in chunks:
            metrics.add('rmse',values['joint_position_rmse_deg'][start:start+size]); start+=size
        assert metrics.drain()['rmse']==pytest.approx(float(expected.mean()))
    values['joint_position_mae_deg'].sum().backward()
    assert torch.isfinite(q.grad).all() and q.grad[1].abs().sum()>0


def test_terminal_transition_kept_and_failed_tail_masked():
    terminal=torch.tensor([[False,False],[True,False],[False,True],[False,False]])
    mask=valid_transition_mask(terminal)
    assert mask.tolist()==[[True,True],[True,True],[False,True],[False,False]]
    values=torch.tensor([[1.,2.],[3.,4.],[float('nan'),5.],[float('nan'),float('nan')]])
    torch.testing.assert_close(reduce_transitions(values,mask),torch.tensor(3.))
    with pytest.raises(ValueError,match='empty'):
        reduce_transitions(values,torch.zeros_like(mask))


def test_zero_error_tracking_has_finite_gradients():
    q=torch.zeros(2,3,requires_grad=True)
    current=state(q);reference=state(torch.zeros_like(q))
    current.base_quat_w=current.base_quat_w.clone().requires_grad_()
    sum(value.sum() for value in errors(current,reference).values()).backward()
    assert torch.isfinite(q.grad).all()
    assert torch.isfinite(current.base_quat_w.grad).all()
