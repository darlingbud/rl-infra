"""Valid-prefix sampling must learn from failure without learning auto-reset."""
import torch

from rl_infra.learning.algorithm.go2_shared.replay import Replay


def test_one_step_failures_remain_trainable_and_uniformly_sampled():
    replay=Replay(8)
    for t in range(8):
        replay.add(s0=torch.tensor([[-1.],[1.]]),ended=torch.tensor([True,False]))
    torch.manual_seed(42)
    sample=replay.sample(4096,3)
    short=sample['s0'][0,:,0]==-1
    assert .45<float(short.float().mean())<.55
    assert sample['mask'][0].eq(1).all()
    assert sample['mask'][1:,short].eq(0).all()
    assert sample['mask'][:,~short].eq(1).all()


def test_all_one_step_failures_still_supply_valid_terminal_transitions():
    replay=Replay(4)
    for t in range(4):
        replay.add(s0=torch.full((2,1),float(t)),ended=torch.ones(2,dtype=torch.bool))
    sample=replay.sample(16,3)
    assert sample is not None
    assert sample['mask'][0].eq(1).all()
    assert sample['mask'][1:].eq(0).all()


def test_mask_keeps_terminal_step_and_survives_ring_wrap():
    replay=Replay(5)
    for t in range(8):
        replay.add(s0=torch.full((2,1),float(t)),ended=torch.full((2,),t==5,dtype=torch.bool))
    sample=replay.sample(512,3)
    assert sample['s0'].min()>=3 and sample['s0'].max()<=7
    torch.testing.assert_close(sample['s0'][1:]-sample['s0'][:-1],torch.ones(2,512,1))
    # End at global step 5: [3,4,5] is all valid, [4,5,6] excludes only 6.
    torch.testing.assert_close(sample['mask'],(sample['s0'][...,0]<=5).float())


def test_masked_world_objective_has_no_gradient_after_terminal():
    error=torch.ones(3,2,4,requires_grad=True)
    mask=torch.tensor([[1.,1.],[1.,0.],[0.,0.]])
    loss=(error.square().mean(-1)*mask).sum()/2
    loss.backward()
    assert loss==1.5
    torch.testing.assert_close(error.grad,mask[...,None].expand_as(error)/4)


def test_sample_window_one_and_empty_buffer():
    replay=Replay(2)
    assert replay.sample(4,1) is None
    replay.add(s0=torch.ones(2,1),ended=torch.ones(2,dtype=torch.bool))
    assert replay.sample(4,2) is None
    assert replay.sample(4,1)['mask'].eq(1).all()
