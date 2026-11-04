"""Post-step frame alignment, terminal measurements and metric units."""
from types import SimpleNamespace
import math
import torch
from rl_infra.environment.task.reference_tracking.mdp import flatten_state
from rl_infra.learning.runtime.tracking.tracking_metrics import transition_tracking_errors
from rl_infra.learning.runtime.tracking.checkpoints import prune_intermediate_checkpoints


def test_errors_use_next_reference_before_terminal_reset():
    rotation=torch.eye(3)[None]
    def state(x, q=0.):
        return (torch.tensor([[x,0.,0.]]),rotation,torch.zeros(1,3),torch.zeros(1,3),
                torch.full((1,12),q),torch.zeros(1,12))
    def ref(frame):
        assert frame.tolist()==[1]
        return state(1.)
    def forward(p,r,*rest):
        foot=p[:,None]+torch.tensor([[[0.,0.,-.2]]])
        return (torch.cat((p[:,None],foot),1),)
    mdp=SimpleNamespace(motion=SimpleNamespace(clip_id=torch.tensor([0,0]),clip_end=torch.tensor([1]),ref_state=ref),
                        kin=SimpleNamespace(forward=forward))
    # A terminal state must be compared at frame 1, not the unrelated reset.
    t={'f':torch.tensor([0]),'s1':flatten_state(state(1.01,math.pi/180)), 'terminated':torch.tensor([True])}
    e=transition_tracking_errors(mdp,t)
    torch.testing.assert_close(e['mean_root_position_error_mm'],torch.tensor([10.]),atol=.001,rtol=0)
    torch.testing.assert_close(e['joint_position_rmse_deg'],torch.tensor([1.]))
    torch.testing.assert_close(e['mean_local_tracked_body_error_mm'],torch.tensor([0.]))
    torch.testing.assert_close(e['mean_global_tracked_body_error_mm'],torch.tensor([10.]),atol=.001,rtol=0)
    t['f']=torch.tensor([1]) # last frame stays in its clip
    transition_tracking_errors(mdp,t)


def test_checkpoint_retention_numeric_order_preserves_final_and_initial(tmp_path):
    names=['initial.pt','final.pt','step_2.pt','step_10.pt','step_100.pt','step_101.pt','step_999.pt.tmp','notes.json']
    for name in names: (tmp_path/name).write_text('checkpoint')
    prune_intermediate_checkpoints(tmp_path,3)
    assert sorted(p.name for p in tmp_path.iterdir())==sorted(set(names)-{'step_2.pt'})
