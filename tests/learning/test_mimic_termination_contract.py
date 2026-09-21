from pathlib import Path
import torch
from omegaconf import OmegaConf
from sim2real.tasks.mimic import evaluate_termination


def inputs():
    config = OmegaConf.load(Path(__file__).resolve().parents[2]/'configs/environment/task/mimic.yaml')
    return [torch.zeros(2,3),torch.zeros(2,3),
            torch.tensor([[1.,0,0,0]]).repeat(2,1),torch.tensor([[1.,0,0,0]]).repeat(2,1),
            torch.zeros(2,4,3),torch.zeros(2,4,3),torch.zeros(2,1,3),torch.zeros(2,3),config]


def test_translation_invariance_and_shared_max_error():
    args = inputs()
    args[0][0,0] = 100
    args[4][0,:,0] = 100
    args[4][1,2,1] = .16
    reasons,errors,vector = evaluate_termination(*args)
    assert not reasons['foot_position'][0]
    assert reasons['foot_position'][1]
    torch.testing.assert_close(errors['foot_position_max_m'],vector.norm(dim=-1).amax(dim=-1))


def test_exact_threshold_is_not_failure_and_current_force_is_used():
    args = inputs()
    args[0][:,2] = .10
    args[4][:,:,2] = .10
    args[6][0,0,2] = 1.
    args[6][1,0,2] = 1.01
    reasons,errors,_ = evaluate_termination(*args)
    # The 3D-norm termination is replaced by component thresholds; the metric stays.
    assert 'base_position' not in reasons
    assert not reasons['base_height'].any() and not reasons['base_horizontal'].any()
    assert reasons['base_contact'].tolist() == [False,True]
    torch.testing.assert_close(errors['base_position_error_m'],torch.full((2,),.10))


def test_base_termination_uses_height_and_horizontal_components():
    # Height collapse/flight (z) fails; horizontal drift only fails beyond the guard.
    args = inputs()
    args[0][0,2] = .25
    args[0][1,2] = .26
    args[0][1,0] = .30  # 3D norm exceeds the old 0.10 metric, but xy is inside the guard.
    reasons,errors,_ = evaluate_termination(*args)
    assert reasons['base_height'].tolist() == [False,True]
    assert not reasons['base_horizontal'].any()
    torch.testing.assert_close(errors['base_height_error_m'],torch.tensor([.25,.26]))
    args = inputs()
    args[0][0,0] = .5
    args[0][1,0] = .51
    reasons,errors,_ = evaluate_termination(*args)
    assert reasons['base_horizontal'].tolist() == [False,True]


def test_full_roll_is_removed_from_local_foot_error_but_absolute_tilt_terminates():
    args = inputs()
    args[2][0] = torch.tensor([0.,1.,0.,0.])
    args[4][0,:,2] = 1.
    args[5][0,:,2] = -1.
    reasons,errors,_ = evaluate_termination(*args)
    assert errors['foot_position_max_m'][0] == 0
    assert reasons['base_orientation'][0]


def test_nonfinite_is_explicit_failure():
    args = inputs()
    args[4][0,0,0] = float('nan')
    reasons,errors,_ = evaluate_termination(*args)
    assert reasons['nonfinite'].tolist() == [True,False]
    assert not torch.isfinite(errors['foot_position_max_m'][0])
