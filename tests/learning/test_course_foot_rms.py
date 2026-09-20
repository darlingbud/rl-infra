import torch
from sim2real.curricula.unified import course_errors


def test_rms_uses_four_distances_and_preserves_termination_max():
    vector = torch.zeros(1,4,3)
    vector[0,0,0] = .08
    errors = {'foot_position_max_m':vector.norm(dim=-1).amax(-1)}
    result = course_errors(errors,vector,['foot_position_rms_m'])
    torch.testing.assert_close(result['foot_position_rms_m'],torch.tensor([.04]))
    torch.testing.assert_close(errors['foot_position_max_m'],torch.tensor([.08]))
    assert course_errors(errors,vector,['foot_position_max_m']) == errors
