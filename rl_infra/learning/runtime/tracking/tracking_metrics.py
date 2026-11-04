"""Physical tracking errors at the post-step reference, before any reset.

Training logs average real transitions, including terminal transitions. Evaluation
averages executed transitions per clip, then averages clips; failed tails are not
invented tracking measurements. Positions use mm, joint/rotation errors degrees.
"""
import math
import torch
from rl_infra.environment.task.reference_tracking.mdp import unflatten_state


@torch.no_grad()
def transition_tracking_errors(mdp, transition):
    frame = transition['f']
    frame = torch.minimum(frame+1, mdp.motion.clip_end[mdp.motion.clip_id[frame]])
    state = unflatten_state(transition['s1'])
    reference = mdp.motion.ref_state(frame)
    p, rotation, velocity, angular, q, qd = state
    rp, rr, rv, rw, rq, rqd = reference
    body = mdp.kin.forward(*state)[0]
    target_body = mdp.kin.forward(*reference)[0]
    local = torch.einsum('bij,bkj->bki', rotation.transpose(-1,-2), body[:,1:]-p[:,None])
    target_local = torch.einsum('bij,bkj->bki', rr.transpose(-1,-2), target_body[:,1:]-rp[:,None])
    angle = torch.acos(((rotation*rr).sum((-1,-2))-1).mul(.5).clamp(-1.,1.))
    joint_error = (q-rq)* (180/math.pi)
    return dict(
        mean_root_position_error_mm=(p-rp).norm(dim=-1)*1000,
        mean_root_orientation_error_deg=angle*(180/math.pi),
        joint_position_rmse_deg=joint_error.square().mean(-1).sqrt(),
        joint_position_mae_deg=joint_error.abs().mean(-1),
        joint_velocity_rmse_rad_s=(qd-rqd).square().mean(-1).sqrt(),
        mean_local_tracked_body_error_mm=(local-target_local).norm(dim=-1).mean(-1)*1000,
        mean_global_tracked_body_error_mm=(body-target_body).norm(dim=-1).mean(-1)*1000,
        root_linear_velocity_error_m_s=(velocity-rv).norm(dim=-1),
        root_angular_velocity_error_rad_s=(angular-rw).norm(dim=-1))
