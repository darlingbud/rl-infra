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
    from rl_infra.learning.metrics.physical_tracking import errors
    from rl_infra.learning.reward.tracking import TrackingState
    from rl_infra.environment.task.reference_tracking.rotations import mat_to_quat
    def adapt(sample):
        p, rotation, velocity, angular, q, qd = sample
        body = mdp.kin.forward(*sample)[0]
        return TrackingState(p,mat_to_quat(rotation),angular,velocity,q,
                             body[:,1:],None,qd)
    return errors(adapt(state), adapt(reference))
