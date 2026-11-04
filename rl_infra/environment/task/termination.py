"""Public reference-relative height/tilt failure protocol.

No timeout enters failure/survival. Tilt is the absolute difference in world-up
projection of the base local z axis, not a geodesic orientation angle.
"""
import torch


def height_tilt_errors(position, rotation_up_z, reference_position, reference_up_z):
    return ((position[...,2]-reference_position[...,2]).abs(),
            (rotation_up_z-reference_up_z).abs())


def height_tilt_failure(height, tilt, height_limit, tilt_limit):
    return {'base_height':height > height_limit,
            'base_orientation_tracking':tilt > tilt_limit}


def soft_failure(height, tilt, height_limit, tilt_limit, height_temperature, tilt_temperature):
    alive = torch.sigmoid((height_limit-height)/height_temperature)*torch.sigmoid((tilt_limit-tilt)/tilt_temperature)
    return 1-alive


def root_errors(current, reference):
    q = current.base_quat_w / current.base_quat_w.norm(dim=-1,keepdim=True)
    rq = reference.base_quat_w / reference.base_quat_w.norm(dim=-1,keepdim=True)
    height,tilt = height_tilt_errors(current.base_pos_w,1-2*q[...,1:3].square().sum(-1),
                                    reference.base_pos_w,1-2*rq[...,1:3].square().sum(-1))
    return height,tilt,q,rq


def failure_reasons(current, reference, settings):
    height,tilt,q,rq=root_errors(current,reference)
    height_limit=getattr(settings,'height_error_m',None)
    tilt_limit=getattr(settings,'tilt_error',None)
    if height_limit is None:height_limit=settings.transition_height_error_m
    if tilt_limit is None:tilt_limit=settings.transition_tilt_error
    reasons=height_tilt_failure(height,tilt,height_limit,tilt_limit)
    reasons['nonfinite'] = ~(torch.isfinite(current.base_pos_w).all(-1) & torch.isfinite(q).all(-1) &
                             torch.isfinite(reference.base_pos_w).all(-1) & torch.isfinite(rq).all(-1))
    return reasons


def boundaries(failed, elapsed_steps, max_steps, next_frame, clip_end):
    """Keep failure distinct from both causes of truncation, including overlap."""
    timed_out = elapsed_steps >= max_steps
    ended = next_frame >= clip_end
    return {'terminated':failed,'truncated':timed_out,'clip_end':ended,
            'done':failed | timed_out | ended}
