"""Current full-base-local termination and tracking errors, evaluated once per step."""
import torch
from rl_infra.environment.robot.quaternion import conjugate, rotate, orientation_error_squared


def evaluate_termination(base_pos, reference_base_pos, base_quat, reference_base_quat,
                         foot_pos, reference_foot_pos, base_force, base_velocity, config):
    errors,foot_error = tracking_geometry(base_pos,reference_base_pos,base_quat,reference_base_quat,foot_pos,reference_foot_pos)
    q = base_quat/base_quat.norm(dim=-1,keepdim=True)
    rq = reference_base_quat/reference_base_quat.norm(dim=-1,keepdim=True)
    w,x,y,z = q.unbind(-1)
    roll = torch.atan2(2*(w*x+y*z),1-2*(x.square()+y.square()))
    pitch = torch.asin((2*(w*y-z*x)).clamp(-1,1))
    # Current contact only: old contact-history peaks must not trigger failures.
    reasons = {
        'base_contact':base_force.norm(dim=-1).amax(dim=-1)>config.base_contact_force_n,
        # 终止只看分量：高度塌陷/抛飞（z）或水平漂移超护栏（xy）；三维范数仅作度量。
        'base_height':errors['base_height_error_m']>config.base_height_error_m,
        'base_horizontal':errors['base_horizontal_error_m']>config.base_horizontal_error_m,
        'base_orientation':(roll.abs()>config.base_roll_pitch_rad)|(pitch.abs()>config.base_roll_pitch_rad),
        'base_orientation_tracking':errors['base_orientation_error_rad']>config.base_orientation_abort_rad,
        'foot_position':errors['foot_position_max_m']>config.foot_position_error_m,
        'base_speed':base_velocity.norm(dim=-1)>config.base_speed_m_s,
    }
    # Non-finite states are failed samples, without host synchronization or an
    # exception that would silently omit the terminal sample from course counts.
    finite = torch.ones(base_pos.shape[0],dtype=torch.bool,device=base_pos.device)
    for value in (base_pos,reference_base_pos,q,rq,foot_pos,reference_foot_pos,base_force,base_velocity):
        finite &= torch.isfinite(value).flatten(1).all(-1)
    reasons['nonfinite'] = ~finite
    return reasons,errors,foot_error


def tracking_geometry(base_pos, reference_base_pos, base_quat, reference_base_quat,
                      foot_pos, reference_foot_pos):
    q = base_quat/base_quat.norm(dim=-1,keepdim=True)
    rq = reference_base_quat/reference_base_quat.norm(dim=-1,keepdim=True)
    local = rotate(conjugate(q)[:,None,:].expand(-1,foot_pos.shape[1],-1),foot_pos-base_pos[:,None,:])
    reference_local = rotate(conjugate(rq)[:,None,:].expand(-1,reference_foot_pos.shape[1],-1),
                             reference_foot_pos-reference_base_pos[:,None,:])
    foot_error = local-reference_local
    errors = {'foot_position_max_m':foot_error.norm(dim=-1).amax(dim=-1),
              'base_position_error_m':(base_pos-reference_base_pos).norm(dim=-1),
              'base_height_error_m':(base_pos[:,2]-reference_base_pos[:,2]).abs(),
              'base_horizontal_error_m':(base_pos[:,:2]-reference_base_pos[:,:2]).norm(dim=-1),
              'base_orientation_error_rad':orientation_error_squared(q,rq).sqrt()}
    return errors,foot_error
