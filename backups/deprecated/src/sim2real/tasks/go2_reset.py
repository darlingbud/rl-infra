# Archived: retired grouped/initialization DR contract.
"""Go2 reset IK migrated from legacy mimic commands; no legacy imports."""
import torch

def _go2_leg_foot_position_and_jacobian(
    joint_pos: torch.Tensor, side_sign: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Go2 foot position and 3x3 Jacobian relative to the hip pivot."""
    hip, thigh, calf = joint_pos.unbind(dim=-1)
    link = 0.213
    lateral = side_sign * 0.0955
    sin_h, cos_h = torch.sin(hip), torch.cos(hip)
    sin_t, cos_t = torch.sin(thigh), torch.cos(thigh)
    sin_tc, cos_tc = torch.sin(thigh + calf), torch.cos(thigh + calf)
    x = -link * (sin_t + sin_tc)
    z_planar = -link * (cos_t + cos_tc)
    y = cos_h * lateral - sin_h * z_planar
    z = sin_h * lateral + cos_h * z_planar
    position = torch.stack((x, y, z), dim=-1)
    dx_dt = -link * (cos_t + cos_tc)
    dx_dc = -link * cos_tc
    dzp_dt = link * (sin_t + sin_tc)
    dzp_dc = link * sin_tc
    zeros = torch.zeros_like(hip)
    jacobian = torch.stack(
        (
            torch.stack((zeros, dx_dt, dx_dc), dim=-1),
            torch.stack((-sin_h * lateral - cos_h * z_planar, -sin_h * dzp_dt, -sin_h * dzp_dc), dim=-1),
            torch.stack((cos_h * lateral - sin_h * z_planar, cos_h * dzp_dt, cos_h * dzp_dc), dim=-1),
        ),
        dim=-2,
    )
    return position, jacobian


def _apply_go2_foot_position_offsets(
    joint_pos: torch.Tensor,
    leg_joint_indices: torch.Tensor,
    offsets_xyz: torch.Tensor,
    iterations: int = 4,
) -> torch.Tensor:
    """Apply independent 3-D foot offsets through damped least-squares IK."""
    result = joint_pos.clone()
    damping = 1.0e-4 * torch.eye(3, device=result.device, dtype=result.dtype)
    for leg_index, side_sign in enumerate((1.0, -1.0, 1.0, -1.0)):
        indices = leg_joint_indices[leg_index]
        initial_q = result[:, indices].clone()
        initial_foot, _ = _go2_leg_foot_position_and_jacobian(initial_q, side_sign)
        target_foot = initial_foot + offsets_xyz[:, leg_index]
        q_leg = initial_q
        for _ in range(iterations):
            current_foot, jacobian = _go2_leg_foot_position_and_jacobian(q_leg, side_sign)
            error = target_foot - current_foot
            normal = jacobian @ jacobian.transpose(-1, -2) + damping
            delta = jacobian.transpose(-1, -2) @ torch.linalg.solve(normal, error.unsqueeze(-1))
            q_leg = q_leg + delta.squeeze(-1).clamp(-0.06, 0.06)
        result[:, indices] = q_leg
    return result


def feet(q, indices):
    origins = q.new_tensor(((.1934,.0465,0.),(.1934,-.0465,0.),
                            (-.1934,.0465,0.),(-.1934,-.0465,0.)))
    return torch.stack([_go2_leg_foot_position_and_jacobian(q[:,ids],sign)[0]+origins[i]
                        for i,(ids,sign) in enumerate(zip(indices,(1.,-1.,1.,-1.)))],dim=1)


def sample_initial_state(position, quaternion, q, joint_names, config, safety, lower, upper, valid):
    """Legacy base/foot IK proposals, with the new reset rejection safety gate.

    No clipping/lifting: unreachable, joint-limit or collision failures retain
    the already validated input reset pose. Reference arrays are never changed.
    """
    from sim2real.mdp.zest import rotate, conjugate, multiply
    from sim2real.tasks.domain_randomization import sample
    ids = [[joint_names.index(f'{leg}_{part}_joint') for part in ('hip','thigh','calf')]
           for leg in ('FL','FR','RL','RR')]
    reference_feet = feet(q,ids)
    world_feet = position[:,None,:]+rotate(quaternion[:,None,:].expand(-1,4,-1),reference_feet)
    result_p, result_r, result_q = position.clone(),quaternion.clone(),q.clone()
    pending = torch.ones(len(q),device=q.device,dtype=torch.bool)
    strength = config.initial_state_level
    for _ in range(safety.max_attempts):
        if not pending.any():
            break
        delta = torch.stack([sample(config.reset_pose.get(axis,[0.,0.]),strength,(len(q),),q.device)
                             for axis in ('x','y','z','roll','pitch','yaw')],dim=1)
        p = position+delta[:,:3]
        r = quaternion.clone()
        # Rz(yaw) Ry(pitch) Rx(roll), applied in world frame as in legacy.
        for i in range(3):
            dq = torch.zeros_like(r)
            dq[:,0] = (delta[:,3+i]/2).cos()
            dq[:,i+1] = (delta[:,3+i]/2).sin()
            r = multiply(dq,r)
        offset = torch.zeros_like(reference_feet)
        for i,axis in enumerate(('x','y')):
            offset[:,:,i] = sample(config.reset_foot_position.get(axis,[0.,0.]),strength,(len(q),4),q.device)
        target_w = world_feet+rotate(quaternion[:,None,:].expand(-1,4,-1),offset)
        target_b = rotate(conjugate(r)[:,None,:].expand(-1,4,-1),target_w-p[:,None,:])
        proposal = _apply_go2_foot_position_offsets(q,ids,target_b-reference_feet)
        reachable = (feet(proposal,ids)-target_b).norm(dim=-1).amax(-1) < .002
        accepted = pending & reachable & ((proposal >= lower) & (proposal <= upper)).all(-1) & valid(p,r,proposal)
        result_p[accepted],result_r[accepted],result_q[accepted] = p[accepted],r[accepted],proposal[accepted]
        pending &= ~accepted
    return result_p,result_r,result_q,pending
