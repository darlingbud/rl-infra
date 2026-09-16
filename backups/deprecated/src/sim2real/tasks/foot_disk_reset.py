# Archived: retired grouped/initialization DR contract.
"""Independent world-XY disk reset offsets, with batched Go2 IK, no collision test."""
import math
import torch

from sim2real.mdp.zest import conjugate, rotate
from sim2real.tasks.go2_reset import _go2_leg_foot_position_and_jacobian as leg_fk


def sample_foot_disk(q, quaternion, joint_names, lower, upper, radius):
    """Keep base and world foot Z fixed. Unreachable/limit-invalid legs fall back.

    Targets are uniform in disk area, independently per leg. All four legs and
    environments share 12 fixed batched IK iterations, no rejection retries or
    host-side per-collision loops. Input tensors are never modified.
    """
    ids = torch.tensor([[joint_names.index(f'{leg}_{part}_joint')
                         for part in ('hip','thigh','calf')]
                        for leg in ('FL','FR','RL','RR')],device=q.device)
    initial = q[:,ids]
    side = q.new_tensor([1.,-1.,1.,-1.])
    start, _ = leg_fk(initial,side)
    radial = torch.rand_like(start[...,0]).sqrt()*radius
    angle = torch.rand_like(radial)*(2*math.pi)
    requested = torch.stack((radial*angle.cos(),radial*angle.sin(),torch.zeros_like(radial)),-1)
    quat = quaternion[:,None,:].expand(-1,4,-1)
    target = start+rotate(conjugate(quat),requested)
    candidate = initial.clone()
    eye = torch.eye(3,device=q.device,dtype=q.dtype)*1.e-5
    for _ in range(12):
        pos, jac = leg_fk(candidate,side)
        delta = jac.transpose(-1,-2) @ torch.linalg.solve(
            jac @ jac.transpose(-1,-2)+eye,(target-pos).unsqueeze(-1))
        candidate = candidate+delta.squeeze(-1).clamp(-.12,.12)
    actual = rotate(quat,leg_fk(candidate,side)[0]-start)
    accepted = ((actual-requested).norm(dim=-1) <= 1.e-4)
    accepted &= actual[...,:2].norm(dim=-1) <= radius+1.e-7
    accepted &= torch.isfinite(candidate).all(-1)
    accepted &= ((candidate >= lower[ids]) & (candidate <= upper[ids])).all(-1)
    result = q.clone()
    result[:,ids] = torch.where(accepted[...,None],candidate,initial)
    actual = torch.where(accepted[...,None],actual,torch.zeros_like(actual))
    return result, ~accepted, actual
