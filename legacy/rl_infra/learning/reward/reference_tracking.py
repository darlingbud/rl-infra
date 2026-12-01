# Copyright (c) 2026 ETH Zurich, Chong Zhang. MIT; see third_party/notices/supermimic/LICENSE.vibed.
"""Shared reference task kernel migrated from HoloMotion; see third_party/notices/supermimic."""
import torch
from rl_infra.environment.task.reference_tracking.rotations import yaw_mat, rot_angle_sq
from rl_infra.environment.task.reference_tracking.motion import CONTROL_DT


def evaluate(task, S, f, a, a_prev, terms: bool = False):
    """Per-step reward (already multiplied by dt) comparing S with reference frame f."""
    c, m = task.cfg, task.motion
    p, R, v, w, q, qd = S
    bp, bR, bv, bw = task.kin.forward(p, R, v, w, q, qd)
    rp, rR = m.root_p[f], m.root_R[f]
    # reference bodies re-anchored to the robot's root (xy + yaw), as in BeyondMimic
    dR = yaw_mat(R @ rR.transpose(-1, -2))
    anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
    ref_bp = anchor.unsqueeze(-2) + (
        (
            dR.unsqueeze(-3)
            @ (m.body_p[f] - rp.unsqueeze(-2)).unsqueeze(-1)
        ).squeeze(-1)
    )
    ref_bR = dR.unsqueeze(-3) @ m.body_R[f]
    e_pos = ((ref_bp - bp) ** 2).sum(-1).mean(-1)
    e_ori = rot_angle_sq(ref_bR, bR).mean(-1)
    e_lv = ((m.body_v[f] - bv) ** 2).sum(-1).mean(-1)
    e_av = ((m.body_w[f] - bw) ** 2).sum(-1).mean(-1)
    e_rp = ((rp - p) ** 2).sum(-1)
    e_ro = rot_angle_sq(rR, R)
    r_track = (
        torch.exp(-e_pos / c.body_pos_std**2)
        + torch.exp(-e_ori / c.body_ori_std**2)
        + torch.exp(-e_lv / c.body_linvel_std**2)
        + torch.exp(-e_av / c.body_angvel_std**2)
        + 0.5 * torch.exp(-e_rp / c.root_pos_std**2)
        + 0.5 * torch.exp(-e_ro / c.root_ori_std**2)
    )
    r_rate = ((a - a_prev) ** 2).sum(-1)
    r_lim = (
        torch.relu(q - task.soft_hi) + torch.relu(task.soft_lo - q)
    ).sum(-1)
    r = (
        r_track + c.w_action_rate * r_rate + c.w_joint_limit * r_lim
    ) * CONTROL_DT
    if terms:
        return r, {
            "track": r_track * CONTROL_DT,
            "e_body_pos": e_pos,
            "e_body_ori": e_ori,
            "e_root_pos": e_rp,
            "action_rate": r_rate,
            "joint_limit": r_lim,
        }
    return r
