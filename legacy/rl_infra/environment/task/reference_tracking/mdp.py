# Adapted from zita-ch/supermimic_vibed, commit a1508d42c9d1699a52e8233ab16d08c488441ab9.
# Copyright (c) 2026 ETH Zurich, Chong Zhang. MIT; see third_party/notices/supermimic/LICENSE.vibed.

"""Analytic MDP heads shared by the simulator and the world model (paper Appendix A).

State tuple ``S = (p, R, v, w, q, qd)``: pelvis position, rotation matrix, world linear/angular
velocity of the pelvis link frame, joint positions and velocities.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any

import torch

from .kinematics import G1Kinematics
from .motion import CONTROL_DT, MotionLib
from .rotations import (
    mat_to_6d,
    mat_to_quat,
    quat_to_mat,
    rot_angle_sq,
    yaw_mat,
)

STATE_DIM = 71
OBS_DIM = 29 + 29 + 3 + 3 + 29 + 6
XI_DIM = 33
NUM_J = 29

# Table A.1 sensor noise (uniform half-widths), plus the reference-relative orientation
OBS_NOISE = torch.cat(
    (
        torch.full((29,), 0.01),
        torch.full((29,), 0.5),
        torch.full((3,), 0.2),
        torch.full((3,), 0.05),
        torch.zeros(29),
        torch.full((6,), 0.05),
    )
)
# normalization of the obs before the policy (qd and angular velocity are large)
OBS_SCALE = torch.cat(
    (
        torch.ones(29),
        torch.full((29,), 0.1),
        torch.full((3,), 0.25),
        torch.ones(3),
        torch.ones(29),
        torch.ones(6),
    )
)
MAX_STEP_REWARD = (4 * 1.0 + 2 * 0.5) * CONTROL_DT


@dataclass
class RewardCfg:
    body_pos_std: float = 0.3
    body_ori_std: float = 0.4
    body_linvel_std: float = 1.0
    body_angvel_std: float = 3.14
    root_pos_std: float = 0.3
    root_ori_std: float = 0.4
    w_action_rate: float = -0.1
    w_joint_limit: float = -2.0
    soft_limit_factor: float = 0.9
    term_height: float = 0.25
    term_tilt: float = 0.8


def flatten_state(S) -> torch.Tensor:
    p, R, v, w, q, qd = S
    return torch.cat((p, mat_to_quat(R), v, w, q, qd), -1)


def unflatten_state(x: torch.Tensor):
    n = (x.shape[-1] - 13) // 2
    return (
        x[..., 0:3],
        quat_to_mat(x[..., 3:7]),
        x[..., 7:10],
        x[..., 10:13],
        x[..., 13:13+n],
        x[..., 13+n:],
    )


def invariant_features(S) -> torch.Tensor:
    """Heading- and position-invariant state features: height, tilt (6D), body-frame velocities, joints."""
    p, R, v, w, q, qd = S
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat(
        (
            p[..., 2:3],
            mat_to_6d(H.transpose(-1, -2) @ R),
            (Rt @ v.unsqueeze(-1)).squeeze(-1),
            (Rt @ w.unsqueeze(-1)).squeeze(-1),
            q,
            qd,
        ),
        -1,
    )


INV_DIM = 1 + 6 + 3 + 3 + 29 + 29


@dataclass(frozen=True)
class TaskSettings:
    """Resolved training settings, supplied atomically by the runtime factory.

    MDP without these settings retains the basic reference-task behaviour used
    by analytic tests. Full training requires these settings, including action
    scaling and the backend's initialization/randomization recipes.
    """
    initialization: Any
    randomization: Any
    robot_name: str
    actuation_profile: dict
    action_kind: str
    action_config: Any
    termination_settings: Any
    action_scale: torch.Tensor
    imagination_action_clip: float | None
    noise_distribution: str
    obs_noise: torch.Tensor
    xi_friction_center: float
    xi_friction_half: float
    zest_reward: Any = None
    reward_dt: float | None = None
    reward_actuation: dict | None = None
    max_step_reward: float = MAX_STEP_REWARD


class MDP:
    def __init__(
        self,
        kin: G1Kinematics,
        motion: MotionLib,
        default_q: torch.Tensor,
        cfg: RewardCfg = RewardCfg(),
        *,
        reference_orientation: bool = False,
        settings: TaskSettings | None = None,
    ):
        self.kin, self.motion, self.cfg = kin, motion, cfg
        self.reference_orientation = reference_orientation
        self.num_joints = default_q.numel()
        self.inv_dim = 13 + 2*self.num_joints
        self.xi_dim = self.num_joints + 4
        self.goal_frame_dim = 15 + 2*self.num_joints
        self.critic_feature_dim = self.inv_dim + self.num_joints + motion.body_p.shape[-2]*3 + 9 + self.xi_dim
        self.obs_dim = 3*self.num_joints + 6 + 6*int(reference_orientation)
        self.default_q = default_q
        self.zest_reward = None
        self.max_step_reward = MAX_STEP_REWARD
        self.action_kind = 'default_pose_residual'
        mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
        self.soft_lo, self.soft_hi = (
            mid - half * cfg.soft_limit_factor,
            mid + half * cfg.soft_limit_factor,
        )
        dev = default_q.device
        n = self.num_joints
        self.obs_noise = torch.tensor([.01]*n + [.5]*n + [.2]*3 + [.05]*3 + [0.]*n + [.05]*6, device=dev)[:self.obs_dim]
        self.obs_scale = torch.tensor([1.]*n + [.1]*n + [.25]*3 + [1.]*3 + [1.]*n + [1.]*6, device=dev)[:self.obs_dim]

        if settings is not None:
            if settings.action_scale.shape != default_q.shape:
                raise ValueError('Action scale must match the default joint pose')
            if settings.obs_noise.shape != (self.obs_dim,):
                raise ValueError('Observation noise must match the observation width')
            if settings.zest_reward is not None and (settings.reward_dt is None or settings.reward_actuation is None):
                raise ValueError('Mimic reward requires control dt and actuation settings')
            self.initialization = settings.initialization
            self.randomization = settings.randomization
            self.robot_name = settings.robot_name
            self.actuation_profile = settings.actuation_profile
            self.action_kind = settings.action_kind
            self.action_config = settings.action_config
            self.termination_settings = settings.termination_settings
            self.action_scale = settings.action_scale
            self.imagination_action_clip = settings.imagination_action_clip
            self.noise_distribution = settings.noise_distribution
            self.obs_noise = settings.obs_noise
            self.xi_friction_center = settings.xi_friction_center
            self.xi_friction_half = settings.xi_friction_half
            self.zest_reward = settings.zest_reward
            self.reward_dt = settings.reward_dt
            self.reward_actuation = settings.reward_actuation
            self.max_step_reward = settings.max_step_reward

    # ---------------- observation ----------------
    def obs(self, S, a_prev, xi, f):
        from rl_infra.learning.observation.reference_tracking import observe
        return observe(self, S, a_prev, xi, f)

    def add_noise(self, o: torch.Tensor) -> torch.Tensor:
        # uniform: 零均值、半宽为 obs_noise；gaussian: 零均值、标准差为 obs_noise（对齐 Mimic）。
        if getattr(self, 'noise_distribution', 'uniform') == 'gaussian':
            return o + torch.randn_like(o) * self.obs_noise
        return o + (2 * torch.rand_like(o) - 1) * self.obs_noise

    # ---------------- reward / termination ----------------
    def execute_action(self, raw):
        from rl_infra.learning.action.residual import execute
        return execute(raw,squash=getattr(getattr(self,'action_config',None),'squash','none'),
                       clip=getattr(self,'imagination_action_clip',None))

    def pd_target(self, executed, frame, context=None):
        from rl_infra.learning.action.residual import construct
        baseline=self.motion.q[frame] if self.action_kind == 'reference_residual' else self.default_q
        calibration=0. if context is None else context[...,1:1+self.num_joints]
        return construct(executed,baseline,self.action_scale,calibration=calibration,
                         clip_target_to_limits=getattr(getattr(self,'action_config',None),'clip_target_to_limits',False),
                         lower=self.soft_lo,upper=self.soft_hi)[1]

    def world_action(self, executed_residual, frame, context=None):
        """Normalized PD target with calibration represented separately by context."""
        clip_target=getattr(getattr(self,'action_config',None),'clip_target_to_limits',False)
        if self.action_kind != 'reference_residual' and not clip_target:
            return executed_residual
        if frame is None:
            raise ValueError('Reference-residual world inputs require current frame indices')
        from rl_infra.environment.motion.sampling import offset_frames
        target_frame=offset_frames(frame,[1],self.motion.clip_id,self.motion.clip_start,self.motion.clip_end)[...,0]
        if clip_target and context is None:
            raise ValueError('Projected PD targets require calibration context in world-model inputs')
        calibration=0. if context is None else context[...,1:1+self.num_joints]
        return (self.pd_target(executed_residual,target_frame,context)-self.default_q-calibration)/self.action_scale

    def reward(self, S, f, a, a_prev, terms: bool = False, *, previous_state=None, context=None):
        if self.zest_reward is not None:
            from rl_infra.learning.reward.reference_mimic import evaluate
            return evaluate(self, S, f, a, a_prev, previous_state, context, terms)
        from rl_infra.learning.reward.reference_tracking import evaluate
        return evaluate(self, S, f, a, a_prev, terms)

    def termination_reasons(self, S, f) -> dict:
        """Per-condition failure masks (base_height / base_orientation_tracking / nonfinite).

        Kept separate from :meth:`termination` so the physical backend can expose the
        reason breakdown to termination metrics without changing the boolean contract
        consumed by reward kernels.
        """
        settings=getattr(self,'termination_settings',None)
        if settings is not None and settings.kind == 'height_tilt_v1':
            from types import SimpleNamespace
            from rl_infra.environment.task.termination import failure_reasons
            current=SimpleNamespace(base_pos_w=S[0],base_quat_w=mat_to_quat(S[1]))
            reference=SimpleNamespace(base_pos_w=self.motion.root_p[f],base_quat_w=mat_to_quat(self.motion.root_R[f]))
            return failure_reasons(current,reference,settings)
        from rl_infra.environment.task.termination import height_tilt_errors, height_tilt_failure
        h,t = height_tilt_errors(S[0],S[1][...,2,2],self.motion.root_p[f],self.motion.root_R[f][...,2,2])
        return height_tilt_failure(h,t,self.cfg.term_height,self.cfg.term_tilt)

    def termination(self, S, f) -> torch.Tensor:
        return torch.stack(list(self.termination_reasons(S, f).values())).any(0)

    def soft_termination(self, S, f, tz: float = 0.02, tt: float = 0.04):
        from rl_infra.environment.task.termination import height_tilt_errors, soft_failure
        h,t = height_tilt_errors(S[0],S[1][...,2,2],self.motion.root_p[f],self.motion.root_R[f][...,2,2])
        return soft_failure(h,t,self.cfg.term_height,self.cfg.term_tilt,tz,tt)

    def critic_features(self, S, f, xi) -> torch.Tensor:
        """Critic input: invariant state, goal, sim context, and robot-vs-reference errors."""
        m = self.motion
        p, R, v, w, q, qd = S
        H = yaw_mat(R)
        Ht = H.transpose(-1, -2)
        rp, rR = m.root_p[f], m.root_R[f]
        bp = self.kin.forward(p, R, v, w, q, qd)[0]
        dR = yaw_mat(R @ rR.transpose(-1, -2))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref_bp = anchor.unsqueeze(-2) + (
            (
                dR.unsqueeze(-3)
                @ (m.body_p[f] - rp.unsqueeze(-2)).unsqueeze(-1)
            ).squeeze(-1)
        )
        e_body = (
            (Ht.unsqueeze(-3) @ (ref_bp - bp).unsqueeze(-1))
            .squeeze(-1)
            .flatten(-2)
        )
        e_root = (Ht @ (rp - p).unsqueeze(-1)).squeeze(-1)
        rel = mat_to_6d(R.transpose(-1, -2) @ rR)
        return torch.cat(
            (invariant_features(S), m.q[f] - q, e_body, e_root, rel, xi), -1
        )


CRITIC_EXTRA = 29 + 14 * 3 + 3 + 6 + XI_DIM


def normalize_xi(xi: torch.Tensor, center: float = 0.75, half: float = 0.45) -> torch.Tensor:
    """把 DR 上下文归一化给世界模型；摩擦项的 center/half 由随机化区间决定。"""
    n = xi.shape[-1] - 4
    return torch.cat(
        (
            (xi[..., :1] - center) / half,
            xi[..., 1:1+n] / 0.01,
            xi[..., 1+n:] / 0.05,
        ),
        -1,
    )
