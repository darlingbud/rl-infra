# Adapted from zita-ch/supermimic_vibed, commit a1508d42c9d1699a52e8233ab16d08c488441ab9.
# Copyright (c) 2026 ETH Zurich, Chong Zhang. MIT; see third_party/notices/supermimic/LICENSE.vibed.

"""Source G1 reference math, CSV resampling and complete HDF5 clips."""

from __future__ import annotations
import glob
import os

import numpy as np
import torch

from .kinematics import G1Kinematics
from .rotations import mat_to_6d, quat_slerp, quat_to_mat, so3_log, yaw_mat

CONTROL_DT = 0.02
BIN_FRAMES = 50  # 1 s bins for return-based reset sampling


class MotionLib:
    def __init__(
        self,
        files: list[str],
        kin: G1Kinematics,
        device: str,
        src_fps: float = 30.0,
    ):
        self.device = device
        self.names = [os.path.splitext(os.path.basename(f))[0] for f in files]
        ps, qs, js = [], [], []
        lens = []
        for f in files:
            raw = torch.tensor(
                np.loadtxt(f, delimiter=","), dtype=torch.float32
            )
            p, q_xyzw, j = raw[:, :3], raw[:, 3:7], raw[:, 7:36]
            quat = torch.cat((q_xyzw[:, 3:4], q_xyzw[:, :3]), -1)
            # resample to 50 Hz
            T_src = raw.shape[0]
            dur = (T_src - 1) / src_fps
            n = int(np.floor(dur / CONTROL_DT)) + 1
            t = torch.arange(n, dtype=torch.float32) * CONTROL_DT * src_fps
            i0 = torch.clamp(t.floor().long(), max=T_src - 2)
            a = (t - i0.float()).clamp(0, 1)
            p = p[i0] * (1 - a[:, None]) + p[i0 + 1] * a[:, None]
            j = j[i0] * (1 - a[:, None]) + j[i0 + 1] * a[:, None]
            quat = quat_slerp(quat[i0], quat[i0 + 1], a)
            ps.append(p), qs.append(quat), js.append(j)
            lens.append(n)
        self._initialize(ps, qs, js, lens, kin, device)

    @classmethod
    def from_hdf5(cls, manifest, kin, device, *, minimum_frames,
                  normalize_initial_xy, normalize_initial_yaw, bin_frames=BIN_FRAMES, goal_joint_velocity_scale=.1):
        from rl_infra.environment.motion.reference_hdf5 import read_manifest, read_complete_clips
        from .robot import G1_JOINT_NAMES
        metadata = read_manifest(manifest, joint_names=G1_JOINT_NAMES, minimum_frames=minimum_frames)
        names, ps, qs, js, lengths = [], [], [], [], []
        for name, p, quat, joints in read_complete_clips(metadata,
                normalize_initial_xy=normalize_initial_xy,
                normalize_initial_yaw=normalize_initial_yaw):
            names.append(name)
            ps.append(p)
            qs.append(quat)
            js.append(joints)
            lengths.append(len(p))
        result = cls.__new__(cls)
        result.device, result.names = device, names
        result._initialize(ps, qs, js, lengths, kin, device,bin_frames=bin_frames,goal_joint_velocity_scale=goal_joint_velocity_scale)
        return result

    @classmethod
    def from_board(cls, manifest, kin, device, *, minimum_frames,
                   normalize_initial_xy, normalize_initial_yaw, bin_frames=BIN_FRAMES, goal_joint_velocity_scale=.1):
        from rl_infra.environment.motion.reference_board import read_board_arrays
        from .rotations import mat_to_quat
        names, ps, qs, js, lens, velocities = [], [], [], [], [], []
        for name, a in read_board_arrays(manifest, joint_names=kin.joint_names, minimum_frames=minimum_frames):
            p, quat = a['body_pos_w'][:,0].clone(), a['body_quat_w'][:,0]
            v, w = a['body_lin_vel_w'][:,0], a['body_ang_vel_w'][:,0]
            if normalize_initial_xy:
                p[:,:2] -= p[0,:2].clone()
            if normalize_initial_yaw:
                Ht = yaw_mat(quat_to_mat(quat[:1])).transpose(-1,-2)
                p = (Ht @ p.unsqueeze(-1)).squeeze(-1)
                quat = mat_to_quat(Ht @ quat_to_mat(quat))
                v = (Ht @ v.unsqueeze(-1)).squeeze(-1)
                w = (Ht @ w.unsqueeze(-1)).squeeze(-1)
            names.append(name); ps.append(p); qs.append(quat); js.append(a['joint_pos']); lens.append(len(p))
            velocities.append((v,w,a['joint_vel']))
        result = cls.__new__(cls)
        result.device, result.names = device, names
        result._initialize(ps, qs, js, lens, kin, device, velocities=velocities,bin_frames=bin_frames,goal_joint_velocity_scale=goal_joint_velocity_scale)
        return result

    def _initialize(self, ps, qs, js, lens, kin, device, velocities=None, *, bin_frames=BIN_FRAMES, goal_joint_velocity_scale=.1):
        self.bin_frames = bin_frames
        self.goal_joint_velocity_scale = goal_joint_velocity_scale
        if not lens or not (len(ps) == len(qs) == len(js) == len(lens)) or any(n < 2 for n in lens):
            raise ValueError('Motion library requires complete clips of at least two frames')
        from rl_infra.environment.motion.contract import TrajectoryContract
        self.contract = TrajectoryContract(1/CONTROL_DT,tuple(kin.joint_names),
                                          tuple([kin.body_names[i] for i in kin.tracked_idx]),[kin.body_names[i] for i in kin.tracked_idx][0])
        self.clip_len = torch.tensor(lens, device=device)
        self.clip_start = torch.cumsum(
            torch.cat(
                (
                    torch.zeros(1, dtype=torch.long),
                    torch.tensor(lens[:-1], dtype=torch.long),
                )
            ),
            0,
        ).to(device)  # dtype: one clip gives an empty (float) tensor
        self.clip_end = (
            self.clip_start + self.clip_len - 1
        )  # last valid frame (inclusive)
        self.num_frames = int(sum(lens))
        self.clip_id = torch.cat(
            [torch.full((n,), i, dtype=torch.long) for i, n in enumerate(lens)]
        ).to(device)

        root_p, root_R, root_v, root_w, jq, jqd = [], [], [], [], [], []
        for clip_i, (p, quat, j) in enumerate(zip(ps, qs, js, strict=False)):
            R = quat_to_mat(quat)
            v = _gradient(p, CONTROL_DT)
            qd = _gradient(j, CONTROL_DT)
            # angular velocity (world) by central differences of rotations
            w = torch.zeros_like(p)
            w[1:-1] = so3_log(R[2:] @ R[:-2].transpose(-1, -2)) / (
                2 * CONTROL_DT
            )
            w[0] = so3_log(R[1] @ R[0].T) / CONTROL_DT
            w[-1] = so3_log(R[-1] @ R[-2].T) / CONTROL_DT
            if velocities is not None:
                v, w, qd = velocities[clip_i]
            (
                root_p.append(p),
                root_R.append(R),
                root_v.append(v),
                root_w.append(w),
                jq.append(j),
                jqd.append(qd),
            )
        cat = lambda xs: torch.cat(xs).to(device)  # noqa: E731
        self.root_p, self.root_R, self.root_v, self.root_w = (
            cat(root_p),
            cat(root_R),
            cat(root_v),
            cat(root_w),
        )
        self.q, self.qd = cat(jq), cat(jqd)
        with torch.no_grad():
            bp, bR, bv, bw = [], [], [], []
            for s in range(0, self.num_frames, 65536):
                e = min(s + 65536, self.num_frames)
                out = kin.forward(
                    self.root_p[s:e],
                    self.root_R[s:e],
                    self.root_v[s:e],
                    self.root_w[s:e],
                    self.q[s:e],
                    self.qd[s:e],
                )
                (
                    bp.append(out[0]),
                    bR.append(out[1]),
                    bv.append(out[2]),
                    bw.append(out[3]),
                )
            self.body_p, self.body_R, self.body_v, self.body_w = (
                torch.cat(bp),
                torch.cat(bR),
                torch.cat(bv),
                torch.cat(bw),
            )
        # per-frame static goal parts: q, qd, root velocities in the root frame
        Rt = self.root_R.transpose(-1, -2)
        self.root_v_local = (Rt @ self.root_v.unsqueeze(-1)).squeeze(-1)
        self.root_w_local = (Rt @ self.root_w.unsqueeze(-1)).squeeze(-1)
        self.root_gz = self.root_R[
            :, 2, 2
        ]  # -(projected gravity z) of the reference root: g_b = R^T (0,0,-1)
        # 1 s bins
        bin_clip, bin_start = [], []
        for c in range(len(lens)):
            # Reset starts require a real following transition. A final frame
            # exactly on a bin boundary must not create an empty extra bin.
            nb = int(np.ceil((lens[c] - 1) / self.bin_frames))
            for b in range(nb):
                bin_clip.append(c)
                bin_start.append(int(self.clip_start[c]) + b * self.bin_frames)
        self.bin_clip = torch.tensor(bin_clip, device=device)
        self.bin_start = torch.tensor(bin_start, device=device)
        self.num_bins = len(bin_start)
        self.frame_bin = torch.zeros(
            self.num_frames, dtype=torch.long, device=device
        )
        for b in range(self.num_bins):
            c = bin_clip[b]
            s = bin_start[b]
            e = min(s + self.bin_frames, int(self.clip_end[c]) + 1)
            self.frame_bin[s:e] = b
        for c in range(len(lens)):
            self.frame_bin[self.clip_end[c]] = self.frame_bin[
                self.clip_end[c] - 1
            ]

    @staticmethod
    def from_dir(path: str, kin: G1Kinematics, device: str) -> MotionLib:
        files = sorted(glob.glob(os.path.join(path, "*.csv")))
        return MotionLib(files, kin, device)

    def future_frames(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """Frames f+1..f+K clamped to the clip's last frame, shape (B, K)."""
        from rl_infra.environment.motion.sampling import offset_frames
        return offset_frames(f,torch.arange(1,K+1,device=f.device),self.clip_id,self.clip_start,self.clip_end)

    def goal(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """Goal features from the reference only: K future frames relative to the current reference frame."""
        fut = self.future_frames(f, K)  # (B,K)
        H = yaw_mat(self.root_R[f])  # (B,3,3)
        Ht = H.transpose(-1, -2).unsqueeze(1)
        dp = (
            Ht @ (self.root_p[fut] - self.root_p[f].unsqueeze(1)).unsqueeze(-1)
        ).squeeze(-1)
        rot = mat_to_6d(Ht @ self.root_R[fut])
        feats = torch.cat(
            (
                dp,
                rot,
                self.root_v_local[fut],
                self.root_w_local[fut],
                self.q[fut],
                self.qd[fut] * self.goal_joint_velocity_scale,
            ),
            -1,
        )  # (B,K,73)
        return feats.reshape(f.shape[0], -1)

    def sample(self,times,clip_ids,*,boundary='clamp'):
        """Public continuous-time snapshot, in the same coordinates as Board/PPO."""
        from rl_infra.environment.motion.sampling import sample_trajectory
        from .rotations import mat_to_quat
        arrays=dict(joint_pos=self.q,joint_vel=self.qd,body_pos_w=self.body_p,
                    body_quat_w=mat_to_quat(self.body_R),body_lin_vel_w=self.body_v,body_ang_vel_w=self.body_w)
        return sample_trajectory(arrays,times,clip_ids,self.clip_start,self.clip_len,CONTROL_DT,boundary=boundary)

    def ref_state(self, f: torch.Tensor):
        return (
            self.root_p[f],
            self.root_R[f],
            self.root_v[f],
            self.root_w[f],
            self.q[f],
            self.qd[f],
        )


def _gradient(x: torch.Tensor, dt: float) -> torch.Tensor:
    g = torch.zeros_like(x)
    g[1:-1] = (x[2:] - x[:-2]) / (2 * dt)
    g[0] = (x[1] - x[0]) / dt
    g[-1] = (x[-1] - x[-2]) / dt
    return g
