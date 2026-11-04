# Copyright (c) 2024-2026 Horizon Robotics. Apache-2.0.
# Adapted from HoloMotion f52dd81; see third_party/notices/supermimic/LICENSE.HoloMotion.

"""Batched MuJoCo Warp physics for the reference-method experiment.

Each world has its own articulation, infinite floor, friction and torso COM.
The backend records physical next states before reset and executes direct PD
setpoints without the v1 controller's additional delay or randomization.
"""

import mujoco
import mujoco_warp as mjw
import torch
import warp as wp

from rl_infra.environment.task.reference_tracking.mdp import MAX_STEP_REWARD, flatten_state
from rl_infra.environment.task.reference_tracking.robot import G1_JOINT_NAMES, action_scale, default_joint_pos_list
from rl_infra.environment.task.reference_tracking.rotations import mat_to_quat, quat_to_mat, so3_exp


class WarpTrackingBackend:
    def __init__(
        self,
        model,
        motion,
        mdp,
        num_envs,
        *,
        device="cuda:0",
        gamma=0.99,
        evaluation=False,
        max_episode_steps=500,
        nconmax=128,
        njmax=768,
        capture_graph=True,
        control_substeps=4,
        execution_clip=20.,
    ):
        if num_envs < 1 or max_episode_steps < 1 or not 0 <= gamma < 1:
            raise ValueError("Invalid physical rollout dimensions")
        self.control_substeps, self.execution_clip = control_substeps, execution_clip
        self.cpu_model, self.motion, self.mdp = model, motion, mdp
        self.initialization, self.randomization = mdp.initialization, mdp.randomization
        self.N, self.device, self.gamma = num_envs, device, gamma
        self.eval_mode = evaluation
        self.max_episode_steps = 10**9 if evaluation else max_episode_steps
        self.reset_noise = not evaluation and self.randomization.enabled
        wp.init()
        self.stream = wp.stream_from_torch(torch.cuda.current_stream(device))
        from rl_infra.environment.task.reference_tracking.robot import reference_robot
        self.robot_name = getattr(mdp, 'robot_name', 'g1_29dof_reference')
        profile = getattr(mdp, 'actuation_profile', None) or reference_robot(self.robot_name)
        self.actuation_profile = profile
        from rl_infra.backends.mujoco.joint_mapping import JointMapping
        self.mapping = JointMapping.from_model(model, profile['joint_names'])
        if self.mapping.base_qpos != 0 or self.mapping.base_qvel != 0:
            raise ValueError('Warp collector requires the free base at the first generalized coordinates')
        indices = self.mapping.torch_indices(device)
        self.qi, self.vi, self.ai = (indices[k] for k in ('qpos_indices','qvel_indices','actuator_ids'))
        self.num_joints = len(profile['joint_names'])
        n = self.num_joints
        self.default_q = torch.tensor(profile['default_q'], device=device)
        self.alpha = torch.tensor(
            profile["action_scale"], device=device
        )
        self._torso_id = model.body(profile["com_body"]).id
        self._ground_id = model.geom("floor").id
        with wp.ScopedDevice(device), wp.ScopedStream(self.stream):
            self.model = mjw.put_model(
                model,
                batch_sizes={"geom_friction": num_envs, "body_ipos": num_envs},
            )
            self.model.opt.warn_overflow = 0
            initial = mujoco.MjData(model)
            initial.qpos[:3] = [0, 0, 1.0]
            initial.qpos[list(self.mapping.qpos_indices)] = self.default_q.cpu().numpy()
            mujoco.mj_forward(model, initial)
            self.data = mjw.put_data(
                model, initial, nworld=num_envs, nconmax=nconmax, njmax=njmax
            )
        self.qpos, self.qvel, self.ctrl = (
            wp.to_torch(value)
            for value in (self.data.qpos, self.data.qvel, self.data.ctrl)
        )
        self._friction = wp.to_torch(self.model.geom_friction)
        self._com = wp.to_torch(self.model.body_ipos)
        self._nominal_com = self._com[:, self._torso_id].clone()
        self.xi = torch.zeros(num_envs, n+4, device=device)
        if not evaluation and self.randomization.enabled:
            self.xi[:, n+1:] = (2*torch.rand(num_envs,3,device=device)-1)*torch.tensor(self.randomization.com_half_m,device=device)
        self._com[:, self._torso_id] = self._nominal_com + self.xi[:, n+1:]
        self.f = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.ep_step = torch.zeros_like(self.f)
        self.a_prev = torch.zeros(num_envs, n, device=device)
        self.start_bin = torch.zeros_like(self.f)
        self.ep_disc_ret = torch.zeros(num_envs, device=device)
        self.ep_ret = torch.zeros_like(self.ep_disc_ret)
        self.max_step_reward = getattr(mdp, 'max_step_reward', MAX_STEP_REWARD)
        self.G_max = self.max_step_reward / (1 - gamma)
        self.bin_G = torch.zeros(motion.num_bins, device=device)
        self.bin_w_avg = torch.full_like(self.bin_G, 1 / motion.num_bins)
        self.done_eval = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.failed_eval = torch.zeros_like(self.done_eval)
        self._overflow_seen = torch.zeros(
            num_envs, dtype=torch.int32, device=device
        )
        # MuJoCo Warp also stores ordinary bounded solver-iteration statuses in
        # its overflow bitset. These are distinct from truncated contact or
        # constraint buffers. Retain both; reject only capacity/invalid states.
        solver_limits = (
            mjw.OverflowType.ITERATIONS | mjw.OverflowType.LS_ITERATIONS
        )
        self.capacity_mask = int(mjw.OverflowType.ALL & ~solver_limits)
        self.graph = None
        self.reset(torch.arange(num_envs, device=device))
        # Eager compilation precedes graph capture. These preparation steps are
        # excluded from the physical training transition counter.
        with wp.ScopedDevice(device), wp.ScopedStream(self.stream):
            self._advance()
            if capture_graph:
                # Warp cannot begin capture on Torch's legacy default stream.
                # Capture on a registered Warp stream, then replay on the
                # caller's stream. Keep Torch bookkeeping in the same capture.
                torch.cuda.synchronize(device)
                self.capture_stream = wp.Stream(device)
                with (
                    torch.cuda.stream(wp.stream_to_torch(self.capture_stream)),
                    wp.ScopedStream(self.capture_stream),
                ):
                    with wp.ScopedCapture(
                        stream=self.capture_stream
                    ) as capture:
                        self._advance()
                self.graph = capture.graph
        self.reset(torch.arange(num_envs, device=device))
        self._overflow_seen.zero_()

    def _advance(self):
        for _ in range(self.control_substeps):
            mjw.step(self.model, self.data)
            self._overflow_seen.bitwise_or_(wp.to_torch(self.data.overflow))

    def state(self):
        p, quat = self.qpos[:, :3].clone(), self.qpos[:, 3:7].clone()
        rotation = quat_to_mat(quat)
        # MuJoCo's free-joint angular generalized velocity is body-local.
        angular = (rotation @ self.qvel[:, 3:6].unsqueeze(-1)).squeeze(-1)
        return (
            p,
            rotation,
            self.qvel[:, :3].clone(),
            angular,
            self.qpos[:, self.qi].clone(),
            self.qvel[:, self.vi].clone(),
        )

    def sample_frames(self, n):
        from rl_infra.environment.task.reference_reset import sample_frames
        return sample_frames(self.motion,n,self.bin_G,self.bin_w_avg,self.G_max,self.initialization)

    def reset(self, ids, frames=None):
        if not len(ids):
            return
        if frames is None:
            frames, bins = self.sample_frames(len(ids))
        else:
            bins = self.motion.frame_bin[frames]
        p, rotation, v, w, q, qd = (
            value.clone() for value in self.motion.ref_state(frames)
        )
        if self.reset_noise:

            def uniform(half):
                return (
                    2 * torch.rand(len(ids), len(half), device=self.device) - 1
                ) * torch.tensor(half, device=self.device)

            p += uniform(self.initialization.position_half_m)
            rotation = so3_exp(uniform(self.initialization.rotation_half_rad)) @ rotation
            v += uniform(self.initialization.linear_velocity_half_m_s)
            w += uniform(self.initialization.angular_velocity_half_rad_s)
            q += uniform([self.initialization.joint_position_half_rad] * self.num_joints)
        q = q.clamp(self.mdp.kin.q_lo, self.mdp.kin.q_hi)
        mask = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        mask[ids] = True
        with wp.ScopedDevice(self.device), wp.ScopedStream(self.stream):
            mjw.reset_data(self.model, self.data, wp.from_torch(mask))
        self.qpos[ids, :7] = torch.cat((p, mat_to_quat(rotation)), -1)
        self.qpos[ids[:,None], self.qi] = q
        self.qvel[ids, :6] = torch.cat(
            (
                v,
                (rotation.transpose(-1, -2) @ w.unsqueeze(-1)).squeeze(-1),
            ),
            -1,
        )
        self.qvel[ids[:,None], self.vi] = qd
        self.ctrl[ids[:,None], self.ai] = q
        self.f[ids], self.ep_step[ids], self.a_prev[ids] = frames, 0, 0.0
        self.start_bin[ids] = bins
        self.ep_disc_ret[ids], self.ep_ret[ids] = 0.0, 0.0
        if self.eval_mode or not self.randomization.enabled:
            self.xi[ids, :1+self.num_joints] = 0.0
            self.xi[ids, 0] = 1.0
        else:
            self.xi[ids, 0] = torch.empty(
                len(ids), device=self.device
            ).uniform_(*self.randomization.robot_friction)
            self.xi[ids, 1:1+self.num_joints] = torch.empty(
                len(ids), self.num_joints, device=self.device
            ).uniform_(*self.randomization.calibration_offset_rad)
        self._friction[ids, :, 0] = self.xi[ids, :1]
        self._friction[ids, self._ground_id, 0] = (
            1.0 if self.eval_mode or not self.randomization.enabled else self.randomization.ground_friction
        )

    @torch.no_grad()
    def step(self, action):
        if self.eval_mode:
            # Worlds are independent. Completed trials contribute no further
            # metrics and stay at a neutral, finite preparation state.
            ids = self.done_eval.nonzero().flatten()
            self.qpos[ids, :3] = torch.tensor(
                [0.0, 0.0, 1.0], device=self.device
            )
            self.qpos[ids, 3:7] = torch.tensor(
                [1.0, 0.0, 0.0, 0.0], device=self.device
            )
            self.qpos[ids[:,None], self.qi] = self.default_q
            self.qvel[ids] = 0.0
            action = torch.where(self.done_eval[:, None], 0.0, action)
        state, frame = self.state(), self.f.clone()
        previous, context, step = (
            self.a_prev.clone(),
            self.xi.clone(),
            self.ep_step.clone(),
        )
        from rl_infra.learning.action.reference_tracking import transform
        raw_action = action.clone()
        reference_q = None
        if getattr(self.mdp, 'action_kind', None) == 'reference_pose_scaled_residual':
            target_frame = torch.minimum(frame+1, self.motion.clip_end[self.motion.clip_id[frame]])
            reference_q = self.motion.q[target_frame]
        action, target = transform(raw_action, context, execution_clip=self.execution_clip,
                                   robot_name=self.robot_name, profile=self.actuation_profile, reference_q=reference_q,
                                   squash=getattr(getattr(self.mdp,'action_config',None),'squash','none'),
                                   clip_target_to_limits=getattr(getattr(self.mdp,'action_config',None),'clip_target_to_limits',False),
                                   lower=self.mdp.soft_lo,upper=self.mdp.soft_hi)
        self.ctrl[:, self.ai] = target
        with wp.ScopedDevice(self.device), wp.ScopedStream(self.stream):
            if self.graph is None:
                self._advance()
            else:
                wp.capture_launch(self.graph, stream=self.stream)
        if (self._overflow_seen & self.capacity_mask).any():
            error = RuntimeError(
                f"MuJoCo Warp status bitmask {self._overflow_seen.tolist()}; rollout stopped for diagnosis"
            )
            error.physics_diagnostic = dict(
                status_bits=self._overflow_seen.clone(),
                qpos=self.qpos.clone(),
                qvel=self.qvel.clone(),
                action=action.clone(),
                context=context,
                active_constraints=wp.to_torch(self.data.nefc).clone(),
                contacts=wp.to_torch(self.data.nacon).clone(),
            )
            raise error
        next_state = self.state()
        if not all(torch.isfinite(value).all() for value in next_state):
            raise FloatingPointError(
                "Invalid physical state; rollout rejected"
            )
        # Finished evaluation worlds are kept at their last reference frame.
        next_frame = torch.minimum(
            frame + 1, self.motion.clip_end[self.motion.clip_id[frame]]
        )
        reward_context = {} if getattr(self.mdp, 'zest_reward', None) is None else dict(previous_state=state, context=context)
        reward, terms = self.mdp.reward(
            next_state, next_frame, action, previous, terms=True, **reward_context
        )
        terminated = self.mdp.termination(next_state, next_frame)
        clip_end = next_frame >= self.motion.clip_end[self.motion.clip_id[frame]]
        truncated = step + 1 >= self.max_episode_steps
        timeout = clip_end | truncated
        done = terminated | timeout
        out = dict(
            s=flatten_state(state),
            a=action.clone(),
            raw_action=raw_action, executed_action=action.clone(), pd_target=target.clone(),
            terminated=terminated, truncated=truncated, clip_end=clip_end,
            reset=torch.zeros_like(done) if self.eval_mode else done,
            a_prev=previous,
            xi=context,
            f=frame,
            s1=flatten_state(next_state),
            next_state=flatten_state(next_state),
            r=reward,
            term=terminated,
            done=done,
            ep_step=step,
            terms=terms,
        )
        self.ep_disc_ret += self.gamma ** step.float() * reward
        self.ep_ret += reward
        self.f, self.ep_step, self.a_prev = (
            next_frame,
            step + 1,
            action.clone(),
        )
        if self.eval_mode:
            self.failed_eval |= terminated & ~self.done_eval
            self.done_eval |= done
            return out
        ids = done.nonzero().flatten()
        if len(ids):
            length = self.ep_step[ids].float()
            bootstrap = torch.where(
                terminated[ids],
                0.0,
                self.gamma**length
                * self.ep_ret[ids]
                / length
                / (1 - self.gamma),
            )
            returns = self.ep_disc_ret[ids] + bootstrap
            bins = self.start_bin[ids]
            # Parallel episodes can update the same bin. Aggregate first so
            # duplicate scatter writes cannot silently discard other returns.
            totals, counts = (
                torch.zeros_like(self.bin_G),
                torch.zeros_like(self.bin_G),
            )
            totals.scatter_add_(0, bins, returns)
            counts.scatter_add_(0, bins, torch.ones_like(returns))
            used = counts > 0
            self.bin_G[used] = (
                (1-self.initialization.return_ema_alpha) * self.bin_G[used] + self.initialization.return_ema_alpha * totals[used] / counts[used]
            )
            out["ep_len"], out["ep_ret_norm"] = (
                length,
                self.ep_ret[ids] / (length * self.max_step_reward),
            )
            self.reset(ids)
        return out

    def status_summary(self, *, include_world_bits=True):
        result = dict(
            capacity_overflow_worlds_seen=int(
                ((self._overflow_seen & self.capacity_mask) != 0).sum()
            ),
            solver_limit_worlds_seen=int(
                ((self._overflow_seen & ~self.capacity_mask) != 0).sum()
            ),
        )
        if include_world_bits:
            result.update(
                physics_status_bits=self._overflow_seen.tolist(),
                capacity_overflow_bits=(
                    self._overflow_seen & self.capacity_mask
                ).tolist(),
            )
        return result
