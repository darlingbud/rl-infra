"""MuJoCo Warp adapter for the shared Go2 reference-tracking composition.

This module owns physical model construction, reset and stepping. Task formulas,
observation assembly, reward kernels and the PPO learner remain backend-neutral.
"""
from pathlib import Path
from types import SimpleNamespace

import torch

from rl_infra.environment.robot.state import RobotState
from rl_infra.environment.task.reference_tracking.task import ReferenceTrackingTask
from rl_infra.learning.action.residual import history_value
from rl_infra.learning.observation.assembler import (
    ObservationAssembler,
    reference_state,
    reset_episode_histories,
)
from rl_infra.learning.observation.spec import widths
from rl_infra.learning.initialization.sampling import (
    episode_motion_horizon_steps,
)
from rl_infra.learning.reward.tracking import evaluate
from rl_infra.learning.metrics.tracking import (
    project_public_randomization_metrics,
)
from rl_infra.environment.robot.foot_kinematics import FootKinematics
from rl_infra.learning.dr.material import (
    MATERIAL_PALETTE_SIZE,
    map_physx_friction_to_mujoco_sliding,
    sample_material_assignments,
    sample_material_palette,
)


class MujocoWarpGo2Adapter:
    """Batched physical adapter implementing the shared Go2 task seam."""

    def __init__(self, config, motion, model_manifest, output_dir, *,
                 robot_asset=None, kinematics_urdf=None):
        self.c = config
        mimic_rigid = bool(
            config.sim.robot.models.isaaclab.mimic_rigid_properties)
        self._physx_ground_friction = (
            float(config.sim.friction) if mimic_rigid else 0.5)
        self._physx_ground_combine_mode = (
            str(config.sim.material_combine_mode) if mimic_rigid else "average")
        self.motion = motion
        self.device = torch.device(config.machine.device)
        self.warp_device = str(self.device)
        self.N = int(config.train.num_envs)
        self.n = len(config.robot.joint_names)
        self.diagnostics_enabled = any(output.enabled for output in config.logging.values())
        self.step_dt = float(config.sim.dt * config.sim.decimation)
        self.sample_dt = 1.0 / float(motion.arrays["fps"])
        from rl_infra.config.randomization import selected_randomization_items
        self.randomization_items = selected_randomization_items(config.randomization)
        self._disturbance_items = frozenset({
            "planar_velocity_impulse", "foot_force", "base_torque",
        })
        self.output_dir = Path(output_dir)
        self.model_manifest = Path(model_manifest)
        self.robot_asset = robot_asset
        if kinematics_urdf is None:
            raise ValueError("Warp adapter requires the validated shared URDF for predicted FK")
        self.fk = FootKinematics(kinematics_urdf, self.c.robot.joint_names)
        self._validate_capabilities()

        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("MuJoCo Warp Go2 requires a usable CUDA device")

        from rl_infra.learning.dr.disturbance import DisturbanceSchedule
        self.disturbances = DisturbanceSchedule(
            config.randomization, count=self.N, device=self.device, dt=self.step_dt)
        import mujoco
        import mujoco_warp as mjw
        import warp as wp

        self.mujoco, self.mjw, self.wp = mujoco, mjw, wp
        self.output_dir.mkdir(parents=True, exist_ok=True)
        model = self._build_model()
        from rl_infra.backends.mujoco.joint_mapping import JointMapping
        self.mapping = JointMapping.from_model(model, self.c.robot.joint_names)
        if self.mapping.base_qpos != 0 or self.mapping.base_qvel != 0:
            raise ValueError("MuJoCo Warp Go2 requires a free base at generalized coordinates zero")
        self.cpu_model = model
        self.material_geom_ids = tuple(
            geom_id for geom_id in self.collision_geom_ids
            if int(model.geom_bodyid[geom_id]) != 0
        )
        self.qi, self.vi, self.ai = (
            self.mapping.torch_indices(self.device)[key]
            for key in ("qpos_indices", "qvel_indices", "actuator_ids")
        )

        self.wp.init()
        self.stream = wp.stream_from_torch(torch.cuda.current_stream(self.device))
        with wp.ScopedDevice(self.warp_device), wp.ScopedStream(self.stream):
            batch_sizes = self._physical_model_batch_sizes()
            try:
                self.model = mjw.put_model(model, batch_sizes=batch_sizes)
            except (TypeError, ValueError, KeyError) as exc:
                if batch_sizes:
                    raise RuntimeError(
                        "MuJoCo Warp does not provide per-environment model "
                        f"parameters required for {sorted(self.randomization_items)}"
                    ) from exc
                raise
            self.model.opt.warn_overflow = 0
            initial = mujoco.MjData(model)
            initial.qpos[:3] = [0.0, 0.0, 1.0]
            initial.qpos[list(self.mapping.qpos_indices)] = self.c.robot.standing_joint_pos
            mujoco.mj_forward(model, initial)
            self.data = mjw.put_data(model, initial, nworld=self.N, nconmax=128, njmax=768)
        self._initialize_physical_model_fields()
        self.material_palette = (
            sample_material_palette(
                config.randomization, palette_size=MATERIAL_PALETTE_SIZE,
                device="cpu",
            )
            if "material" in self.randomization_items else None
        )
        self.qpos, self.qvel, self.qacc, self.ctrl, self.actuator_force = (
            wp.to_torch(value) for value in (
                self.data.qpos, self.data.qvel, self.data.qacc,
                self.data.ctrl, self.data.actuator_force,
            )
        )
        self.xpos, self.xquat, self.cfrc_ext = (
            wp.to_torch(value) for value in (self.data.xpos, self.data.xquat, self.data.cfrc_ext)
        )
        self.xfrc_applied = wp.to_torch(self.data.xfrc_applied)
        self._overflow_seen = torch.zeros(self.N, device=self.device, dtype=torch.int32)
        overflow_types = getattr(mjw, "OverflowType", None)
        if overflow_types is None:
            from mujoco_warp._src.types import OverflowType as overflow_types
        all_overflow_bits = 0
        for flag in overflow_types:
            all_overflow_bits |= int(flag)
        solver_limits = 0
        for name in ("ITERATIONS", "LS_ITERATIONS"):
            flag = getattr(overflow_types, name, None)
            if flag is not None:
                solver_limits |= int(flag)
        self._capacity_overflow_mask = all_overflow_bits & ~solver_limits

        self.base_body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, self.asset["base_body_name"])
        self.canonical_body_names = tuple(self.robot_asset["body_names"])
        canonical_body_ids = {
            name: index for index, name in enumerate(self.canonical_body_names)
        }
        self.body_scale_indices = []
        missing_dynamic_bodies = []
        for body_id in range(model.nbody):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
            index = canonical_body_ids.get(name, -1)
            self.body_scale_indices.append(index)
            if index < 0 and model.body_mass[body_id] > 0:
                missing_dynamic_bodies.append(name or str(body_id))
        if "mass_inertia" in self.randomization_items and missing_dynamic_bodies:
            raise RuntimeError(
                "MuJoCo Warp per-link mass randomization has no canonical body "
                f"mapping for {missing_dynamic_bodies}")
        self.keybody_ids = tuple(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in self.c.robot.keybody_names
        )
        contact_by_name = {item["name"]: item for item in self.asset["contacts"]}
        self.contact_body_ids = tuple(
            mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, contact_by_name[name]["body_name"])
            for name in self.c.robot.keybody_names
        )
        if self.base_body_id < 0 or any(i < 0 for i in self.keybody_ids + self.contact_body_ids):
            raise ValueError("Configured base or foot bodies are absent from the MuJoCo model")

        self.reference = motion.torch_arrays(self.device)
        self.clip_starts = torch.as_tensor(motion.clip_starts, device=self.device, dtype=torch.long)
        self.clip_frame_counts = torch.as_tensor(motion.frame_counts, device=self.device, dtype=torch.long)
        self.clip_period_s = torch.as_tensor(
            [clip.period_s for clip in motion.clips], device=self.device, dtype=torch.float32)
        self.clip_periodic = torch.as_tensor(
            [clip.periodic for clip in motion.clips], device=self.device, dtype=torch.bool)
        self.base_index = motion.arrays["body_names"].tolist().index(self.asset["base_body_name"])
        self.foot_reference_indices = tuple(
            motion.arrays["body_names"].tolist().index(name)
            for name in self.c.robot.keybody_names
        )
        self.contact_reference_indices = tuple(
            motion.arrays["contact_names"].tolist().index(name)
            for name in self.c.robot.keybody_names
        )
        self.shared_task = ReferenceTrackingTask(
            self.c.task, self.c.termination, termination_kind=self.c.termination.kind,
            base_index=self.base_index, keybody_indices=self.foot_reference_indices,
            contact_indices=self.contact_reference_indices,
            randomization_config=self.c.randomization,
        )

        self.clip_ids = torch.zeros(self.N, device=self.device, dtype=torch.long)
        self.start_frames = torch.zeros_like(self.clip_ids)
        self.elapsed_steps = torch.zeros_like(self.clip_ids)
        self.raw = torch.zeros(self.N, self.n, device=self.device)
        self.previous = torch.zeros_like(self.raw)
        self.tracking_rewards = torch.ones(
            self.N, len(self.tracking_names), device=self.device)
        self.rsi_similarity_sum = torch.zeros(self.N, device=self.device)
        self.episode_steps = torch.zeros_like(self.clip_ids)
        self.common_step_counter = 0
        self.adaptive_sampler = None
        from rl_infra.learning.initialization.sampling import TrackingSimilarity
        self.tracking_similarity = TrackingSimilarity(self.reward_config, self.step_dt)
        if self.c.initialization.start_mode == "adaptive":
            from rl_infra.learning.initialization.sampling import AdaptiveFrameSampler
            self.adaptive_sampler = AdaptiveFrameSampler(
                motion.layout(), float(motion.arrays["fps"]), self.c.initialization, self.device)

        self.lower, self.upper, self.effort = self._action_limits()
        from rl_infra.learning.action.scale import resolve_scale
        self.action_scale = torch.as_tensor(
            resolve_scale(self.c.action.scale, self.c.robot.joint_names),
            device=self.device, dtype=torch.float32,
        )
        actuator_ids = list(self.mapping.actuator_ids)
        nominal_kp = torch.as_tensor(
            self.cpu_model.actuator_gainprm[actuator_ids, 0].copy(),
            device=self.device, dtype=torch.float32,
        )
        nominal_kd = torch.as_tensor(
            -self.cpu_model.actuator_biasprm[actuator_ids, 2].copy(),
            device=self.device, dtype=torch.float32,
        )
        self.pd_kp = nominal_kp.expand(self.N, -1).clone()
        self.pd_kd = nominal_kd.expand(self.N, -1).clone()
        self.context_names, self.context = self._make_context()
        self.observation_sizes = widths(
            self.n, len(self.c.robot.keybody_names), len(self.link_names),
            len(self.collision_geom_ids), len(self.c.observation.future_reference_offsets),
            len(self.tracking_names), self.c.observation.future_reference_terms,
        )
        self.observation_assembler = ObservationAssembler(
            self.c.observation, self.observation_sizes, self.N, self.device)
        self.max_episode_steps = int(
            torch.ceil(torch.tensor(self.c.task.episode_length_s / self.step_dt)).item())
        self.G_max = self.max_step_reward / max(1e-8, 1.0 - self.c.algorithm.gamma)
        self.bin_G = torch.zeros(
            self.motion.frame_count, device=self.device)
        self.bin_w_avg = torch.full_like(
            self.bin_G, 1.0 / max(1, self.motion.frame_count))
        self._foot_position = self._keybody_positions().clone()
        self._foot_velocity = torch.zeros(self.N, len(self.keybody_ids), 3, device=self.device)
        self._cached_obs = None
        self._last_components = None
        self.transition_reward = (
            self.reward_config.zest is not None
            and self.reward_config.zest.input_semantics == "control_transition_v1"
        )
        if self.transition_reward:
            self.transition_kp = self.pd_kp
            self.transition_kd = self.pd_kd

    @property
    def reward_config(self):
        from omegaconf import OmegaConf
        return OmegaConf.to_object(self.c.reward)

    @property
    def tracking_names(self):
        from rl_infra.config.reward import tracking_names
        return tracking_names(self.reward_config)

    @property
    def max_step_reward(self):
        return sum(
            term.weight for term in self.reward_config.terms.values()
            if term.tracking and term.weight > 0
        )

    @property
    def link_names(self):
        return [
            self.mujoco.mj_id2name(self.cpu_model, self.mujoco.mjtObj.mjOBJ_BODY, index)
            or f"body_{index}"
            for index in range(1, self.cpu_model.nbody)
        ]

    @property
    def collision_geom_ids(self):
        return tuple(
            index for index in range(self.cpu_model.ngeom)
            if self.cpu_model.geom_contype[index] or self.cpu_model.geom_conaffinity[index]
        )

    def _validate_capabilities(self):
        from rl_infra.config.experiment import ConfigurationError
        from rl_infra.learning.runtime.composition import preflight_training
        try:
            preflight_training(self.c)
        except ValueError as exc:
            raise ConfigurationError(str(exc)) from exc
        if self.c.sim.physics_dt <= 0 or self.c.sim.control_substeps <= 0:
            raise ConfigurationError("MuJoCo Warp requires positive physics_dt and control_substeps")
        expected = self.c.sim.physics_dt * self.c.sim.control_substeps
        if abs(expected - self.step_dt) > 1e-9:
            raise ConfigurationError(
                f"MuJoCo Warp control period {expected:g}s does not match task period {self.step_dt:g}s")
        if not self.model_manifest or not self.model_manifest.is_file():
            raise ConfigurationError(f"MuJoCo model manifest is missing: {self.model_manifest}")

    def _physical_model_batch_sizes(self):
        fields = set()
        if "mass_inertia" in self.randomization_items:
            fields.update(("body_mass", "body_subtreemass", "body_inertia", "body_invweight0"))
        if "center_of_mass" in self.randomization_items:
            fields.update(("body_ipos", "body_invweight0"))
        if "pd_gains" in self.randomization_items:
            fields.update(("actuator_gainprm", "actuator_biasprm"))
        if "material" in self.randomization_items:
            fields.add("geom_friction")
        return {name: self.N for name in fields}

    def _initialize_physical_model_fields(self):
        """Check that selected model values are actually batched per environment."""
        fields = set()
        if "mass_inertia" in self.randomization_items:
            fields.update(("body_mass", "body_inertia", "body_subtreemass", "body_invweight0"))
        if "center_of_mass" in self.randomization_items:
            fields.update(("body_ipos", "body_invweight0"))
        if "pd_gains" in self.randomization_items:
            fields.update(("actuator_gainprm", "actuator_biasprm"))
        if "material" in self.randomization_items:
            fields.add("geom_friction")
        self._physical_model_fields = {
            name: self.wp.to_torch(getattr(self.model, name)) for name in fields
        }
        for name, value in self._physical_model_fields.items():
            if value.ndim < 2 or value.shape[0] != self.N:
                raise RuntimeError(
                    f"MuJoCo Warp cannot apply selected randomization field {name!r} "
                    f"per environment: expected leading dimension {self.N}, "
                    f"got {tuple(value.shape)}")
        self._physical_nominal_fields = {
            name: value[0].clone()
            for name, value in self._physical_model_fields.items()
        }

    def _build_model(self):
        from rl_infra.backends.mujoco.model import inspect_model
        from rl_infra.environment.robot.gains import resolve_gain
        from rl_infra.environment.task.reference_tracking.native_model import build_native_model

        self.asset = inspect_model(self.model_manifest)
        if self.asset["robot_interface_id"] != self.c.robot.interface_id:
            raise ValueError("MuJoCo model and configured robot interfaces differ")
        armature = resolve_gain(self.c.sim.robot.armature, self.c.robot.joint_names, allow_zero=True)
        frictionloss = resolve_gain(
            self.c.sim.robot.models.mujoco.joint_friction,
            self.c.robot.joint_names, allow_zero=True)
        sim = SimpleNamespace(
            physics_dt=float(self.c.sim.physics_dt),
            integrator=str(self.c.sim.integrator),
            impratio=float(self.c.sim.impratio),
            cone=str(self.c.sim.cone),
            solver_iterations=int(self.c.sim.solver_iterations),
            solver_ls_iterations=int(self.c.sim.solver_ls_iterations),
            multiccd=bool(self.c.sim.multiccd),
            nativeccd=bool(self.c.sim.nativeccd),
            self_collisions=bool(self.c.sim.self_collisions),
            randomize_materials="material" in self.randomization_items,
            robot=SimpleNamespace(armature=armature, frictionloss=frictionloss),
        )
        return build_native_model(
            self.model_manifest, self.output_dir / "go2_warp_native.xml",
            robot=self.c.robot, sim=sim)

    def _action_limits(self):
        from rl_infra.environment.robot.gains import effort_limits
        if self.robot_asset is None:
            raise ValueError("Warp adapter requires the validated shared robot asset metadata")
        asset = self.robot_asset
        joints = [asset["joints"][name] for name in self.c.robot.joint_names]
        lower = torch.tensor([joint["lower"] for joint in joints], device=self.device)
        upper = torch.tensor([joint["upper"] for joint in joints], device=self.device)
        center = (lower + upper) / 2
        half = (upper - lower) * self.c.robot.soft_joint_limit_factor / 2
        return (
            center - half, center + half,
            torch.tensor(effort_limits(self.c.robot, asset, self.c.robot.joint_names),
                         device=self.device),
        )

    def _make_context(self):
        nbody = self.cpu_model.nbody - 1
        geom_ids = self.collision_geom_ids
        masses = torch.as_tensor(
            self.cpu_model.body_mass[1:].copy(), device=self.device, dtype=torch.float32)
        geom_friction = self.cpu_model.geom_friction[list(geom_ids), 0]
        # MuJoCo exposes one sliding-friction coefficient and no restitution
        # coefficient. Keep that mapping explicit in policy metadata.
        materials = torch.stack((
            torch.as_tensor(geom_friction, device=self.device, dtype=torch.float32),
            torch.as_tensor(geom_friction, device=self.device, dtype=torch.float32),
            torch.zeros(len(geom_ids), device=self.device),
        ), dim=-1).flatten()
        stiffness = self.pd_kp.clone()
        damping = self.pd_kd.clone()
        from rl_infra.environment.task.reference_tracking.task import (
            OBSERVATION_NOISE_ORDER,
        )
        noise = self.c.randomization.observation_noise
        noise_std = torch.tensor(
            [
                noise.std[name]
                if self.c.randomization.enabled and noise.enabled else 0.
                for name in OBSERVATION_NOISE_ORDER
            ],
            device=self.device,
        ).expand(self.N, -1).clone()
        randomization_strength = torch.full(
            (self.N, 1), float(self.c.randomization.enabled), device=self.device)
        zeros = {
            "dr_base_com_offset_b": torch.zeros(self.N, 3, device=self.device),
            "dr_applied_base_delta_v_xy_w": torch.zeros(self.N, 2, device=self.device),
            "dr_applied_foot_forces_w": torch.zeros(
                self.N, 3 * len(self.c.robot.keybody_names), device=self.device),
            "dr_observation_noise_std": noise_std,
            "dr_strength": randomization_strength,
        }
        values = {
            "dr_link_masses": masses.expand(self.N, nbody).clone(),
            "dr_shape_materials": materials.expand(self.N, len(materials)).clone(),
            "dr_joint_stiffness": stiffness.expand(self.N, self.n).clone(),
            "dr_joint_damping": damping.expand(self.N, self.n).clone(),
            **zeros,
        }
        return tuple(values), values

    @property
    def state_dim(self):
        return sum(RobotState.field_widths(self.n).values())

    @property
    def context_dim(self):
        return sum(value.shape[-1] for value in self.context.values())

    def unpack(self, state):
        widths_ = tuple(RobotState.field_widths(self.n).values())
        return tuple(state.split(widths_, dim=-1))

    def named_state(self, state):
        return RobotState.from_tensor(state, self.n)

    def _named_physical_state(self):
        from rl_infra.environment.task.reference_tracking.rotations import quat_to_mat
        quat = self.qpos[:, 3:7].clone()
        rotation = quat_to_mat(quat)
        angular = (
            rotation @ self.qvel[:, 3:6].unsqueeze(-1)
        ).squeeze(-1)
        foot_force = self.cfrc_ext[:, self.contact_body_ids, 3:6].reshape(self.N, -1).clone()
        from rl_infra.config.reward import torque_input_semantic
        if torque_input_semantic(self.reward_config.zest) == "nominal_pd_demand":
            torque = (
                self.pd_kp * (self.ctrl[:, self.ai] - self.qpos[:, self.qi])
                - self.pd_kd * self.qvel[:, self.vi]
            )
        else:
            torque = self.actuator_force[:, self.ai]
        return RobotState(
            root_position_w=self.qpos[:, :3].clone(),
            root_orientation_wxyz=quat,
            root_linear_velocity_w=self.qvel[:, :3].clone(),
            root_angular_velocity_w=angular,
            joint_position=self.qpos[:, self.qi].clone(),
            joint_velocity=self.qvel[:, self.vi].clone(),
            joint_acceleration=self.qacc[:, self.vi].clone(),
            joint_torque=torque.clone(),
            base_contact_force_w=self.cfrc_ext[:, self.base_body_id, 3:6].clone(),
            foot_contact_force_w=foot_force,
        )

    def capture(self):
        return self._named_physical_state().to_tensor()

    def context_tensor(self):
        return torch.cat([self.context[name] for name in self.context_names], dim=-1)

    def clock(self):
        return torch.stack((
            self.clip_ids.to(torch.float32),
            self.start_frames.to(torch.float32) * self.sample_dt,
            self.elapsed_steps.to(torch.float32),
        ), dim=-1)

    @staticmethod
    def advance(clock, steps=1):
        return clock + clock.new_tensor([0, 0, steps])

    def _references(self, clock, *, observation=False):
        from rl_infra.environment.motion.sampling import (
            reference_times, sample_motion_state,
        )
        result = {}
        clip_ids = clock[:, 0].long()
        for clip_id in clip_ids.unique(sorted=True).tolist():
            mask = clip_ids == clip_id
            clip = self.motion.clips[clip_id]
            start = int(self.motion.clip_starts[clip_id])
            end = start + int(self.motion.frame_counts[clip_id])
            arrays = {name: value[start:end] for name, value in self.reference.items()}
            if observation:
                values = reference_state(
                    arrays, clock[mask, 1], clock[mask, 2], self.c.observation,
                    self.step_dt, self.c.task.episode_length_s, self.sample_dt,
                    self.base_index, periodic=clip.periodic,
                )
            else:
                times = reference_times(
                    clock[mask, 1], clock[mask, 2], [0], self.step_dt,
                    self.c.task.episode_length_s, clip.period_s,
                    periodic=clip.periodic, sample_dt=self.sample_dt,
                )[:, 0]
                values = sample_motion_state(arrays, times, self.sample_dt)
            for name, value in values.items():
                if name not in result:
                    result[name] = value.new_zeros((len(clock),) + value.shape[1:])
                result[name][mask] = value
        return result

    def _keybody_positions(self):
        return self.xpos[:, self.keybody_ids].clone()

    def bodies(self, state=None):
        if state is None:
            return (
                self._keybody_positions(),
                self.xquat[:, self.keybody_ids].clone(),
                self._foot_velocity.clone(),
            )
        from rl_infra.environment.task.reference_tracking.rotations import (
            mat_to_quat,
            quat_to_mat,
        )

        p, q, v, w, joint_position, joint_velocity, *_ = self.unpack(state)
        local_position, local_rotation, local_velocity, _ = self.fk.torch(
            joint_position, joint_velocity, full=True)
        rotation = quat_to_mat(q)
        offset = (rotation[:, None] @ local_position[..., None])[..., 0]
        position = p[:, None] + offset
        orientation = mat_to_quat(rotation[:, None] @ local_rotation)
        velocity = (
            v[:, None]
            + torch.cross(w[:, None].expand_as(offset), offset, dim=-1)
            + (rotation[:, None] @ local_velocity[..., None])[..., 0]
        )
        return position, orientation, velocity

    def _task_evaluation(self, state, clock):
        named = self.named_state(state)
        position, orientation, foot_velocity = self.bodies(state)
        reference = self._references(clock)
        evaluation = self.shared_task.evaluate(
            named, reference, position, orientation, named.base_contact_force_w)
        return evaluation, foot_velocity

    def task_evaluation(self, state, clock):
        return self._task_evaluation(state, clock)[0]

    def terms(self, state, clock):
        evaluation, foot_velocity = self._task_evaluation(state, clock)
        return (
            evaluation.current, evaluation.reference, foot_velocity,
            evaluation.failed, evaluation.errors,
        )

    def action_target(self, action, clock):
        from rl_infra.learning.action.tensor import action_target
        from rl_infra.learning.action.residual import standing_pose
        baseline = (
            standing_pose(self.c.robot, self.c.robot.standing_joint_pos)
            if self.c.action.kind == "default_pose_residual"
            else self._references(self.advance(clock))["joint_pos"]
        )
        return action_target(
            action, baseline, self.c.action, self.lower, self.upper,
            scale=self.action_scale,
        )

    def _reset_action_target(self, reference_joint_position):
        from rl_infra.learning.action.tensor import action_target
        from rl_infra.learning.action.residual import standing_pose
        baseline = (
            standing_pose(self.c.robot, self.c.robot.standing_joint_pos)
            if self.c.action.kind == "default_pose_residual"
            else reference_joint_position
        )
        return action_target(
            torch.zeros_like(reference_joint_position), baseline, self.c.action,
            self.lower, self.upper, scale=self.action_scale,
        )

    def _reward(self, state, clock, action, previous, *, previous_joint_velocity=None,
                evaluation=None, foot_velocity=None):
        if evaluation is None or foot_velocity is None:
            evaluation, foot_velocity = self._task_evaluation(state, clock)
        current, reference = evaluation.current, evaluation.reference
        failed = evaluation.failed
        named = self.named_state(state)
        foot_force = named.foot_contact_force_w.reshape(
            self.N, len(self.c.robot.keybody_names), 3)
        if self.reward_config.zest.input_semantics == "control_transition_v1":
            if previous_joint_velocity is None:
                raise ValueError("control_transition_v1 requires pre-transition joint velocity")
            from rl_infra.learning.reward.control_transition import evaluate_transition
            reward, components, tracking = evaluate_transition(
                current, reference, history_value(action, self.c.action), previous,
                previous_joint_velocity, self.action_target(action, self.advance(clock, -1)),
                self.transition_kp, self.transition_kd, self.effort,
                self.lower, self.upper, self.reward_config, self.step_dt,
                termination=self.c.termination,
            )
        else:
            reward, components, tracking = evaluate(
                current, reference, history_value(action, self.c.action), previous,
                named.joint_acceleration, named.joint_torque,
                self.lower, self.upper, -self.effort, self.effort, failed,
                self.reward_config, self.step_dt, foot_velocity_w=foot_velocity,
                contact_force_w=foot_force, selected_tracking=self.tracking_names,
            )
        return reward, tracking, failed, components

    def reward(self, state, clock, action, previous, *, previous_joint_velocity=None):
        reward, tracking, failed, components = self._reward(
            state, clock, action, previous,
            previous_joint_velocity=previous_joint_velocity,
        )
        self._last_components = components
        return reward, tracking, failed, {}

    def survival(self, state, clock):
        from rl_infra.learning.algorithm.supermimic.survival import soft_survival

        current, reference, _, _, errors = self.terms(state, clock)
        named = self.named_state(state)
        return soft_survival(
            named, current, reference, errors,
            self.c.task, self.c.termination,
            self.c.algorithm.model.termination_temperature,
            termination_kind=self.c.termination.kind,
        )

    def truncated(self, clock):
        from rl_infra.environment.motion.sampling import (
            motion_end_mask, reference_times,
        )
        clip = clock[:, 0].long()
        periods = self.clip_period_s[clip]
        times = reference_times(
            clock[:, 1], clock[:, 2], [0], self.step_dt,
            self.c.task.episode_length_s, periods,
            periodic=self.clip_periodic[clip], sample_dt=self.sample_dt,
        )[:, 0]
        frames = (times / self.sample_dt).floor().long().clamp(
            max=self.clip_frame_counts[clip] - 1)
        end = motion_end_mask(
            frames, clip, self.clip_frame_counts, self.clip_periodic,
            terminate_at_motion_end=self.c.task.terminate_at_motion_end,
        )
        return (clock[:, 2] >= self.max_episode_steps) | end

    def _task_observations(self, state, clock, last_action, context, tracking,
                           *, advance_history=False):
        fields = self._observation_fields(state, clock, last_action, context, tracking)
        actor_fields = self.shared_task.actor_observations(fields)
        organized = self.observation_assembler.assemble(
            {"actor": actor_fields, "critic": fields}, self.common_step_counter)
        return {"policy": organized["actor"], "critic": organized["critic"]}

    def with_tracking_position(self, observations, position_xy):
        """Return policy observations using this state's requested XY estimate."""
        from rl_infra.learning.observation.assembler import tracking_offsets

        state = self._named_physical_state()
        reference = self._references(self.clock(), observation=True)
        position = state.root_position_w.clone()
        position[:, :2] = torch.as_tensor(
            position_xy, dtype=position.dtype, device=position.device
        )
        offsets = tracking_offsets(
            position,
            state.root_orientation_wxyz,
            reference["reference_base_pos_w"],
            reference["reference_base_quat_w"],
        )["reference_base_position_error_xy"]
        entry = next(
            (
                item
                for item in self.observation_assembler.layouts["actor"]["terms"]
                if item["name"] == "reference_base_position_error_xy"
            ),
            None,
        )
        if entry is None or entry["length"] != 2:
            raise ValueError(
                "Predicted odometry requires the actor reference position error field"
            )
        actor = observations["policy"].clone()
        actor[:, entry["offset"] : entry["offset"] + 2] = offsets
        return {**observations, "policy": actor}

    def observations(self, state, clock, last, context, tracking, *, history_state=None,
                     advance_history=False, return_history=False):
        if history_state is not None:
            fields = self._observation_fields(state, clock, last, context, tracking)
            actor_fields = self.shared_task.actor_observations(fields)
            organized, updated_history = self.observation_assembler.assemble_with_history(
                {"actor": actor_fields, "critic": fields},
                history_state, advance_history=advance_history,
            )
            if return_history:
                return organized["actor"], organized["critic"], updated_history
            return organized["actor"], organized["critic"]
        if not self.observation_assembler.histories:
            fields = self._observation_fields(state, clock, last, context, tracking)
            actor_fields = self.shared_task.actor_observations(fields)
            organized, _ = self.observation_assembler.assemble_with_history(
                {"actor": actor_fields, "critic": fields})
            if return_history:
                return organized["actor"], organized["critic"], {}
            return organized["actor"], organized["critic"]
        obs = self._task_observations(
            state, clock, last, context, tracking, advance_history=advance_history)
        if return_history:
            return obs["policy"], obs["critic"], self.observation_assembler.snapshot()
        return obs["policy"], obs["critic"]

    def _observation_fields(self, state, clock, last, context, tracking):
        named = self.named_state(state)
        reference = self._references(clock, observation=True)
        positions, _, velocities = self.bodies(state)
        phase = (
            (clock[:, 1] + clock[:, 2] * self.step_dt)
            .remainder(self.clip_period_s[clock[:, 0].long()])
            / self.clip_period_s[clock[:, 0].long()]
        )[:, None]
        context_fields = dict(zip(
            self.context_names,
            context.split([self.context[name].shape[-1] for name in self.context_names], dim=-1),
        ))
        return self.shared_task.observations(
            named, reference, history_value(last, self.c.action),
            positions, velocities, named.base_contact_force_w,
            named.foot_contact_force_w.reshape(
                self.N, len(self.c.robot.keybody_names), 3),
            tracking, phase, context_fields,
        )

    def _sample_start_frames(self, count):
        if self.adaptive_sampler is not None:
            sampled = self.adaptive_sampler.sample(count)
        elif self.c.initialization.start_mode == "random":
            sampled = torch.randint(self.motion.frame_count, (count,), device=self.device)
        else:
            sampled = torch.zeros(count, device=self.device, dtype=torch.long)
        return self.motion.locate(sampled)

    def physical_randomization_state(self, ids=None):
        """Read the current per-world physics and PD values in SI units."""
        ids = (torch.arange(self.N, device=self.device) if ids is None
               else torch.as_tensor(ids, device=self.device, dtype=torch.long))

        def read_model_field(name, nominal):
            value = self._physical_model_fields.get(name)
            if value is None:
                value = torch.as_tensor(
                    nominal, device=self.device, dtype=torch.float32).unsqueeze(0)
                value = value.expand(self.N, *value.shape[1:])
            return value[ids]

        body_mass = read_model_field("body_mass", self.cpu_model.body_mass.copy())
        body_inertia = read_model_field(
            "body_inertia", self.cpu_model.body_inertia.copy())
        body_ipos = read_model_field("body_ipos", self.cpu_model.body_ipos.copy())
        if "actuator_gainprm" in self._physical_model_fields:
            gain = self._physical_model_fields["actuator_gainprm"]
            bias = self._physical_model_fields["actuator_biasprm"]
            kp = gain[ids[:, None], self.ai[None, :], 0]
            kd = -bias[ids[:, None], self.ai[None, :], 2]
        else:
            kp = self.pd_kp[ids]
            kd = self.pd_kd[ids]
        com_offset = (
            body_ipos[:, self.base_body_id]
            - torch.as_tensor(
                self.cpu_model.body_ipos[self.base_body_id].copy(),
                device=self.device, dtype=torch.float32,
            )
        )
        return {
            "mass_kg": body_mass[:, 1:],
            "inertia_kg_m2": body_inertia[:, 1:],
            "base_com_offset_m": com_offset,
            "stiffness_nm_rad": kp,
            "damping_nm_s_rad": kd,
        }

    def checkpoint_randomization_state(self):
        """Persist randomization schedule identity, not active episode state."""
        return self.disturbances.state_dict()

    def restore_randomization_state(self, state):
        self.disturbances.load_state_dict(state)

    def material_randomization_state(self, ids=None):
        """Read back collision-geom sliding friction in the shared material layout."""
        ids = (torch.arange(self.N, device=self.device) if ids is None
               else torch.as_tensor(ids, device=self.device, dtype=torch.long))
        friction = self._physical_model_fields["geom_friction"][ids][
            :, self.material_geom_ids, 0]
        return torch.stack(
            (friction, friction, torch.zeros_like(friction)), dim=-1)

    def _mass_inertia_metric_measurements(self):
        values = {}
        fields = self._physical_model_fields
        nominal = self._physical_nominal_fields
        # A ratio is undefined for the world and massless fixed-link bodies
        # (for example the MJCF foot bodies); retain only nonzero nominals.
        mapped_mass = sorted(
            (canonical_index, body_id)
            for body_id, canonical_index in enumerate(self.body_scale_indices)
            if canonical_index >= 0
            and self.cpu_model.body_mass[body_id] > 0
        )
        mapped_inertia = sorted(
            (canonical_index, body_id)
            for body_id, canonical_index in enumerate(self.body_scale_indices)
            if canonical_index >= 0
            and self.cpu_model.body_inertia[body_id].sum() > 0
        )
        mass_body_ids = torch.tensor(
            [body_id for _, body_id in mapped_mass],
            device=self.device, dtype=torch.long,
        )
        inertia_body_ids = torch.tensor(
            [body_id for _, body_id in mapped_inertia],
            device=self.device, dtype=torch.long,
        )
        mass = fields["body_mass"][:, mass_body_ids]
        nominal_mass = nominal["body_mass"].expand(
            self.N, -1)[:, mass_body_ids]
        inertia = fields["body_inertia"][:, inertia_body_ids]
        nominal_inertia = nominal["body_inertia"].expand(
            self.N, *nominal["body_inertia"].shape)[
                :, inertia_body_ids]
        return {
            "mass_scale": mass / nominal_mass.clamp_min(1e-12),
            "inertia_scale": (
                inertia.sum(-1) / nominal_inertia.sum(-1).clamp_min(1e-12)),
        }

    def _center_of_mass_metric_measurements(self):
        nominal_ipos = self._physical_nominal_fields["body_ipos"].expand(
            self.N, *self._physical_nominal_fields["body_ipos"].shape)
        offset = (
            self._physical_model_fields["body_ipos"][:, self.base_body_id]
            - nominal_ipos[:, self.base_body_id]
        )
        return {"offset_m": offset}

    def _pd_gain_metric_measurements(self):
        nominal_kp = torch.as_tensor(
            self.cpu_model.actuator_gainprm[
                list(self.mapping.actuator_ids), 0].copy(),
            device=self.device, dtype=self.pd_kp.dtype,
        )
        nominal_kd = torch.as_tensor(
            -self.cpu_model.actuator_biasprm[
                list(self.mapping.actuator_ids), 2].copy(),
            device=self.device, dtype=self.pd_kd.dtype,
        )
        return {
            "stiffness_scale": self.pd_kp / nominal_kp.clamp_min(1e-12),
            "damping_scale": self.pd_kd / nominal_kd.clamp_min(1e-12),
        }

    def _material_metric_measurements(self):
        # MuJoCo Warp exposes only mapped sliding friction, not PhysX
        # static/dynamic coefficients or restitution readback.
        return {
            "sliding_friction": self._physical_model_fields[
                "geom_friction"][:, self.material_geom_ids, 0],
        }

    def _observation_noise_metric_measurements(self):
        return {"std": self.context["dr_observation_noise_std"]}

    def _velocity_impulse_metric_measurements(self):
        return {
            "velocity_impulse_m_s": (
                self.disturbances.velocity_delta_xy_w.norm(dim=-1)),
            "velocity_event_wait_s": self.disturbances.velocity_wait,
        }

    def _foot_force_metric_measurements(self):
        return {
            "foot_force_magnitude_n": self.disturbances.force.norm(dim=-1),
            "foot_force_event_wait_s": self.disturbances.foot_wait,
            "foot_force_remaining_steps": self.disturbances.foot_steps,
        }

    def _base_torque_metric_measurements(self):
        return {
            "base_torque_magnitude_nm": self.disturbances.torque.norm(dim=-1),
            "base_torque_event_wait_s": self.disturbances.torque_wait,
            "base_torque_remaining_steps": self.disturbances.torque_steps,
        }

    def randomization_metrics(self):
        """Project backend readbacks into the shared public metric contract."""
        return project_public_randomization_metrics(self.randomization_items, {
            "mass_inertia": self._mass_inertia_metric_measurements,
            "center_of_mass": self._center_of_mass_metric_measurements,
            "pd_gains": self._pd_gain_metric_measurements,
            "material": self._material_metric_measurements,
            "observation_noise": self._observation_noise_metric_measurements,
            "planar_velocity_impulse": self._velocity_impulse_metric_measurements,
            "foot_force": self._foot_force_metric_measurements,
            "base_torque": self._base_torque_metric_measurements,
        })

    def apply_material_randomization(self, ids, material_properties):
        """Apply equal static/dynamic friction to MuJoCo sliding friction.

        MuJoCo has one sliding coefficient and no independent restitution
        coefficient. The preflight contract permits only equal friction fields
        and zero restitution; this guard also protects direct API callers.
        """
        ids = torch.as_tensor(ids, device=self.device, dtype=torch.long)
        if not len(ids):
            return self.material_randomization_state(ids)
        properties = torch.as_tensor(
            material_properties, device=self.device, dtype=torch.float32)
        expected_shape = (len(ids), len(self.material_geom_ids), 3)
        if tuple(properties.shape) != expected_shape or not bool(
            torch.isfinite(properties).all()
        ):
            raise ValueError(
                "Material sample must be finite and match selected environments/collision geoms")
        if not torch.allclose(properties[..., 0], properties[..., 1], rtol=0, atol=1e-7):
            raise ValueError(
                "MuJoCo Warp cannot represent independent static and dynamic friction")
        if bool((properties[..., 2] != 0).any()):
            raise ValueError(
                "MuJoCo Warp cannot represent independent restitution")

        fields = self._physical_model_fields["geom_friction"]
        nominal = self._physical_nominal_fields["geom_friction"]
        expected = nominal.expand(len(ids), -1, -1).clone()
        mapped_friction = map_physx_friction_to_mujoco_sliding(
            properties[..., 0], physx_ground_friction=self._physx_ground_friction,
            robot_combine_mode=str(self.c.sim.material_combine_mode),
            ground_combine_mode=self._physx_ground_combine_mode,
        ).to(dtype=expected.dtype)
        expected[:, self.material_geom_ids, 0] = mapped_friction
        with self.wp.ScopedDevice(self.warp_device), self.wp.ScopedStream(self.stream):
            fields[ids] = expected
        actual = self.material_randomization_state(ids)
        expected_readback = torch.stack(
            (mapped_friction, mapped_friction, torch.zeros_like(mapped_friction)),
            dim=-1,
        )
        if not torch.allclose(actual, expected_readback, rtol=1e-6, atol=1e-7):
            raise RuntimeError(
                "MuJoCo Warp did not apply/read back randomized geom_friction")
        if hasattr(self, "context"):
            all_friction = fields[ids][:, self.collision_geom_ids, 0]
            context_materials = torch.stack(
                (all_friction, all_friction, torch.zeros_like(all_friction)),
                dim=-1,
            )
            self.context["dr_shape_materials"][ids] = context_materials.flatten(1)
        return actual

    def apply_physical_randomization(self, ids, physical_sample):
        """Apply a common reset sample and verify per-environment model readback."""
        ids = torch.as_tensor(ids, device=self.device, dtype=torch.long)
        if not len(ids) or physical_sample is None:
            return self.physical_randomization_state(ids)
        from rl_infra.learning.dr.physical import validate_physical_sample
        validate_physical_sample(
            physical_sample, count=len(ids), body_names=self.canonical_body_names,
            joint_count=self.n,
        )

        fields = self._physical_model_fields
        mass_changed = "mass_inertia" in self.randomization_items
        com_changed = "center_of_mass" in self.randomization_items
        gains_changed = "pd_gains" in self.randomization_items
        if mass_changed:
            expected_mass = self._physical_nominal_fields["body_mass"].expand(
                len(ids), -1).clone()
            expected_inertia = self._physical_nominal_fields["body_inertia"].expand(
                len(ids), -1, -1).clone()
            scale = torch.ones_like(expected_mass)
            for body_id, canonical_index in enumerate(self.body_scale_indices):
                if canonical_index >= 0:
                    scale[:, body_id] = physical_sample.mass_scale[
                        :, canonical_index].to(device=self.device)
            expected_mass *= scale
            expected_inertia *= scale[..., None]
        if com_changed:
            expected_ipos = self._physical_nominal_fields["body_ipos"].expand(
                len(ids), -1, -1).clone()
            offset = physical_sample.com_offset_m.to(
                device=self.device, dtype=expected_ipos.dtype)
            expected_ipos[:, self.base_body_id] += offset
        if gains_changed:
            expected_gain = self._physical_nominal_fields[
                "actuator_gainprm"].expand(len(ids), -1, -1).clone()
            expected_bias = self._physical_nominal_fields[
                "actuator_biasprm"].expand(len(ids), -1, -1).clone()
            kp_scale = physical_sample.stiffness_scale.to(self.device)
            kd_scale = physical_sample.damping_scale.to(self.device)
            expected_gain[:, self.ai, 0] *= kp_scale
            expected_bias[:, self.ai, 1] *= kp_scale
            expected_bias[:, self.ai, 2] *= kd_scale

        with self.wp.ScopedDevice(self.warp_device), self.wp.ScopedStream(self.stream):
            if mass_changed:
                fields["body_mass"][ids] = expected_mass
                fields["body_inertia"][ids] = expected_inertia
            if com_changed:
                fields["body_ipos"][ids] = expected_ipos
            if gains_changed:
                fields["actuator_gainprm"][ids] = expected_gain
                fields["actuator_biasprm"][ids] = expected_bias
            if mass_changed or com_changed:
                self.mjw.set_const(self.model, self.data)

        state = self.physical_randomization_state(ids)
        if mass_changed and (
            not torch.allclose(state["mass_kg"], expected_mass[:, 1:], rtol=1e-5, atol=1e-6)
            or not torch.allclose(
                state["inertia_kg_m2"], expected_inertia[:, 1:],
                rtol=1e-5, atol=1e-7,
            )
        ):
            raise RuntimeError("MuJoCo Warp did not apply/read back randomized mass/inertia")
        if com_changed and not torch.allclose(
            state["base_com_offset_m"], offset, rtol=1e-5, atol=1e-6,
        ):
            raise RuntimeError("MuJoCo Warp did not apply/read back randomized base CoM")
        if gains_changed:
            kp = expected_gain[:, self.ai, 0]
            kd = -expected_bias[:, self.ai, 2]
            if (not torch.allclose(state["stiffness_nm_rad"], kp, rtol=1e-6, atol=1e-6)
                    or not torch.allclose(
                        state["damping_nm_s_rad"], kd, rtol=1e-6, atol=1e-6)):
                raise RuntimeError("MuJoCo Warp did not apply/read back randomized PD gains")

        self.pd_kp[ids] = state["stiffness_nm_rad"]
        self.pd_kd[ids] = state["damping_nm_s_rad"]
        if self.transition_reward:
            self.transition_kp, self.transition_kd = self.pd_kp, self.pd_kd
        if hasattr(self, "context"):
            self.context["dr_link_masses"][ids] = state["mass_kg"]
            self.context["dr_joint_stiffness"][ids] = state["stiffness_nm_rad"]
            self.context["dr_joint_damping"][ids] = state["damping_nm_s_rad"]
            self.context["dr_base_com_offset_b"][ids] = state["base_com_offset_m"]
        return state

    def _reset_ids(self, ids):
        if len(ids) == 0:
            return
        self.disturbances.reset(ids)
        if self.randomization_items & self._disturbance_items:
            self.xfrc_applied[ids] = 0
            self.context["dr_applied_base_delta_v_xy_w"][ids] = 0
            self.context["dr_applied_foot_forces_w"][ids] = 0
        clip_ids, frames = self._sample_start_frames(len(ids))
        self.clip_ids[ids] = clip_ids
        self.start_frames[ids] = frames
        self.elapsed_steps[ids] = 0
        self.episode_steps[ids] = 0
        self.rsi_similarity_sum[ids] = 0
        rows = self.clip_starts[clip_ids] + frames
        reference = self.reference
        p = reference["body_pos_w"][rows, self.base_index]
        quat = reference["body_quat_w"][rows, self.base_index]
        velocity = reference["body_lin_vel_w"][rows, self.base_index]
        angular_world = reference["body_ang_vel_w"][rows, self.base_index]
        from rl_infra.environment.task.reference_tracking.rotations import quat_to_mat
        rotation = quat_to_mat(quat)
        angular_local = (rotation.transpose(-1, -2) @ angular_world.unsqueeze(-1)).squeeze(-1)
        q, qd = reference["joint_pos"][rows], reference["joint_vel"][rows]

        mask = torch.zeros(self.N, device=self.device, dtype=torch.bool)
        mask[ids] = True
        with self.wp.ScopedDevice(self.warp_device), self.wp.ScopedStream(self.stream):
            self.mjw.reset_data(self.model, self.data, self.wp.from_torch(mask))
        self._overflow_seen[ids] = 0
        self.qpos[ids, :3] = p
        self.qpos[ids, 3:7] = quat
        self.qpos[ids[:, None], self.qi] = q
        self.qvel[ids, :3] = velocity
        self.qvel[ids, 3:6] = angular_local
        self.qvel[ids[:, None], self.vi] = qd
        reset_episode_histories(
            ids, self.observation_assembler, self.raw, self.previous)
        target = self._reset_action_target(q)
        self.ctrl[ids[:, None], self.ai] = target
        from rl_infra.learning.dr.physical import sample_physical_parameters
        physical_sample = sample_physical_parameters(
            self.c.randomization, len(ids), body_names=self.canonical_body_names,
            joint_count=self.n, device=self.device,
        )
        self.apply_physical_randomization(ids, physical_sample)
        if self.material_palette is not None:
            sampled_materials = sample_material_assignments(
                self.material_palette, count=len(ids),
                shape_count=len(self.material_geom_ids),
            ).to(device=self.device)
            self.apply_material_randomization(ids, sampled_materials)
        self.tracking_rewards[ids] = 1.
        self._foot_velocity[ids] = 0
        with self.wp.ScopedDevice(self.warp_device), self.wp.ScopedStream(self.stream):
            self.mjw.forward(self.model, self.data)
        self._foot_position[ids] = self._keybody_positions()[ids]

    def reset(self):
        self._reset_ids(torch.arange(self.N, device=self.device))
        self._cached_obs = self._task_observations(
            self.capture(), self.clock(), self.raw, self.context_tensor(),
            self.tracking_rewards)
        return self._cached_obs

    def _record_adaptive_returns(self, ids):
        if self.adaptive_sampler is None or len(ids) == 0:
            return None
        elapsed = self.episode_steps[ids]
        motion_steps = episode_motion_horizon_steps(
            self.start_frames[ids], self.clip_ids[ids],
            self.clip_frame_counts, self.clip_periodic,
            max_steps=self.max_episode_steps,
            sample_dt=self.sample_dt, control_dt=self.step_dt,
            terminate_at_motion_end=self.c.task.terminate_at_motion_end,
        )
        return self.adaptive_sampler.record_episode(
            self.clip_starts[self.clip_ids[ids]] + self.start_frames[ids],
            self.rsi_similarity_sum[ids], elapsed, elapsed,
            self.max_episode_steps, motion_steps=motion_steps,
        )

    @torch.no_grad()
    def step(self, action):
        previous_state = self._named_physical_state()
        previous_position = self._keybody_positions()
        action = action.to(device=self.device, dtype=torch.float32)
        target = self.action_target(action, self.clock())
        self.raw.copy_(action)
        self.ctrl[:, self.ai] = target
        if self.randomization_items & self._disturbance_items:
            disturbance = self.disturbances.step()
            # MuJoCo free-joint translational qvel is world-frame m/s. xfrc_applied
            # takes world-frame force/torque at each body's COM, in N and N·m.
            self.qvel[:, :2] += disturbance.velocity_delta_xy_w
            self.context["dr_applied_base_delta_v_xy_w"].copy_(
                disturbance.velocity_delta_xy_w)
            self.context["dr_applied_foot_forces_w"].copy_(
                disturbance.foot_force_w.flatten(1))
            self.xfrc_applied.zero_()
            if "foot_force" in self.randomization_items:
                self.xfrc_applied[:, self.keybody_ids, :3] = (
                    disturbance.foot_force_w)
            if "base_torque" in self.randomization_items:
                self.xfrc_applied[:, self.base_body_id, 3:6] = (
                    disturbance.base_torque_w)
        with self.wp.ScopedDevice(self.warp_device), self.wp.ScopedStream(self.stream):
            for _ in range(int(self.c.sim.control_substeps)):
                self.mjw.step(self.model, self.data)
                self._overflow_seen.bitwise_or_(self.wp.to_torch(self.data.overflow))
        if bool(((self._overflow_seen & self._capacity_overflow_mask) != 0).any()):
            raise RuntimeError(
                "MuJoCo Warp contact/constraint capacity overflow: "
                f"{self._overflow_seen.tolist()}")
        self._foot_position = self._keybody_positions()
        self._foot_velocity = (self._foot_position - previous_position) / self.step_dt

        self.elapsed_steps += 1
        self.episode_steps += 1
        state = self.capture()
        clock = self.clock()
        evaluation, foot_velocity = self._task_evaluation(state, clock)
        previous_qd = previous_state.joint_velocity
        reward, tracking, terminated, components = self._reward(
            state, clock, action, self.previous,
            previous_joint_velocity=previous_qd,
            evaluation=evaluation,
            foot_velocity=foot_velocity,
        )
        truncated = self.truncated(clock)
        ended = terminated | truncated
        self.tracking_rewards = tracking
        step_similarity = self.tracking_similarity(components)
        self.rsi_similarity_sum += step_similarity

        self.common_step_counter += 1
        terminal_obs = self._task_observations(
            state, clock, action, self.context_tensor(), tracking)
        next_critic = terminal_obs["critic"].clone()
        ids = ended.nonzero().flatten()
        rsi_scores = self._record_adaptive_returns(ids)
        public_rsi_scores = None
        if rsi_scores is not None:
            public_rsi_scores = torch.zeros(self.N, device=self.device)
            public_rsi_scores[ids] = rsi_scores
        randomization_metrics = (
            self.randomization_metrics() if self.diagnostics_enabled else {})
        self.previous = history_value(action, self.c.action).clone()
        self._reset_ids(ids)
        self._cached_obs = self._task_observations(
            self.capture(), self.clock(), self.raw, self.context_tensor(),
            self.tracking_rewards)
        public_metrics = {}
        if self.diagnostics_enabled:
            from rl_infra.learning.metrics.physical_tracking import errors
            public_metrics = {
                "tracking_errors": errors(evaluation.current, evaluation.reference),
                "failure_reasons": evaluation.failure_reasons,
                "rsi_scores": public_rsi_scores,
                "rsi_ended": ended if public_rsi_scores is not None else None,
                "randomization": randomization_metrics,
            }
        extras = {
            "next_critic": next_critic,
            "ended": ended.clone(),
            "components": components,
            "state": state,
            "clock": clock,
            "public_metrics": public_metrics,
        }
        return self._cached_obs, reward, terminated, truncated, extras

    def observation_history_snapshot(self):
        return self.observation_assembler.snapshot()

    def close(self):
        # MuJoCo Warp owns CUDA arrays through Warp; releasing references is the
        # simulator shutdown operation and does not affect the learner checkpoint.
        self.data = self.model = None
