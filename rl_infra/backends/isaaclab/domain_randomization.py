"""Unified reset-time physics DR, additive impulses and actor-only Gaussian noise."""
import torch
from rl_infra.config.randomization import selected_randomization_items
from rl_infra.learning.dr.physical import (
    sample_physical_parameters,
    validate_physical_sample,
)
from rl_infra.learning.dr.material import (
    MATERIAL_PALETTE_SIZE,
    sample_material_assignments,
    sample_material_palette,
)
from rl_infra.learning.dr.disturbance import DisturbanceSchedule
from rl_infra.learning.metrics.tracking import (
    project_public_randomization_metrics,
)
from rl_infra.environment.task.reference_tracking.task import OBSERVATION_NOISE_ORDER

NOISE_ORDER = OBSERVATION_NOISE_ORDER


def canonical_actuator_joint_indices(
    actuator_joint_indices, robot_joint_names, canonical_joint_names,
):
    """Expand Isaac actuator selectors into shared policy-joint indices."""
    selected = torch.arange(len(robot_joint_names))[
        actuator_joint_indices
    ].tolist()
    return [
        canonical_joint_names.index(robot_joint_names[index])
        for index in selected
    ]


class DomainRandomization:
    def __init__(self, env):
        self.env, self.robot = env, env.robot
        self.config = env.project_config.randomization
        self.items = selected_randomization_items(self.config)
        self.view = self.robot.root_physx_view
        self.base_id = self.robot.body_names.index(env.asset['base_body_name'])
        self.foot_ids = [self.robot.body_names.index(n) for n in env.project_config.robot.keybody_names]
        self.nominal = {key:getattr(self.view,'get_'+key)().clone()
                        for key in ('masses','inertias','coms','material_properties')}
        self.physical = {key:value.clone() for key,value in self.nominal.items()}
        self.canonical_body_names = tuple(env.asset["body_names"])
        body_indices = {
            name: index for index, name in enumerate(self.canonical_body_names)
        }
        self.body_scale_indices = tuple(
            body_indices.get(name, -1) for name in self.robot.body_names)
        if "mass_inertia" in self.items:
            missing_dynamic_bodies = [
                name for index, name in enumerate(self.robot.body_names)
                if self.body_scale_indices[index] < 0
                and bool((self.nominal["masses"][:, index] > 0).any())
            ]
            if missing_dynamic_bodies:
                raise RuntimeError(
                    "Isaac Lab per-link mass randomization has no canonical "
                    f"body mapping for {missing_dynamic_bodies}")
        self.gains = {name:{key:getattr(act,key).clone() for key in ('stiffness','damping')}
                      for name,act in self.robot.actuators.items()}
        canonical_joint_names = list(env.project_config.robot.joint_names)
        self.actuator_scale_indices = {
            name: torch.tensor(
                canonical_actuator_joint_indices(
                    actuator.joint_indices,
                    self.robot.joint_names,
                    canonical_joint_names,
                ),
                dtype=torch.long,
            )
            for name, actuator in self.robot.actuators.items()
        }
        self.env_strength = torch.zeros(env.num_envs,device=env.device)
        # DR 只有开/关：启用即满强度 1.0，没有课程升温。
        self.strength = 1. if self.config.enabled else 0.
        self.push_delta = torch.zeros(env.num_envs,2,device=env.device)
        self.disturbances = DisturbanceSchedule(
            self.config, count=env.num_envs, device=env.device, dt=env.step_dt)
        # Existing assistive-wrench integration consumes these shared buffers.
        self.pulses = self.disturbances if "foot_force" in self.items else None
        self.torque_pulses = (
            self.disturbances if "base_torque" in self.items else None)
        if self.torque_pulses is not None:
            self.wrench_forces = torch.zeros(env.num_envs, 5, 3, device=env.device)
            self.wrench_torques = torch.zeros_like(self.wrench_forces)
        # One shared, bounded 64-entry palette; reset assigns entries with
        # replacement independently to every PhysX material-property slot.
        self.material_palette = (
            sample_material_palette(
                self.config, palette_size=MATERIAL_PALETTE_SIZE, device="cpu")
            if "material" in self.items else None
        )
        self.noise_std = torch.tensor([self.config.observation_noise.std[n] for n in NOISE_ORDER],device=env.device)
        self.actual_noise_std = torch.zeros(env.num_envs,4,device=env.device)
        self.force_torque = torch.zeros(env.num_envs,4,3,device=env.device) if self.pulses else None
        self.privileged = {
            'dr_link_masses':self.nominal['masses'].to(env.device).clone(),
            'dr_shape_materials':self.nominal['material_properties'].flatten(1).to(env.device).clone(),
            'dr_base_com_offset_b':torch.zeros(env.num_envs,3,device=env.device),
            'dr_joint_stiffness':torch.zeros(env.num_envs,self.robot.num_joints,device=env.device),
            'dr_joint_damping':torch.zeros(env.num_envs,self.robot.num_joints,device=env.device),
        }
        for name,act in self.robot.actuators.items():
            indices = torch.arange(self.robot.num_joints,device=env.device)[act.joint_indices]
            for key,attr in (('dr_joint_stiffness','stiffness'),('dr_joint_damping','damping')):
                self.privileged[key][:,indices] = self.gains[name][attr]
        self.zero_foot_force = torch.zeros(env.num_envs,12,device=env.device)

    def critic_state(self):
        state = dict(self.privileged)
        for name in ('dr_joint_stiffness','dr_joint_damping'):
            state[name] = state[name][:,self.env.joint_ids]
        state.update(
            dr_applied_base_delta_v_xy_w=self.push_delta,
            dr_applied_foot_forces_w=self.pulses.force.flatten(1) if self.pulses else self.zero_foot_force,
            dr_observation_noise_std=self.actual_noise_std,
            dr_strength=self.env_strength[:,None])
        return state

    def actor_state(self, state):
        if "observation_noise" not in self.items or self.strength == 0:
            return state
        return self.env.reference_tracking_task.actor_observations(
            state, strength=self.env_strength)

    def apply_physical_randomization(self, ids, physical_sample):
        """Apply one shared sample to exactly these environments and read it back."""
        ids = torch.as_tensor(ids, device=self.env.device, dtype=torch.long)
        if not len(ids) or physical_sample is None:
            return self.physical_randomization_state(ids)
        env = self.env
        validate_physical_sample(
            physical_sample, count=len(ids),
            body_names=self.canonical_body_names,
            joint_count=len(self.env.project_config.robot.joint_names),
        )
        cpu_ids = ids.to(device="cpu", dtype=torch.long)
        masses = self.nominal["masses"][cpu_ids].clone()
        inertias = self.nominal["inertias"][cpu_ids].clone()
        coms = self.nominal["coms"][cpu_ids].clone()
        values = {}
        if "mass_inertia" in self.items:
            mass_scale = torch.ones_like(masses)
            for index, canonical_index in enumerate(self.body_scale_indices):
                if canonical_index >= 0:
                    mass_scale[:, index] = physical_sample.mass_scale[
                        :, canonical_index].to(device="cpu")
            masses *= mass_scale
            inertias *= mass_scale[..., None]
            values.update(masses=masses, inertias=inertias)
        if "center_of_mass" in self.items:
            com_offset = physical_sample.com_offset_m.to(device="cpu")
            coms[:, self.base_id, :3] += com_offset
            values["coms"] = coms

        for key, value in values.items():
            self.physical[key][cpu_ids] = value
            getattr(self.view, "set_" + key)(self.physical[key], cpu_ids)
            actual = getattr(self.view, "get_" + key)()
            if not torch.allclose(
                actual[cpu_ids], value, rtol=1e-5, atol=1e-6,
            ):
                raise RuntimeError(
                    f"Isaac Lab did not apply/read back randomized {key}")
            self.physical[key][cpu_ids] = actual[cpu_ids]

        self.privileged["dr_link_masses"][ids] = masses.to(env.device)
        if "center_of_mass" in self.items:
            self.privileged["dr_base_com_offset_b"][ids] = (
                coms[:, self.base_id, :3]
                - self.nominal["coms"][cpu_ids, self.base_id, :3]
            ).to(env.device)
        for name, actuator in self.robot.actuators.items():
            indices = torch.arange(
                self.robot.num_joints, device=env.device)[actuator.joint_indices]
            for attr, context_key, scales in (
                ("stiffness", "dr_joint_stiffness", physical_sample.stiffness_scale),
                ("damping", "dr_joint_damping", physical_sample.damping_scale),
            ):
                nominal = self.gains[name][attr][ids]
                if "pd_gains" in self.items:
                    scale_indices = self.actuator_scale_indices[name].to(env.device)
                    scale = scales.to(env.device)[:, scale_indices]
                    actual = nominal * scale
                    getattr(actuator, attr)[ids] = actual
                    if not torch.allclose(
                        getattr(actuator, attr)[ids], actual,
                        rtol=1e-6, atol=1e-6,
                    ):
                        raise RuntimeError(
                            f"Isaac Lab did not apply/read back randomized {attr}")
                else:
                    actual = nominal
                self.privileged[context_key][ids[:, None], indices[None, :]] = actual
        return self.physical_randomization_state(ids)

    def physical_randomization_state(self, ids=None):
        """Expose backend readback in SI units for acceptance and run evidence."""
        ids = (torch.arange(self.env.num_envs, device=self.env.device) if ids is None
               else torch.as_tensor(ids, device=self.env.device, dtype=torch.long))
        cpu_ids = ids.to(device="cpu", dtype=torch.long)
        masses = self.view.get_masses()[cpu_ids].to(self.env.device)
        inertias = self.view.get_inertias()[cpu_ids].to(self.env.device)
        coms = self.view.get_coms()[cpu_ids]
        base_com_offset = (
            coms[:, self.base_id, :3]
            - self.nominal["coms"][cpu_ids, self.base_id, :3]
        ).to(self.env.device)
        stiffness = torch.zeros(
            len(ids), self.robot.num_joints, device=self.env.device)
        damping = torch.zeros_like(stiffness)
        for actuator in self.robot.actuators.values():
            stiffness[:, actuator.joint_indices] = actuator.stiffness[ids]
            damping[:, actuator.joint_indices] = actuator.damping[ids]
        return {
            "mass_kg": masses,
            "inertia_kg_m2": inertias,
            "base_com_offset_m": base_com_offset,
            "stiffness_nm_rad": stiffness[:, self.env.joint_ids],
            "damping_nm_s_rad": damping[:, self.env.joint_ids],
        }

    def material_randomization_state(self, ids=None):
        """Read back per-shape PhysX properties in static/dynamic/restitution order."""
        ids = (torch.arange(self.env.num_envs, device=self.env.device) if ids is None
               else torch.as_tensor(ids, device=self.env.device, dtype=torch.long))
        cpu_ids = ids.to(device="cpu", dtype=torch.long)
        properties = self.view.get_material_properties()[cpu_ids].reshape(
            len(ids), -1, 3)
        return properties.to(self.env.device)

    def _mass_inertia_metric_measurements(self):
        mapped = [
            (canonical_index, body_index)
            for body_index, canonical_index in enumerate(self.body_scale_indices)
            if canonical_index >= 0
        ]
        mapped.sort()
        body_ids = torch.tensor(
            [body_index for _, body_index in mapped], dtype=torch.long)
        actual_mass = self.physical["masses"][:, body_ids]
        nominal_mass = self.nominal["masses"][:, body_ids]
        actual_inertia = self.physical["inertias"][:, body_ids]
        nominal_inertia = self.nominal["inertias"][:, body_ids]
        if actual_inertia.shape[-1] == 9:
            actual_trace = actual_inertia.reshape(
                *actual_inertia.shape[:-1], 3, 3).diagonal(
                    dim1=-2, dim2=-1).sum(-1)
            nominal_trace = nominal_inertia.reshape(
                *nominal_inertia.shape[:-1], 3, 3).diagonal(
                    dim1=-2, dim2=-1).sum(-1)
        else:
            actual_trace = actual_inertia.sum(-1)
            nominal_trace = nominal_inertia.sum(-1)
        return {
            "mass_scale": actual_mass / nominal_mass.clamp_min(1e-12),
            "inertia_scale": (
                actual_trace / nominal_trace.clamp_min(1e-12)),
        }

    def _center_of_mass_metric_measurements(self):
        return {"offset_m": self.privileged["dr_base_com_offset_b"]}

    def _pd_gain_metric_measurements(self):
        nominal_stiffness = torch.zeros_like(
            self.privileged["dr_joint_stiffness"])
        nominal_damping = torch.zeros_like(
            self.privileged["dr_joint_damping"])
        for name, actuator in self.robot.actuators.items():
            nominal_stiffness[:, actuator.joint_indices] = self.gains[name][
                "stiffness"]
            nominal_damping[:, actuator.joint_indices] = self.gains[name][
                "damping"]
        joints = self.env.joint_ids
        return {
            "stiffness_scale": (
                self.privileged["dr_joint_stiffness"][:, joints]
                / nominal_stiffness[:, joints].clamp_min(1e-12)),
            "damping_scale": (
                self.privileged["dr_joint_damping"][:, joints]
                / nominal_damping[:, joints].clamp_min(1e-12)),
        }

    def _material_metric_measurements(self):
        materials = self.physical["material_properties"].reshape(
            self.env.num_envs, -1, 3)
        return {
            "static_friction": materials[..., 0],
            "dynamic_friction": materials[..., 1],
            "restitution": materials[..., 2],
        }

    def _observation_noise_metric_measurements(self):
        return {"std": self.actual_noise_std}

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
        return project_public_randomization_metrics(self.items, {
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
        """Apply and read back explicit per-environment, per-shape material values."""
        ids = torch.as_tensor(ids, device=self.env.device, dtype=torch.long)
        if not len(ids):
            return self.material_randomization_state(ids)
        cpu_ids = ids.to(device="cpu", dtype=torch.long)
        nominal = self.nominal["material_properties"][cpu_ids]
        expected_shape = (len(ids), nominal.numel() // (len(ids) * 3), 3)
        if (not isinstance(material_properties, torch.Tensor)
                or tuple(material_properties.shape) != expected_shape
                or not bool(torch.isfinite(material_properties).all())):
            raise ValueError(
                "Material sample must be finite and match selected environments/shapes")
        values = material_properties.to(device="cpu", dtype=nominal.dtype).reshape_as(nominal)
        self.physical["material_properties"][cpu_ids] = values
        self.view.set_material_properties(self.physical["material_properties"], cpu_ids)
        actual = self.material_randomization_state(ids)
        if not torch.allclose(
            actual, material_properties.to(self.env.device),
            rtol=1e-5, atol=1e-6,
        ):
            raise RuntimeError(
                "Isaac Lab did not apply/read back randomized material_properties")
        self.physical["material_properties"][cpu_ids] = actual.to(
            device="cpu").reshape_as(self.physical["material_properties"][cpu_ids])
        self.privileged["dr_shape_materials"][ids] = actual.flatten(1)
        return actual

    def reset(self, ids):
        if not len(ids):
            return
        # Disabled DR has immutable nominal caches: no CPU transfer, random
        # sampling, PhysX setter or gain rewrite is needed on reset.
        if not self.config.enabled:
            return
        env,c,s = self.env,self.config,self.strength
        cpu_ids = ids.to(device='cpu',dtype=torch.long)
        n = len(ids)
        self.env_strength[ids] = s
        self.actual_noise_std[ids] = (
            self.noise_std*s if "observation_noise" in self.items else 0.)
        self.push_delta[ids] = 0
        physical_sample = sample_physical_parameters(
            c, n, body_names=self.canonical_body_names,
            joint_count=len(env.project_config.robot.joint_names), device="cpu")
        if self.material_palette is not None:
            nominal_material = self.nominal["material_properties"][cpu_ids]
            nominal_shapes = nominal_material.reshape(n, -1, 3)
            sampled_materials = sample_material_assignments(
                self.material_palette, count=n,
                shape_count=nominal_shapes.shape[1],
            )
            materials = nominal_shapes + s * (sampled_materials - nominal_shapes)
            self.apply_material_randomization(ids, materials)
        else:
            materials = self.nominal['material_properties'][cpu_ids]
        self.apply_physical_randomization(ids, physical_sample)
        if self.material_palette is None:
            self.privileged['dr_shape_materials'][ids] = materials.flatten(1).to(env.device)
        if self.items & {
            "planar_velocity_impulse", "foot_force", "base_torque",
        }:
            self.disturbances.reset(ids)
        if self.pulses or self.torque_pulses is not None:
            self._write_force()

    def step(self):
        self.push_delta.zero_()
        if self.strength == 0 or not self.config.enabled:
            return
        disturbances = self.disturbances.step(self.strength)
        self.push_delta.copy_(disturbances.velocity_delta_xy_w)
        if self.pulses or self.torque_pulses is not None:
            self._write_force()
        if "planar_velocity_impulse" not in self.items:
            return
        ids = (self.push_delta.abs().sum(-1) > 0).nonzero().flatten()
        if not len(ids):
            return
        velocity = self.robot.data.root_vel_w[ids].clone()
        velocity[:,:2] += self.push_delta[ids]
        self.robot.write_root_velocity_to_sim(velocity,env_ids=ids)

    def _write_force(self):
        if getattr(self.env,'assistance',None) is not None:
            return  # Assistance writes the base and foot buffers together.
        torque_pulses = getattr(self, 'torque_pulses', None)
        if torque_pulses is not None:
            self.wrench_forces.zero_()
            self.wrench_torques.zero_()
            if self.pulses is not None:
                self.wrench_forces[:, 1:] = self.pulses.force
            self.wrench_torques[:, 0] = torque_pulses.torque
            self.robot.set_external_force_and_torque(
                forces=self.wrench_forces, torques=self.wrench_torques,
                body_ids=[self.base_id] + self.foot_ids, is_global=True)
            return
        force = self.pulses.force
        self.robot.set_external_force_and_torque(
            forces=force,torques=self.force_torque,body_ids=self.foot_ids,is_global=True)
