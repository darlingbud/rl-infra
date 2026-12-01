"""Supervised horizontal odometry primitives for physical SuperMimic samples."""

from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ScheduleSelection:
    predicted: torch.Tensor
    progress_steps: int
    target_fraction: float


class EpisodeInputSchedule:
    """Reproducible, per-episode truth/prediction branch selection."""

    def __init__(
        self, *, num_envs, warmup_steps, truth_steps, ramp_steps, seed, device
    ):
        for name, value in (
            ("num_envs", num_envs),
            ("warmup_steps", warmup_steps),
            ("truth_steps", truth_steps),
            ("ramp_steps", ramp_steps),
            ("seed", seed),
        ):
            if type(value) is not int or value < (1 if name == "num_envs" else 0):
                raise ValueError(f"{name} must be a nonnegative integer")
        self.num_envs = num_envs
        self.warmup_steps = warmup_steps
        self.truth_steps = truth_steps
        self.ramp_steps = ramp_steps
        self.device = torch.device(device)
        self.predicted = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.generator = torch.Generator(device="cpu").manual_seed(seed)

    def target_fraction(self, vector_steps):
        if type(vector_steps) is not int or vector_steps < 0:
            raise ValueError("vector_steps must be a nonnegative integer")
        progress = max(0, vector_steps - self.warmup_steps)
        if vector_steps < self.warmup_steps or progress < self.truth_steps:
            fraction = 0.0
        elif self.ramp_steps == 0:
            fraction = 1.0
        elif progress == self.truth_steps:
            fraction = 0.0
        else:
            fraction = min(1.0, (progress - self.truth_steps) / self.ramp_steps)
        return progress, fraction

    @torch.no_grad()
    def select(self, fresh, *, vector_steps):
        fresh = torch.as_tensor(fresh, dtype=torch.bool, device=self.device)
        if fresh.shape != (self.num_envs,):
            raise ValueError("fresh must contain one episode-start flag per environment")
        progress, fraction = self.target_fraction(vector_steps)
        ids = fresh.nonzero(as_tuple=False).flatten()
        if ids.numel():
            draws = torch.rand(ids.numel(), generator=self.generator)
            self.predicted[ids] = draws.to(self.device) < fraction
        return ScheduleSelection(self.predicted.clone(), progress, fraction)

    def state_dict(self):
        return {
            "predicted": self.predicted.clone(),
            "generator_state": self.generator.get_state(),
        }

    def load_state_dict(self, state):
        predicted = torch.as_tensor(
            state["predicted"], dtype=torch.bool, device=self.device
        )
        if predicted.shape != (self.num_envs,):
            raise ValueError("saved input schedule branch count does not match num_envs")
        self.predicted.copy_(predicted)
        self.generator.set_state(state["generator_state"].cpu())


class VelocityEstimator(nn.Module):
    """Fixed-window MLP predicting horizontal velocity in the heading frame."""

    def __init__(self, history_length, feature_dim, hidden_dims):
        super().__init__()
        if type(history_length) is not int or history_length < 1:
            raise ValueError("history_length must be a positive integer")
        if type(feature_dim) is not int or feature_dim < 1:
            raise ValueError("feature_dim must be a positive integer")
        if not hidden_dims or any(type(width) is not int or width < 1 for width in hidden_dims):
            raise ValueError("hidden_dims must contain positive integers")
        self.history_length = history_length
        self.feature_dim = feature_dim
        layers = []
        width = history_length * feature_dim
        for hidden in hidden_dims:
            layers.extend((nn.Linear(width, hidden), nn.Tanh()))
            width = hidden
        layers.append(nn.Linear(width, 2))
        self.network = nn.Sequential(*layers)

    def forward(self, history):
        if history.shape[-2:] != (self.history_length, self.feature_dim):
            raise ValueError("history must match the configured window and feature width")
        return self.network(history.flatten(start_dim=-2))


def odometry_features(
    observation, previous_action, joint_count: int, *, actor_layout=None
):
    """Select deployable proprioception, excluding reference-orientation fields."""
    if type(joint_count) is not int or joint_count < 1:
        raise ValueError("joint_count must be a positive integer")
    if actor_layout is not None:
        terms = {term["name"]: term for term in actor_layout["terms"]}

        def current_value(name, width):
            if name not in terms:
                raise ValueError(
                    f"actor layout lacks required odometry proprioception {name!r}"
                )
            term = terms[name]
            if term["width_per_frame"] != width:
                raise ValueError(f"actor layout has an invalid width for {name!r}")
            offsets = term["history_offsets"]
            frame = 0 if offsets is None else offsets.index(0)
            start = term["offset"] + frame * width
            return observation[..., start : start + width]

        proprioception = torch.cat(
            [
                current_value("joint_pos", joint_count),
                current_value("joint_vel", joint_count),
                current_value("torso_ang_vel_b", 3),
                current_value("torso_gravity_b", 3),
            ],
            dim=-1,
        )
        if previous_action.shape[:-1] != observation.shape[:-1] or previous_action.shape[-1] != joint_count:
            raise ValueError("previous_action must match observation batch dimensions and joint count")
        return torch.cat((proprioception, previous_action), dim=-1)

    proprio_width = 2 * joint_count + 6
    if observation.shape[-1] < proprio_width:
        raise ValueError("observation is narrower than joint and base proprioception")
    if previous_action.shape[:-1] != observation.shape[:-1] or previous_action.shape[-1] != joint_count:
        raise ValueError("previous_action must match observation batch dimensions and joint count")
    return torch.cat((observation[..., :proprio_width], previous_action), dim=-1)


def yaw_from_rotation(rotation):
    """Extract true world yaw from a batched body-to-world rotation matrix."""
    if rotation.shape[-2:] != (3, 3):
        raise ValueError("rotation must end in a 3x3 matrix")
    return torch.atan2(rotation[..., 1, 0], rotation[..., 0, 0])


def heading_velocity_label(world_delta_xy, yaw, dt):
    """Rotate a real transition's average XY velocity into its start-yaw frame."""
    if world_delta_xy.shape[-1] != 2 or yaw.shape != world_delta_xy.shape[:-1]:
        raise ValueError("world displacement and yaw batch dimensions must match")
    if not isinstance(dt, (int, float)) or not dt > 0:
        raise ValueError("transition interval must be positive")
    cosine, sine = yaw.cos(), yaw.sin()
    return torch.stack(
        (
            cosine * world_delta_xy[..., 0] + sine * world_delta_xy[..., 1],
            -sine * world_delta_xy[..., 0] + cosine * world_delta_xy[..., 1],
        ),
        dim=-1,
    ) / dt


def heading_to_world(velocity, yaw):
    """Differentiably rotate horizontal heading velocity into world XY."""
    cosine, sine = yaw.cos(), yaw.sin()
    return torch.stack((cosine * velocity[..., 0] - sine * velocity[..., 1],
                        sine * velocity[..., 0] + cosine * velocity[..., 1]), dim=-1)


class OdometryIntegrator:
    """Per-environment XY integrals with action-relative ground-truth origins."""

    def __init__(self, num_envs: int, device):
        if type(num_envs) is not int or num_envs < 1:
            raise ValueError("num_envs must be a positive integer")
        self.device = torch.device(device)
        self.origin_xy = torch.zeros(num_envs, 2, device=self.device)
        self.displacement = torch.zeros_like(self.origin_xy)

    @torch.no_grad()
    def reset(self, ids, position_xy):
        ids = torch.as_tensor(ids, dtype=torch.long, device=self.device).reshape(-1)
        position_xy = torch.as_tensor(position_xy, dtype=torch.float32, device=self.device)
        if position_xy.shape == (2,):
            position_xy = position_xy.expand(ids.numel(), -1)
        if position_xy.shape != (ids.numel(), 2):
            raise ValueError("position_xy must have shape (2,) or (len(ids), 2)")
        self.origin_xy[ids] = position_xy
        self.displacement[ids] = 0

    @torch.no_grad()
    def advance(self, velocity_heading_xy, yaw, dt):
        velocity = torch.as_tensor(
            velocity_heading_xy, dtype=self.displacement.dtype, device=self.device
        )
        yaw = torch.as_tensor(yaw, dtype=self.displacement.dtype, device=self.device)
        if velocity.shape != self.displacement.shape or yaw.shape != (len(velocity),):
            raise ValueError("velocity and yaw must provide one horizontal sample per environment")
        if not torch.isfinite(velocity).all() or not torch.isfinite(yaw).all():
            raise ValueError("odometry velocity and yaw must be finite")
        if not isinstance(dt, (int, float)) or not dt > 0:
            raise ValueError("integration interval must be positive")
        world_velocity = heading_to_world(velocity, yaw)
        self.displacement.add_(world_velocity * dt)
        return self.displacement

    def target(self, position_xy):
        position_xy = torch.as_tensor(
            position_xy, dtype=self.origin_xy.dtype, device=self.device
        )
        if position_xy.shape != self.origin_xy.shape:
            raise ValueError("position_xy must provide one world position per environment")
        return position_xy - self.origin_xy


@dataclass(frozen=True)
class OdometryContext:
    history: torch.Tensor
    origin: torch.Tensor
    displacement: torch.Tensor

    def replay_fields(self):
        return {"odometry_history": self.history,
                "odometry_origin": self.origin,
                "odometry_displacement": self.displacement}


class SupervisedOdometry:
    """Online history/integration state and truncated real-sample supervision."""

    def __init__(
        self,
        *,
        num_envs,
        num_joints,
        history_length,
        hidden_dims,
        learning_rate,
        velocity_loss_weight,
        displacement_loss_weight,
        sequence_length,
        dt,
        device,
    ):
        self.num_envs, self.num_joints = num_envs, num_joints
        self.history_length, self.sequence_length = history_length, sequence_length
        self.velocity_loss_weight = velocity_loss_weight
        self.displacement_loss_weight = displacement_loss_weight
        self.dt, self.device = dt, torch.device(device)
        self.feature_dim = 3 * num_joints + 6
        self.estimator = VelocityEstimator(history_length, self.feature_dim, hidden_dims).to(device)
        self.optimizer = torch.optim.Adam(self.estimator.parameters(), lr=learning_rate)
        self.integrator = OdometryIntegrator(num_envs, device)
        self.history = torch.zeros(
            num_envs, history_length, self.feature_dim, device=device
        )
        self.sequences = [[] for _ in range(num_envs)]
        self.trajectory_squared_error = torch.zeros(num_envs, device=device)
        self.trajectory_coordinate_count = torch.zeros(num_envs, device=device)

    def snapshot(self) -> OdometryContext:
        """Independent, detached episode state for replay/imagination."""
        return OdometryContext(self.history.detach().clone(),
                               self.integrator.origin_xy.detach().clone(),
                               self.integrator.displacement.detach().clone())

    @torch.no_grad()
    def reset_episode_state(self):
        """Discard simulator-local state when restoring into a fresh simulator."""
        self.history.zero_()
        self.integrator.origin_xy.zero_()
        self.integrator.displacement = torch.zeros_like(self.integrator.displacement)
        self.sequences = [[] for _ in range(self.num_envs)]
        self.trajectory_squared_error.zero_()
        self.trajectory_coordinate_count.zero_()

    def _training_update(self):
        velocity_losses, displacement_losses = [], []
        for records in self.sequences:
            if not records:
                continue
            history = torch.stack([row["history"] for row in records])
            yaw = torch.stack([row["yaw"] for row in records])
            target_velocity = torch.stack([row["target_velocity"] for row in records])
            target_position = torch.stack([row["target_position"] for row in records])
            predicted_before = records[0]["predicted_before"]
            predicted_velocity = self.estimator(history)
            world_velocity = heading_to_world(predicted_velocity, yaw)
            predicted_position = predicted_before + torch.cumsum(
                world_velocity * self.dt, dim=0
            )
            velocity_loss = (predicted_velocity - target_velocity).square().mean()
            displacement_loss = (predicted_position - target_position).square().mean()
            velocity_losses.append(velocity_loss)
            displacement_losses.append(displacement_loss)
        if not velocity_losses:
            return 0.0, 0.0, 0.0
        velocity_loss = torch.stack(velocity_losses).mean()
        displacement_loss = torch.stack(displacement_losses).mean()
        objective = (
            self.velocity_loss_weight * velocity_loss
            + self.displacement_loss_weight * displacement_loss
        )
        if not torch.isfinite(objective):
            raise FloatingPointError("Nonfinite supervised-odometry loss")
        self.optimizer.zero_grad(set_to_none=True)
        objective.backward()
        gradient_norm = nn.utils.clip_grad_norm_(self.estimator.parameters(), 1.0)
        if not torch.isfinite(gradient_norm):
            raise FloatingPointError("Nonfinite supervised-odometry gradient")
        self.optimizer.step()
        return (
            float(velocity_loss.detach()),
            float(displacement_loss.detach()),
            float(gradient_norm.detach()),
        )

    def step(
        self,
        observation,
        previous_action,
        state,
        next_state,
        fresh,
        ended=None,
        *,
        actor_layout=None,
    ):
        """Consume one real transition; ``state`` tuples follow the shared MDP contract."""
        features = odometry_features(
            observation,
            previous_action,
            self.num_joints,
            actor_layout=actor_layout,
        ).to(self.device)
        position, rotation = state[0], state[1]
        next_position = next_state[0]
        yaw = yaw_from_rotation(rotation)
        fresh = torch.as_tensor(fresh, dtype=torch.bool, device=self.device)
        if fresh.shape != (self.num_envs,):
            raise ValueError("fresh must contain one episode-start flag per environment")

        ids = fresh.nonzero(as_tuple=False).flatten()
        if ids.numel():
            self.history[ids] = features[ids, None].expand(
                -1, self.history_length, -1
            )
            self.integrator.reset(ids, position[ids, :2])
            self.trajectory_squared_error[ids] = 0
            self.trajectory_coordinate_count[ids] = 0
            for index in ids.tolist():
                self.sequences[index].clear()
        if (~fresh).any():
            mask = ~fresh
            self.history[mask] = torch.cat(
                (self.history[mask, 1:], features[mask, None]), dim=1
            )

        with torch.no_grad():
            predicted_before = self.integrator.displacement.clone()
            predicted_velocity = self.estimator(self.history)
            self.integrator.advance(predicted_velocity, yaw, self.dt)
        world_delta = next_position[:, :2] - position[:, :2]
        target_velocity = heading_velocity_label(world_delta, yaw, self.dt)
        target_position = self.integrator.target(next_position[:, :2])

        for index in range(self.num_envs):
            self.sequences[index].append(
                {
                    "history": self.history[index].detach().clone(),
                    "yaw": yaw[index].detach().clone(),
                    "target_velocity": target_velocity[index].detach().clone(),
                    "target_position": target_position[index].detach().clone(),
                    "predicted_before": predicted_before[index].detach().clone(),
                }
            )
            del self.sequences[index][:-self.sequence_length]

        velocity_error = predicted_velocity - target_velocity
        displacement_error = self.integrator.displacement - target_position
        self.trajectory_squared_error += displacement_error.square().sum(-1)
        self.trajectory_coordinate_count += displacement_error.shape[-1]
        ended = (
            torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            if ended is None
            else torch.as_tensor(ended, dtype=torch.bool, device=self.device)
        )
        if ended.shape != (self.num_envs,):
            raise ValueError("ended must contain one episode-end flag per environment")
        endpoint_errors = displacement_error.norm(dim=-1)[ended]
        episode_rmse = (
            self.trajectory_squared_error[ended]
            / self.trajectory_coordinate_count[ended].clamp_min(1)
        ).sqrt()
        velocity_loss, displacement_loss, _ = self._training_update()
        quantile = lambda values, q: (
            float(torch.quantile(values, q)) if values.numel() else 0.0
        )
        return {
            "velocity_loss": velocity_loss,
            "displacement_loss": displacement_loss,
            "velocity_rmse": float(velocity_error.square().mean().sqrt()),
            "displacement_rmse": float(displacement_error.square().mean().sqrt()),
            "trajectory_rmse": float(episode_rmse.mean()) if episode_rmse.numel() else 0.0,
            "trajectory_rmse_p50": quantile(episode_rmse, 0.5),
            "trajectory_rmse_p95": quantile(episode_rmse, 0.95),
            "endpoint_error": float(endpoint_errors.mean()) if endpoint_errors.numel() else 0.0,
            "endpoint_error_p50": quantile(endpoint_errors, 0.5),
            "endpoint_error_p95": quantile(endpoint_errors, 0.95),
            "completed_episodes": int(ended.sum()),
            "sequence_length": max(map(len, self.sequences)),
        }
