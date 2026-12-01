"""Small named G1 trajectories, HDF5 bundles and network configuration."""
from pathlib import Path
import json
import numpy as np
import torch
import h5py
from rl_infra.environment.task.reference_tracking.motion import MotionLib
from rl_infra.environment.task.reference_tracking.robot import G1_JOINT_NAMES
from rl_infra.config.experiment import compose_experiment


class FixtureKinematics:
    joint_names = [f"joint_{i}" for i in range(29)]
    body_names = [f"body_{i}" for i in range(14)]
    tracked_idx = list(range(14))
    q_lo = torch.full((29,), -2.0)
    q_hi = torch.full((29,), 2.0)

    def forward(self, p, rotation, velocity, angular, q, qd):
        # Fourteen smooth link quantities exercise the reference loss without
        # requiring a simulator or privately hydrated robot meshes.
        count = 14
        local = q[..., :count, None] * torch.tensor([0.1, 0.02, 0.05])
        offset = (rotation[..., None, :, :] @ local.unsqueeze(-1)).squeeze(-1)
        positions = p[..., None, :] + offset
        body_rotation = rotation[..., None, :, :].expand(
            *q.shape[:-1], count, 3, 3
        )
        local_velocity = qd[..., :count, None] * torch.tensor(
            [0.1, 0.02, 0.05]
        )
        body_velocity = velocity[..., None, :] + (
            rotation[..., None, :, :] @ local_velocity.unsqueeze(-1)
        ).squeeze(-1)
        body_velocity = body_velocity + torch.cross(
            angular[..., None, :].expand_as(offset), offset, dim=-1
        )
        body_angular = angular[..., None, :].expand_as(positions)
        return positions, body_rotation, body_velocity, body_angular


def fixture_motion(frames=64):
    kin = FixtureKinematics()
    time = torch.arange(frames) * 0.02
    p = torch.stack((0.1 * time, time * 0, time * 0 + 0.8), -1)
    quat = torch.zeros(frames, 4)
    quat[:, 0] = 1.0
    q = 0.02 * torch.sin(time[:, None] + torch.arange(29)[None, :])
    motion = MotionLib.__new__(MotionLib)
    motion.device, motion.names = "cpu", ["fixture"]
    motion._initialize([p], [quat], [q], [frames], kin, "cpu")
    return kin, motion


def make_bundle(tmp_path):
    # Deliberately nonalphabetic clip order, nonzero shard offsets and headings.
    length = 64
    time = np.arange(2*length, dtype=np.float32)*.02
    yaw = .7 + time*.1
    p = np.stack((3+time*.1, -2+time*.02, .8+np.sin(time)*.01), -1)
    q = np.stack((yaw*0, yaw*0, np.sin(yaw/2), np.cos(yaw/2)), -1)
    joints = np.sin(time[:, None] + np.arange(29, dtype=np.float32)[None, :])*.02
    with h5py.File(tmp_path/'motion.h5', 'w') as stream:
        for name, value in zip(('ref_root_pos', 'ref_root_rot', 'ref_dof_pos'), (p,q,joints)):
            stream[name] = value.astype(np.float32)
        stream['frame_flag'] = np.tile([0]+[1]*62+[2], 2)
    metadata = dict(dof_names=G1_JOINT_NAMES, root_quaternion_order='xyzw', motion_fps=50,
        hdf5_shards=[dict(file='motion.h5')], clips={
            'z_clip': dict(shard=0, start=64, length=64, metadata=dict(motion_fps=50)),
            'a_clip': dict(shard=0, start=0, length=64, motion_fps=50)})
    path = tmp_path/'manifest.json'
    path.write_text(json.dumps(metadata))
    return path, metadata, (p,q,joints)


def config(name, *extra):
    return compose_experiment(overrides=[
        'experiment='+name, 'execution.compile=false', 'execution.precision=fp32',
        'network.encoder_hidden=[16]', 'network.decoder_hidden=[16]',
        'network.world_hidden=[16]', 'network.critic_hidden=[16]', 'network.latent_dim=4',
        'train.num_envs=2', 'observation.history_length=3', 'observation.future_frames=2',
        'normalization.epsilon=0.02', 'normalization.max_count=100', *extra,
    ]).config


