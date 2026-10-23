"""Deterministic synthetic poses for transport and playback testing only."""
import math
from uuid import uuid4

from .assets import ASSET, LINKS
from .protocol import Problem, SCHEMA_VERSION, integer


def multiply(a, b):
    x, y, z, w = a
    X, Y, Z, W = b
    return [w*X+x*W+y*Z-z*Y, w*Y-x*Z+y*W+z*X, w*Z+x*Y-y*X+z*W, w*W-x*X-y*Y-z*Z]


def rotate(q, v):
    return multiply(multiply(q, [*v, 0]), [-q[0], -q[1], -q[2], q[3]])[:3]


def add(a, b):
    return [x+y for x, y in zip(a, b)]


def pose(t, epoch, reference=False):
    phase = t * 2 * math.pi * 1.5
    sway = 0 if reference else .015 * math.sin(epoch * .2 + phase)
    base = [.10 * t, sway, .38 + .012 * math.sin(phase * 2)]
    angle = .025 * math.sin(phase)
    root = [math.sin(angle/2), 0, 0, math.cos(angle/2)]
    positions, rotations = [base], [root]
    for leg in ('FL', 'FR', 'RL', 'RR'):
        front, left = leg[0] == 'F', leg[1] == 'L'
        p = phase + (0 if leg in ('FL', 'RR') else math.pi)
        thigh = -.45 + .32 * math.sin(p)
        calf = .95 + .20 * math.sin(p + .8)
        hip = add(base, rotate(root, [.18 if front else -.18, .12 if left else -.12, 0]))
        q1 = multiply(root, [0, math.sin(thigh/2), 0, math.cos(thigh/2)])
        q2 = multiply(q1, [0, math.sin(calf/2), 0, math.cos(calf/2)])
        knee = add(hip, rotate(q1, [0, 0, -.21]))
        foot = add(knee, rotate(q2, [0, 0, -.21]))
        positions.extend([hip, hip, knee, foot])
        rotations.extend([root, q1, q2, root])
    return positions, rotations


def make_clip(job_id, attempt_id, *, epoch=0, steps=24, dt=.02, reset_at=None):
    if not integer(epoch) or not integer(steps, 1, 2999) or (reset_at is not None and not integer(reset_at, 1, steps)):
        raise Problem(422, 'INVALID_DEMO', 'Invalid epoch, step count or reset index')
    if type(dt) not in (float, int) or not math.isfinite(dt) or dt <= 0 or steps*dt > 60:
        raise Problem(422, 'INVALID_DEMO', 'Invalid timestep or duration')
    frames, reference = [], []
    for index in range(steps + 1):
        episode = 1 if reset_at is not None and index >= reset_at else 0
        local = (index - (reset_at if episode else 0)) * dt
        for output, is_reference in ((frames, False), (reference, True)):
            positions, quaternions = pose(local, epoch, is_reference)
            output.append({'t_s': index*dt, 'episode_id': f'demo-{episode}',
                           'positions': positions, 'quaternions': quaternions})
    return {'schema_version': SCHEMA_VERSION, 'job_id': job_id, 'attempt_id': attempt_id,
            'clip_id': str(uuid4()), 'epoch': epoch, 'source': 'simulation', 'env_id': 0,
            'robot_asset_id': ASSET['robot_asset_id'], 'robot_asset_sha256': ASSET['sha256'],
            'coordinate_system': 'right_handed_z_up', 'link_names': LINKS,
            'sample_dt_s': dt, 'rollout_steps': steps, 'duration_s': steps*dt,
            'reset_frame_indices': [] if reset_at is None else [reset_at],
            'frames': frames, 'reference_frames': reference}
