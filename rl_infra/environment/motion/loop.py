"""Explicit closed-clip training loop, without modifying the source motion bundle."""
import numpy as np

from rl_infra.environment.motion import generate as trajectory
from rl_infra.environment.motion.prepare import angular_velocity, derivative


def _yaw(quat):
    """wxyz 四元数 → 绕 z 的偏航角（弧度）。"""
    w, x, y, z = (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))
    return np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def _base_pose(motion):
    """参考的 base 位姿序列：training 档取 body_*，source 档取 base_*。"""
    a = motion.arrays
    if motion.manifest['profile'] == 'source':
        return np.asarray(a['base_pos_w'], dtype=np.float64), np.asarray(a['base_quat_w'], dtype=np.float64)
    index = a['body_names'].tolist().index(motion.manifest['base_body_name'])
    return (np.asarray(a['body_pos_w'][:, index], dtype=np.float64),
            np.asarray(a['body_quat_w'][:, index], dtype=np.float64))


def cycle_delta(motion):
    """一次性片段的"每圈增量"：base 位姿的首尾差（位移 z 置零 + 绕 z 的偏航差）。

    与 MimicKit 的 `wrap_delta` 同一思路：把上一圈的终点接回下一圈的起点，于是"带转向
    或位移"的片段也能连续重复播放（例如原地踏步左转 30° → 下一圈从 +30° 继续转到 +60°）。
    同时给出无法用刚体变换消掉的关节残差，便于报告"这条片段接缝是否干净"。
    """
    positions, quaternions = _base_pose(motion)
    delta = positions[-1]-positions[0]
    return {'yaw_rad': float(_yaw(quaternions[-1])-_yaw(quaternions[0])),
            'translation_w': [float(delta[0]), float(delta[1]), 0.0],
            'joint_residual_rad': float(np.abs(motion.arrays['joint_pos'][-1]
                                               - motion.arrays['joint_pos'][0]).max())}


def cycle_pose(cycles, delta):
    """累乘 `cycles` 圈后的刚体变换：`(yaw, [dx, dy, 0])`。

    位移按"每圈在当圈朝向下前进 ΔT"累加（Δyaw≠0 时是几何级数，用 Dirichlet 核闭式求和，
    避免按圈循环）；Δyaw→0 时退化为 `k·ΔT`。
    """
    k = float(cycles)
    yaw_delta = float(delta['yaw_rad'])
    tx, ty = float(delta['translation_w'][0]), float(delta['translation_w'][1])
    if abs(yaw_delta) < 1e-9:
        return k*yaw_delta, [k*tx, k*ty, 0.0]
    half = yaw_delta/2
    scale = np.sin(k*half)/np.sin(half)
    angle = (k-1)*half
    cos, sin = np.cos(angle), np.sin(angle)
    return k*yaw_delta, [float(scale*(cos*tx-sin*ty)), float(scale*(sin*tx+cos*ty)), 0.0]


def apply_cycle_delta(position, quaternion, delta, cycles, offset_extra=None):
    """把累计的每圈增量施加到一帧 base 位姿（numpy；预览环境没有 torch）。"""
    yaw, offset = cycle_pose(cycles, delta)
    if offset_extra is not None:
        offset = [offset[i]+float(offset_extra[i]) for i in range(3)]
    cos, sin = np.cos(yaw), np.sin(yaw)
    position = np.asarray(position, dtype=np.float64)
    rotated = np.array([cos*position[0]-sin*position[1],
                        sin*position[0]+cos*position[1],
                        position[2]])
    half = yaw/2
    qy = (np.cos(half), 0.0, 0.0, np.sin(half))
    w1, x1, y1, z1 = qy
    w2, x2, y2, z2 = (float(v) for v in quaternion)
    rotated_quaternion = np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2,
                                   w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])
    return rotated+np.asarray(offset, dtype=np.float64), rotated_quaternion


def viewing_loop(training_mode, training_dwell, requested_mode, requested_dwell):
    """Pick the loop a viewer replays, and describe any display-only deviation.

    A viewer may replay a closed recording continuously even when the policy was trained on
    a one-shot clip. That changes only the replayed reference and its clock; source bundles,
    saved configurations and the trained policy contract stay untouched, and every deviation
    is recorded instead of being applied silently.
    """
    mode = training_mode if requested_mode is None else requested_mode
    dwell = training_dwell if requested_dwell is None else requested_dwell
    if not (np.isfinite(dwell) and dwell >= 0):
        raise ValueError('viewing loop dwell must be finite and nonnegative')
    changes = {}
    if requested_mode is not None and requested_mode != training_mode:
        changes['loop_mode'] = {'training': training_mode, 'viewing': requested_mode}
    if requested_dwell is not None and float(requested_dwell) != float(training_dwell):
        changes['loop_stationary_s'] = {'training': float(training_dwell), 'viewing': float(requested_dwell)}
    return mode, float(dwell), changes


def _seam(motion):
    a = motion.arrays
    joint = float(np.max(np.abs(a['joint_pos'][-1]-a['joint_pos'][0])))
    position = float(np.linalg.norm(a['body_pos_w'][-1]-a['body_pos_w'][0],axis=-1).max())
    first, last = a['body_quat_w'][0].astype(np.float64), a['body_quat_w'][-1].astype(np.float64)
    first /= np.linalg.norm(first,axis=-1,keepdims=True)
    last /= np.linalg.norm(last,axis=-1,keepdims=True)
    orientation = float((2*np.arccos(np.clip(np.abs((first*last).sum(-1)),0,1))).max())
    # A closed source clip may carry a numerically fitted boundary sample rather
    # than a bitwise copy. Use the same tolerances as loop acceptance.
    duplicate = joint <= .01 and position <= .005 and orientation <= .01
    return joint, position, orientation, duplicate


def effective_loop(motion, mode, stationary_s=0.0, *, motion_config=None):
    """Resolve the runtime loop, first extending the clip when the config asks for it.

    The generated sequence is a closed out-and-back, so the ordinary repeat path accepts
    it unchanged and no downstream consumer needs to know it was synthesised. The spec is
    recorded on the loop so `runtime_reference_arrays` rebuilds the same arrays.
    """
    generation = trajectory.from_config(motion_config) if motion_config is not None else None
    if generation:
        motion = trajectory.generate(motion, **generation)
    loop = _effective_loop(motion, mode, stationary_s)
    if generation:
        loop['generation'] = generation
    return loop


def _framed(loop, motion):
    """Complete a one-shot loop with the frame bound every consumer slices on.

    A manifest may declare `mode: none` and nothing else, but the backend still needs the
    clip extent: it slices the runtime arrays to it and ends the episode on its last frame.
    """
    result = dict(loop)
    if result['mode'] != 'repeat':
        frames = len(motion.arrays['timestamps'])
        result.setdefault('start_frame', 0)
        result.setdefault('end_frame_exclusive', frames)
        result.setdefault('period_s', frames/float(motion.arrays['fps']))
    return result


def _effective_loop(motion, mode, stationary_s=0.0):
    loop = dict(motion.manifest['loop'])
    if mode == 'manifest':
        if loop['mode'] != 'repeat' or not loop.get('source_endpoint_included',False):
            return _with_stationary(_framed(loop,motion),motion,stationary_s)
        joint_error,position_error,orientation_error,duplicate = _seam(motion)
        if not duplicate:
            raise ValueError('Loop declares a duplicate source endpoint, but endpoint poses differ')
        loop['end_frame_exclusive'] = len(motion.arrays['timestamps'])-1
        return _with_stationary(loop,motion,stationary_s)
    if mode != 'repeat':
        raise ValueError(f'Unsupported motion loop mode: {mode}')
    if loop['mode'] == 'repeat':
        return _effective_loop(motion,'manifest',stationary_s)
    a = motion.arrays
    if len(a['timestamps']) < 2:
        raise ValueError('Closed loop requires at least two frames')
    joint_error,position_error,orientation_error,duplicate = _seam(motion)
    if joint_error > .01 or position_error > .005 or orientation_error > .01:
        raise ValueError('Reference is not a closed pose loop: '
                         f'joint={joint_error:.6f} rad, position={position_error:.6f} m, orientation={orientation_error:.6f} rad; '
                         'translated/turning seams require explicit reference transforms')
    count = len(a['timestamps'])-int(duplicate)
    period = (float(a['timestamps'][-1]-a['timestamps'][0]) if duplicate else count/float(a['fps']))
    result = {'mode':'repeat','start_frame':0,'end_frame_exclusive':count,
            'period_s':period, 'cycle_translation_w':[0,0,0],
            'cycle_yaw_rad':0., 'source_endpoint_included':duplicate,
            'runtime_velocity_source':'periodic pose derivatives', 'source':'motion.loop_mode override',
            'seam':{'max_joint_position_rad':joint_error,'max_body_position_m':position_error,
                    'max_body_orientation_rad':orientation_error,
                    'max_joint_velocity_difference_rad_s':float(np.abs(a['joint_vel'][-1]-a['joint_vel'][0]).max()),
                    'max_body_linear_velocity_difference_m_s':float(np.linalg.norm(a['body_lin_vel_w'][-1]-a['body_lin_vel_w'][0],axis=-1).max()),
                    'max_body_angular_velocity_difference_rad_s':float(np.linalg.norm(a['body_ang_vel_w'][-1]-a['body_ang_vel_w'][0],axis=-1).max())}}
    return _with_stationary(result,motion,stationary_s)


def _with_stationary(loop,motion,seconds):
    """Append a stationary hold to the cycle.

    On a closed loop the hold sits between cycles; on a one-shot clip it is the brief dwell
    the reference ends with, so the episode is still judged on the settled final pose
    rather than on the last frame of an accelerating motion.
    """
    result=dict(loop)
    fps=float(motion.arrays['fps'])
    frames=int(round(float(seconds)*fps))
    if not np.isclose(frames/fps,float(seconds),atol=1e-9,rtol=0):
        raise ValueError(f'motion.loop_stationary_s must align with the {fps:g} Hz reference grid')
    motion_frames=int(result['end_frame_exclusive'])
    result['motion_end_frame_exclusive']=motion_frames
    result['motion_period_s']=float(result['period_s'])
    result['stationary_s']=frames/fps
    result['stationary_frames']=frames
    result['end_frame_exclusive']=motion_frames+frames
    result['period_s']=float(result['period_s'])+frames/fps
    return result


def runtime_reference_arrays(motion, loop):
    """Return active arrays, rebuilding velocities for a closed periodic pose sequence."""
    generation = loop.get('generation')
    if generation:
        motion = trajectory.generate(motion, **generation)
    count = int(loop.get('motion_end_frame_exclusive',loop['end_frame_exclusive']))
    arrays = {key: np.asarray(value[:count]) if value.ndim and len(value) == len(motion.arrays['timestamps']) else np.asarray(value)
              for key,value in motion.arrays.items()}
    periodic = loop['mode'] == 'repeat'
    dt = 1.0/float(arrays['fps'])
    if periodic:
        arrays['joint_vel'] = derivative(arrays['joint_pos'].astype(np.float64),dt,True).astype(np.float32)
        arrays['body_lin_vel_w'] = derivative(arrays['body_pos_w'].astype(np.float64),dt,True).astype(np.float32)
        arrays['body_ang_vel_w'] = np.stack([
            angular_velocity(arrays['body_quat_w'][:,i].astype(np.float64),dt,True)
            for i in range(arrays['body_quat_w'].shape[1])],axis=1).astype(np.float32)
    hold=int(loop.get('stationary_frames',0))
    if hold:
        source_count=len(arrays['timestamps'])
        for key,value in list(arrays.items()):
            if value.ndim and len(value)==source_count:
                # A closed loop wraps onto its first pose; a one-shot clip dwells on its last.
                anchor = value[:1] if periodic else value[-1:]
                tail=np.repeat(anchor,hold,axis=0)
                if key in ('joint_vel','body_lin_vel_w','body_ang_vel_w'):
                    tail=np.zeros_like(tail)
                arrays[key]=np.concatenate((value,tail),axis=0)
        arrays['timestamps']=np.arange(source_count+hold,dtype=np.float64)*dt
    return arrays


def advance_frames(frames, count, periodic):
    return (frames+1) % count if periodic else (frames+1).clamp(max=count-1)
