"""Explicit closed-clip training loop, without modifying the source motion bundle."""
import numpy as np

from rl_infra.motions import generate as trajectory
from rl_infra.motions.prepare import angular_velocity, derivative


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
