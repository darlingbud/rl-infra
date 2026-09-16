"""Explicit closed-clip training loop, without modifying the source motion bundle."""
import numpy as np

from sim2real.motions.prepare import angular_velocity, derivative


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


def effective_loop(motion, mode, stationary_s=0.0):
    loop = dict(motion.manifest['loop'])
    if mode == 'manifest':
        if loop['mode'] != 'repeat' or not loop.get('source_endpoint_included',False):
            base = loop
            return _with_stationary(base,motion,stationary_s)
        joint_error,position_error,orientation_error,duplicate = _seam(motion)
        if not duplicate:
            raise ValueError('Loop declares a duplicate source endpoint, but endpoint poses differ')
        loop['end_frame_exclusive'] = len(motion.arrays['timestamps'])-1
        return _with_stationary(loop,motion,stationary_s)
    if mode != 'repeat':
        raise ValueError(f'Unsupported motion loop mode: {mode}')
    if loop['mode'] == 'repeat':
        return effective_loop(motion,'manifest',stationary_s)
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
    result=dict(loop)
    if result['mode'] != 'repeat':
        if seconds:
            raise ValueError('motion.loop_stationary_s requires a repeating motion')
        return result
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
    count = int(loop.get('motion_end_frame_exclusive',loop['end_frame_exclusive']))
    arrays = {key: np.asarray(value[:count]) if value.ndim and len(value) == len(motion.arrays['timestamps']) else np.asarray(value)
              for key,value in motion.arrays.items()}
    if loop['mode'] != 'repeat':
        return arrays
    dt = 1.0/float(arrays['fps'])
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
                tail=np.repeat(value[:1],hold,axis=0)
                if key in ('joint_vel','body_lin_vel_w','body_ang_vel_w'):
                    tail=np.zeros_like(tail)
                arrays[key]=np.concatenate((value,tail),axis=0)
        arrays['timestamps']=np.arange(source_count+hold,dtype=np.float64)*dt
    return arrays


def advance_frames(frames, count, periodic):
    return (frames+1) % count if periodic else (frames+1).clamp(max=count-1)
