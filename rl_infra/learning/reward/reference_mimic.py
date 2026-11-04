"""Existing Go2 Mimic kernels on a fully observable Warp/model transition.

Acceleration is the control-step velocity difference, and PD demand is evaluated
at the resulting state. Both physics and imagination use these same definitions;
these are not PhysX's cached final-substep acceleration/torque measurements.
"""
import torch

from rl_infra.environment.task.reference_tracking.rotations import mat_to_quat
from rl_infra.learning.reward.tracking import TrackingState, evaluate as zest_evaluate


def evaluate(mdp, state, frame, action, previous_action, previous_state, context, terms=False):
    if previous_state is None or context is None:
        raise ValueError('Go2 Mimic rewards require the pre-transition state and raw physical context')
    if mdp.zest_reward.zest.input_semantics == 'control_transition_v1':
        action = action.clamp(-mdp.imagination_action_clip,mdp.imagination_action_clip)
    reference = mdp.motion.ref_state(frame)
    def tracking(s):
        p, rotation, velocity, angular, q, qd = s
        bp, br, bv, _ = mdp.kin.forward(*s)
        return TrackingState(p, mat_to_quat(rotation), angular, velocity, q,
                             bp[:, 1:], mat_to_quat(br[:, 1:]), joint_vel=qd), bv[:, 1:]
    current, feet_velocity = tracking(state)
    target, _ = tracking(reference)
    act = mdp.reward_actuation
    n = mdp.num_joints
    baseline = mdp.motion.q[frame] if mdp.action_kind == 'reference_pose_scaled_residual' else mdp.default_q
    target_q = baseline + context[:, 1:1+n] + action * act['action_scale']
    if mdp.zest_reward.zest.input_semantics == 'control_transition_v1':
        from .control_transition import evaluate_transition
        reward, weighted, _ = evaluate_transition(current,target,action,previous_action,
            previous_state[5],target_q,act['kp'],act['kd'],act['effort'],mdp.soft_lo,mdp.soft_hi,
            mdp.zest_reward,mdp.reward_dt,execution_clip=mdp.imagination_action_clip)
        return (reward,weighted) if terms else reward
    torque = act['kp'] * (target_q-state[4]) - act['kd']*state[5]
    acceleration = (state[5]-previous_state[5])/mdp.reward_dt
    reward, weighted, _ = zest_evaluate(current, target, action, previous_action,
        acceleration, torque, mdp.soft_lo, mdp.soft_hi, -act['effort'], act['effort'],
        mdp.termination(state, frame), mdp.zest_reward, mdp.reward_dt,
        foot_velocity_w=feet_velocity, contact_force_w=torch.zeros_like(feet_velocity))
    return (reward, weighted) if terms else reward
