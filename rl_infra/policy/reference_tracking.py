"""Inference export for the two-input G1 reference policy contract.

This artifact is not a lowlevel-runtime deployment package. The caller owns
history and reference feature construction according to the saved contract.
"""
import hashlib
import json
from pathlib import Path


def export_policy(policy, config, output):
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from rl_infra.config.tracking.validate import resolved_contract
    from rl_infra.environment.task.reference_tracking.robot import reference_robot
    from rl_infra.environment.robot.control import effective_reference_profile, is_reference_action, execution_clip
    profile = effective_reference_profile(config.robot,config.action)
    output = Path(output)
    if output.exists(): raise FileExistsError(output)
    contract = resolved_contract(config)
    from rl_infra.model.network.reference_tracking import Policy
    # Reconstruct the portable module instead of copying a compiled forward.
    # Preserve training RNG even though construction initializes temporary weights.
    with torch.random.fork_rng(devices=[]):
        actor = Policy(contract['actor_observation_dim'],contract['goal_dim'],
            hist=config.observation.history_length,num_joints=contract['joint_count'],z_dim=config.network.latent_dim,
            encoder_hidden=list(config.network.encoder_hidden),decoder_hidden=list(config.network.decoder_hidden),
            norm_options={'eps':config.normalization.epsilon,'max_count':config.normalization.max_count})
    actor.load_state_dict({k:v.detach().cpu() for k,v in policy.state_dict().items()},strict=True)
    actor.eval()
    generator = torch.Generator().manual_seed(5701)
    history = torch.randn(3,config.observation.history_length,contract['actor_observation_dim'],generator=generator)
    goal = torch.randn(3,contract['goal_dim'],generator=generator)
    with torch.no_grad():
        scripted = torch.jit.trace(actor,(history[:1],goal[:1]))
        scripted = torch.jit.freeze(scripted)
        expected = actor(history,goal)
        actual = scripted(history,goal)
        torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-5)
    output.mkdir(parents=True,exist_ok=False)
    try:
        scripted.save(str(output/'policy.pt'))
        restored = torch.jit.load(str(output/'policy.pt')).eval()
        with torch.no_grad(): torch.testing.assert_close(restored(history,goal),expected,atol=1e-6,rtol=1e-5)
        np.savez(output/'parity_samples.npz',history=history.numpy(),goal=goal.numpy(),raw_action=expected.numpy())
        interface = {'format':'tracking_two_input_v1','robot':config.robot.name,
            'history':{'shape':[None,config.observation.history_length,contract['actor_observation_dim']],
                       'order':'oldest_to_newest','reset':'repeat_first','owner':'caller'},
            'goal':{'shape':[None,contract['goal_dim']],'offsets':list(range(1,config.observation.future_frames+1)),
                    'clip_boundary':'clamp_to_last','frame_width':15+2*contract['joint_count'],
                    'joint_velocity_scale':config.observation.goal_joint_velocity_scale,
                    'fields':['heading_relative_root_position','heading_relative_rotation_6d','root_local_linear_velocity','root_local_angular_velocity','joint_position','scaled_joint_velocity']},
            'output':{'name':('raw_reference_residual' if is_reference_action(config.action.kind) else 'raw_action_mean'),
                      'shape':[None,contract['joint_count']]},
            'joint_names':list(config.robot.joint_names),'tracked_bodies':list(config.robot.tracked_bodies),
            'observation_reference_orientation':config.observation.reference_orientation,
            'tracking_semantics':'physical_tracking_v1',
            'state_semantics':{'coordinates':'right_handed_z_up','quaternion':'wxyz_local_to_world',
                               'velocities':'world_at_base_link_origin',
                               'keypoints':config.robot.keypoint_semantics},
            'control_dt':config.sim.control_dt,'normalization':'embedded_frozen_running_moments',
            'normalization_epsilon':config.normalization.epsilon,'noise_enabled':False,
            'normalization_metadata':{name:{'count':float(getattr(actor,name).count),
                'max_count':getattr(actor,name).max_count,'epsilon':getattr(actor,name).eps,
                'statistics_frozen_in_export':True} for name in ('obs_norm','goal_norm')},
            'action':{'kind':config.action.kind,'squash':config.action.squash,
                      'clip_target_to_limits':config.action.clip_target_to_limits,
                      'previous_action':config.action.previous_action,'calibration':'context_dq_additive_radians',
                      'clip':execution_clip(config.action),'default_q':profile['default_q'],
                      'scale':profile['action_scale'],
                      'nominal_pd':{k:profile[k] for k in ('kp','kd','effort')},
                      'reference_frame_offset':1 if is_reference_action(config.action.kind) else None,
                      'pd_target':('reference_q(t+dt) + context_dq + scale * clipped_raw_action'
                                   if is_reference_action(config.action.kind) else
                                   'default_q + context_dq + scale * clipped_raw_action')},
            'lowlevel_runtime_compatible':False,'real_robot_validated':False}
        (output/'policy_interface.json').write_text(json.dumps(interface,indent=2)+'\n')
        OmegaConf.save(config,output/'resolved_config.yaml')
        manifest = {'format':'tracking_torchscript','parity_max_abs_error':float((expected-actual).abs().max()),
                    'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir()}}
        (output/'export_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        return manifest
    except Exception:
        # Preserve a failed export for diagnosis; never make it look complete.
        (output/'export_error.json').write_text('{"status":"failed"}\n')
        raise
