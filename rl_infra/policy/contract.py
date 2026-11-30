"""Current policy metadata only; historical observation layouts are rejected."""
from rl_infra.learning.observation.spec import layout, widths, validate_observation, REFERENCE
from rl_infra.config.reward import tracking_names
from rl_infra.learning.action.scale import resolve_scale


def interface(config, joint_names, topology=None):
    validate_observation(config.observation)
    if topology is not None:
        links = topology['link_names']
        shapes = topology['shape_count']
        if not links or len(set(links)) != len(links) or type(shapes) is not int or shapes <= 0:
            raise ValueError('Invalid physical topology for Critic dimensions')
        if topology['shape_order'] not in (
                'PhysX articulation material-property index',
                'MuJoCo collision geom id'):
            raise ValueError('Unknown shape material ordering')
    sizes = widths(len(joint_names),len(config.robot.keybody_names),
                   len(topology['link_names']) if topology else 0,
                   topology['shape_count'] if topology else 0,len(config.observation.future_reference_offsets),
                   len(tracking_names(config.reward)),config.observation.future_reference_terms)
    obs = config.observation
    actor_layout = layout(obs,'actor',sizes)
    action_baseline = ('endpoint_reference' if config.action.kind == 'reference_residual'
                       else 'default_joint_pose')
    return {
        'schema_version':'2.0', 'joint_names':list(joint_names),
        'keybody_names':list(config.robot.keybody_names), 'physical_topology':topology,
        'policy_input':{'structure':'single_flat_tensor_v1',
                        'shape':['batch',actor_layout['dimension']],
                        'ordering':'configured_actor_terms_then_term_major_history',
                        'layout':actor_layout},
        'observations':{'actor':actor_layout,
                        'critic':layout(obs,'critic',sizes) if topology else None},
        'history':{'offsets':list(obs.history_offsets),'order':obs.history_order,
                   'layout':obs.history_layout,'reset_fill':obs.reset_fill},
        'reference':{'current_offset_steps':obs.reference_time_offset_steps,
                     'future_offsets':list(obs.future_reference_offsets),'fields':list(REFERENCE),
                     'future_fields':list(obs.future_reference_terms),
                     'future_layout':'step_major','horizon_s':config.task.episode_length_s,
                     'boundary':'clamp_episode_time_then_apply_clip_loop',
                     'action_target_offset_steps':1,'reward_target_offset_steps':1,
                     'sampling':'linear_positions_and_velocities; shortest_slerp_quaternion; left_contact'},
        'state_coordinates':{'quaternion':'wxyz_local_to_world','world_axes':'right_handed_z_up',
                             'root_origin':'base_link_origin','velocities':'world_at_base_link_origin',
                             'keypoint_semantics':config.robot.keypoint_semantics,
                             'keypoint_positions':{k:list(v) for k,v in config.robot.keypoint_positions.items()}},
        'control_dt':config.sim.dt*config.sim.decimation,
        'action':{'kind':config.action.kind,'scale':resolve_scale(config.action.scale,joint_names),'squash':config.action.squash,
                  'clip':config.action.clip,'clip_target_to_limits':config.action.clip_target_to_limits,
                  'baseline':action_baseline,
                  'standing_pose_source':'robot_definition',
                  'standing_joint_pos':list(config.robot.standing_joint_pos) if config.action.kind == 'default_pose_residual' else None,
                  'order':(['squash','clip_if_set'] if config.action.squash == 'tanh' else
                           (['clip_if_set'] if config.action.clip is not None else []))+[
                               'scale','add_'+action_baseline
                           ]+
                    (['soft_joint_limits'] if config.action.clip_target_to_limits else [])},
        'normalization':obs.normalization,
        'semantics':{'joint_pos':'absolute rad','joint_vel':'rad/s',
                     'last_action':('previous executed residual after squash and clipping; zero at reset' if config.action.previous_action == 'executed' else 'previous raw output before squash and scale; zero at reset'),
                     'gravity':'unit gravity in full base frame',
                     'keybody_positions_b':'R_base^T (p_keybody-p_base)',
                     'keybody_linear_velocities_b':'R_base^T v_keybody_world; not relative velocity',
                     'tracking_rewards':{'names':list(tracking_names(config.reward)),
                                         'values':'unweighted exponential kernels, no dt'},
                     'task_phase':'current clip phase normalized by clip period',
                      'materials':(
                          'each MuJoCo robot collision geom: one sliding coefficient mapped from '
                          'the PhysX robot/ground effective friction using the configured PhysX '
                          'combine rule; reported as equal static/dynamic, restitution=0; '
                          'world-floor friction stays nominal, self-contact calibration is not claimed'
                          if topology and topology['shape_order'] == 'MuJoCo collision geom id'
                          else 'each PhysX shape: static friction, dynamic friction, restitution'),
                     'actor_noise':'DR Gaussian noise before history insertion; Critic clean',
                     'reference_rotation_error_6d':
                         'Critic-only privileged [R(q_actual^-1*q_reference)x, R(q_actual^-1*q_reference)z]'},
    }


def validate_interface(config, saved, joint_names, *, topology=None):
    if saved.get('schema_version') != '2.0' or saved.get('physical_topology') is None:
        raise ValueError('Expected resolved current policy contract (schema 2.0)')
    # Offline callers can validate saved metadata without a simulator. Runtime
    # Critic restoration must supply actual topology: equal width is not enough
    # when link-mass or material channels have changed ordering.
    expected = interface(config,joint_names,topology if topology is not None else saved['physical_topology'])
    for key,value in expected.items():
        if saved.get(key) != value:
            raise ValueError('Policy interface/config mismatch: '+key)
