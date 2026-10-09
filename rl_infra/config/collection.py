"""Validation of the shared, nominal data-collection contract."""
import math

SIGNAL_GROUPS = {'timing', 'reference', 'raw_feedback', 'policy_observation',
                 'command', 'base_state', 'foot_contact', 'reward_termination', 'hardware_status'}
METADATA = {'model_sha256', 'normalization_sha256', 'motion_hashes', 'resolved_config',
            'policy_interface', 'software_versions', 'hardware_calibration',
            'signal_sources_units_frames', 'clock_definitions', 'effective_randomization'}


def validate_collection(c):
    from rl_infra.config.runtime import check
    p = c.collection
    if not p.enabled:
        return
    check(p.schema_version == '1.0', 'collection.schema_version', 'unsupported version')
    check(p.robot_interface_id == c.robot.interface_id == 'go2-12dof-v1',
          'collection.robot_interface_id', 'Go2 collection requires the matching robot interface')
    check(p.backend in ('isaaclab', 'sdk_sim2sim', 'real'), 'collection.backend', 'unknown backend')
    check(math.isfinite(p.duration_s) and p.duration_s > 0, 'collection.duration_s', 'must be positive')
    check(bool(p.output_dir.strip()), 'collection.output_dir', 'must be nonempty')
    check(p.policy_every_steps == 1, 'collection.policy_every_steps', 'record every policy step')
    check(p.feedback_sampling == 'native', 'collection.feedback_sampling', 'do not synthesize feedback samples')
    check(p.missing_value == 'nan', 'collection.missing_value', 'missing measurements must not become zero')
    check(p.capture_pre_action and p.capture_post_physics_before_reset,
          'collection', 'both sample phases must be retained when available')
    for name, required in [('signal_groups', SIGNAL_GROUPS), ('metadata', METADATA)]:
        values = list(p[name])
        check(set(values) == required and len(values) == len(required),
              'collection.'+name, 'expected the complete unique diagnostic field groups')
    r = c.randomization
    check(not r.enabled and not r.capability.enabled, 'collection.randomization',
          'nominal diagnostics require DR, synthetic noise and reset perturbations disabled')
