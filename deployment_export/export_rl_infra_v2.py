"""Export the stateless 64D Mimic subset to go2.policy.package.v4.

Run with the training Python environment and --project-root. No SSH, simulator,
robot IO or arbitrary Python-to-C++ conversion is performed by this bridge.
"""
import argparse
import json
from pathlib import Path
import shutil

from deployment_export.package_helpers import archive_package, freeze_motion, identity_part, read_json, sha, write_json
from rl_infra.policy.parity import check_parity


def op(name, **params):
    return {'op_id': name, 'version': 1, 'params': params}


def mimic_parameters(frame_count):
    """Generate frontend defaults and runtime consumers from the same definition."""
    definitions = [
        ('start', 2, 'frame', 0, 'reference.playback.start_frame',
         '参考片段起始帧，0 表示首帧；须满足 0 <= start < end <= frame_count'),
        ('end', 2, 'frame', frame_count, 'reference.playback.end_frame',
         '参考片段右侧开边界，不包含该帧；默认使用参考资产帧数 frame_count'),
        ('duration', 3, 's', 0.0, 'execution.duration_s',
         '目标总执行时长；0 自动取片段时长×loop；正值须至少覆盖一次片段，播放结束后保持末尾参考补足'),
        ('loop', 2, '1', 1, 'reference.playback.repeat_count',
         '片段计划播放次数，整数且至少为 1；循环接缝不自动平滑')]
    parameters, bindings = [], []
    for name, kind, unit, default, target, description in definitions:
        value_key = 'integer_value' if kind == 2 else 'double_value'
        parameter = {'name': name, 'type': kind, 'unit': unit, 'description': description,
                     'required': False, 'has_default': True,
                     'default_value': {'type': kind, value_key: default}}
        if name in ('start', 'end', 'loop'):
            lower, upper = {'start': (0, frame_count - 1), 'end': (1, frame_count),
                            'loop': (1, 10000)}[name]
            parameter['integer_range'] = {'from_value': lower, 'to_value': upper, 'step': 1}
        else:
            parameter['floating_point_range'] = {'from_value': 0.0, 'to_value': 3600.0, 'step': 0.0}
        parameters.append(parameter)
        bindings.append({'name': name, 'type': kind, 'target': target})
    return parameters, bindings


def target_bounds(robot, names, factor):
    """Match training's soft joint limits, including when target clipping is disabled."""
    import numpy as np
    if not np.isfinite(factor) or not 0 < factor <= 1:
        raise ValueError('Invalid training soft_joint_limit_factor')
    lower = np.array([robot['joints'][name]['lower'] for name in names])
    upper = np.array([robot['joints'][name]['upper'] for name in names])
    center, half = (lower + upper) / 2, (upper - lower) * factor / 2
    return (center - half).tolist(), (center + half).tolist()


def validate_model(session, samples_path):
    """Check actual ONNX IO and the training export's numerical fixtures."""
    import numpy as np
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError('Expected one model input and one model output')
    model_in, model_out = inputs[0], outputs[0]
    for value, width in ((model_in, 64), (model_out, 12)):
        if (value.type != 'tensor(float)' or len(value.shape) != 2
                or value.shape[1] != width
                or (isinstance(value.shape[0], int) and value.shape[0] != 1)):
            raise ValueError('Unsupported ONNX IO; expected float32 [1,64] -> [1,12]')
    with np.load(samples_path, allow_pickle=False) as samples:
        observations, actions = samples['observations'], samples['actions']
        if (observations.dtype != np.float32 or actions.dtype != np.float32
                or observations.ndim != 2 or observations.shape[1] != 64
                or actions.shape != (len(observations), 12) or not len(observations)
                or not np.isfinite(observations).all() or not np.isfinite(actions).all()):
            raise ValueError('Invalid source parity samples')
        # Runtime batch is always one, even if the source model accepts dynamic batches.
        for row, expected in zip(observations, actions):
            actual = session.run([model_out.name], {model_in.name: row[None]})[0]
            if actual.shape != (1, 12) or not np.isfinite(actual).all():
                raise ValueError('Invalid ONNX action')
            check_parity(actual[0], expected)
    return model_in, model_out


def validate_static_standby(arrays, loop, terminate_at_motion_end):
    import numpy as np
    if terminate_at_motion_end or loop['mode'] not in ('none', 'repeat'):
        raise ValueError('Static standby requires non-terminating training and a supported loop')
    for field in ('body_pos_w', 'body_quat_w', 'joint_pos'):
        values = arrays[field]
        if not np.isfinite(values).all() or not np.array_equal(values, np.broadcast_to(values[:1], values.shape)):
            raise ValueError(f'Static standby reference is moving or nonfinite: {field}')
    for field in ('body_lin_vel_w', 'body_ang_vel_w', 'joint_vel'):
        if np.any(arrays[field] != 0):
            raise ValueError(f'Static standby reference has nonzero velocity: {field}')
    if loop['mode'] == 'repeat':
        if any(loop['cycle_translation_w']) or loop['cycle_yaw_rad'] != 0:
            raise ValueError('Static standby loop must not accumulate displacement')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Existing verified ONNX export')
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--action-id', required=True)
    parser.add_argument('--action-version', required=True)
    parser.add_argument('--static-standby', action='store_true',
                        help='Continuous standby only when every reference pose is identical and all velocities are zero')
    parser.add_argument('--display-name', default='动作导出示例')
    args = parser.parse_args(argv)
    result = export_package(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def export_package(args):
    """Build one package from parsed CLI options; never initialize robot IO."""
    import numpy as np
    import onnxruntime as ort
    from omegaconf import OmegaConf
    from rl_infra.config.schema import Experiment
    from rl_infra.validation.reference import select_trained_motion
    from rl_infra.environment.robot.gains import resolve_gain
    from rl_infra.policy.contract import validate_interface
    from rl_infra.environment.motion.loop import effective_loop, runtime_reference_arrays

    source, output = args.source.resolve(), args.output.resolve()
    identity_part(args.action_id); identity_part(args.action_version)
    if output.exists():
        raise FileExistsError(output)
    archive = output.parent / (args.action_id + '-' + args.action_version + '.go2pkg.zip')
    if archive.exists() or Path(str(archive) + '.sha256').exists():
        raise FileExistsError(archive)
    source_manifest = read_json(source / 'export_manifest.json')
    required = {'policy.onnx', 'resolved_config.yaml', 'policy_interface.json', 'parity_samples.npz'}
    if source_manifest.get('format') != 'onnx' or not required.issubset(source_manifest.get('files', {})):
        raise ValueError('Expected a complete ONNX training export')
    for name, digest in source_manifest['files'].items():
        if Path(name).name != name or (source / name).is_symlink() or sha(source / name) != digest:
            raise ValueError('Source ONNX export inventory mismatch')
    c = OmegaConf.merge(OmegaConf.structured(Experiment), OmegaConf.load(source / 'resolved_config.yaml'))
    interface = read_json(source / 'policy_interface.json')
    validate_interface(c, interface, interface['joint_names'])
    motion = select_trained_motion(c, interface, args.project_root.resolve())
    loop = effective_loop(motion, c.motion.loop_mode, c.motion.loop_stationary_s, motion_config=c.motion)
    arrays = runtime_reference_arrays(motion, loop)
    if args.static_standby:
        validate_static_standby(arrays, loop, c.task.terminate_at_motion_end)
    robot_path = args.project_root.resolve() / c.sim.robot.models.isaaclab.asset_manifest
    if sha(robot_path) != interface['asset_manifest_sha256']:
        raise ValueError('Robot asset differs from training snapshot')
    robot = read_json(robot_path)
    names = interface['joint_names']
    sdk_order = [f'{leg}_{part}_joint' for leg in ('FR', 'FL', 'RR', 'RL') for part in ('hip', 'thigh', 'calf')]
    expected_terms = [('torso_ang_vel_b', 3), ('torso_gravity_b', 3), ('joint_pos', 12), ('joint_vel', 12),
                      ('last_action', 12), ('reference_base_height', 1), ('reference_base_lin_vel_b', 3),
                      ('reference_base_ang_vel_b', 3), ('reference_gravity_b', 3), ('reference_joint_pos', 12)]
    actual_terms = interface['observations']['actor']['terms']
    if (names != sdk_order or interface['schema_version'] != '2.0'
            or [(x['name'], x['length']) for x in actual_terms] != expected_terms
            or any(x['history_offsets'] is not None for x in actual_terms)
            or list(c.observation.actor_history_terms) or list(c.observation.future_reference_offsets)
            or list(c.observation.history_offsets) != [0]
            or c.action.kind != 'reference_residual' or c.action.clip is not None
            or interface['action']['baseline'] != 'endpoint_reference'
            or interface['action']['clip_target_to_limits'] != c.action.clip_target_to_limits
            or interface['normalization'] != 'running'
            or c.motion.chain != 'none' or c.task.provider != 'reference_tracking'
            or (not args.static_standby and loop['mode'] != 'none')
            or interface['reference']['action_target_offset_steps'] != c.observation.reference_time_offset_steps
            or (not args.static_standby and not c.task.terminate_at_motion_end)):
        raise ValueError('Training semantics outside supported stateless reference-residual subset')
    offset = 0
    for entry in actual_terms:
        if entry['offset'] != offset or entry['width_per_frame'] != entry['length']:
            raise ValueError('Actor offsets inconsistent')
        offset += entry['length']
    if offset != 64:
        raise ValueError('Expected 64D actor')
    dt = float(c.sim.dt * c.sim.decimation)
    duration = float(interface['reference']['horizon_s'])
    fps = float(arrays['fps'])
    if (dt != interface['control_dt'] or not .002 <= dt <= 1.
            or duration != c.task.episode_length_s
            or not (0 < duration and (len(arrays['joint_pos']) - 1) / fps <= duration <= len(arrays['joint_pos']) / fps)):
        raise ValueError('Inconsistent training timing')
    if arrays['joint_names'].tolist() != names:
        raise ValueError('Reference names must match actual array columns; no relabeling')
    body_names = arrays['body_names'].tolist()
    base_index = body_names.index(motion.manifest['base_body_name'])
    lower, upper = target_bounds(robot, names, c.robot.soft_joint_limit_factor)
    def gain(value, allow_zero=False):
        return np.broadcast_to(resolve_gain(value, names, allow_zero=allow_zero), (12,)).astype(np.float32)
    kp, kd, scale = gain(c.robot.stiffness), gain(c.robot.damping, True), gain(c.action.scale)
    options = ort.SessionOptions(); options.intra_op_num_threads = 1; options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(source / 'policy.onnx'), options, providers=['CPUExecutionProvider'])
    model_in, model_out = validate_model(session, source / 'parity_samples.npz')
    output.mkdir(parents=True)
    (output / 'assets').mkdir()
    shutil.copy2(source / 'policy.onnx', output / 'policy.onnx')
    reference = {}
    fields = []
    frontend = {}
    for field, unit in [('body_pos_w', 'm'), ('body_quat_w', 'unit_quaternion'),
                        ('body_lin_vel_w', 'm/s'), ('body_ang_vel_w', 'rad/s'),
                        ('joint_pos', 'rad'), ('joint_vel', 'rad/s')]:
        original = arrays[field]
        array = original[:, base_index] if field.startswith('body_') else original
        reference[field] = np.ascontiguousarray(array, dtype='<f4')
        base_name = field.replace('body_', 'base_') if field.startswith('body_') else field
        path = f'assets/{base_name}.npy'
        np.save(output / path, reference[field], allow_pickle=False)
        spec = {'name': field, 'path': path, 'dtype': '<f4', 'shape': list(reference[field].shape), 'unit': unit,
                'frame': 'world' if field.startswith('body_') else 'joint'}
        if field.startswith('joint_'): spec['joint_names'] = names
        if field == 'body_quat_w': spec.update(component_order='wxyz', from_frame='ref_base', to_frame='world')
        fields.append(spec)
        frontend[base_name] = path
        if field.startswith('body_'):
            full_path = f'assets/{field}.npy'
            np.save(output / full_path, np.ascontiguousarray(original, dtype='<f4'), allow_pickle=False)
            frontend[field] = full_path
    reorder = op('joint_reorder', source_order=names, target_order=names)
    decode = op('quaternion_decode', component_order='wxyz', normalization='normalize')
    def rotation(frame, **extra):
        return op('rotate_vector', from_frame='world', to_frame=frame, direction='inverse', **extra)
    definitions = {
        'torso_ang_vel_b': ('robot.base_ang_vel_b', []),
        'torso_gravity_b': ('robot.base_quat_w', [decode, rotation('base', vector=[0, 0, -1])]),
        'joint_pos': ('robot.joint_pos', [reorder]), 'joint_vel': ('robot.joint_vel', [reorder]),
        'last_action': ('instance.last_raw_action', []),
        'reference_base_height': ('reference.body_pos_w', [op('select', indices=[2])]),
        'reference_base_lin_vel_b': ('reference.body_lin_vel_w', [rotation('ref_base', quaternion_source='reference.body_quat_w')]),
        'reference_base_ang_vel_b': ('reference.body_ang_vel_w', [rotation('ref_base', quaternion_source='reference.body_quat_w')]),
        'reference_gravity_b': ('reference.body_quat_w', [decode, rotation('ref_base', vector=[0, 0, -1])]),
        'reference_joint_pos': ('reference.joint_pos', [reorder])}
    terms = [{'id': name, 'source': definitions[name][0], 'output_width': width,
              'operations': definitions[name][1], 'history': {'offsets': [0], 'reset_fill': 'repeat_first'}}
             for name, width in expected_terms]
    role = 'standby' if args.static_standby else 'motion'
    motion_json = {'schema_version': 'go2.policy.motion.v3', 'package_format': 'go2.policy.package.v4',
                  'identity': {'action_id': args.action_id, 'action_version': args.action_version,
                               'display_name': args.display_name, 'description': 'rl-infra 导出；native 数值与实机验收另行执行',
                               'role': role},
                  'parameters': []}
    runtime = {'schema_version': 'go2.policy.runtime.v2', 'robot': 'unitree_go2',
               'identity': {'action_id': args.action_id, 'action_version': args.action_version, 'role': role},
               'parameter_bindings': [],
               'model': {'path': 'policy.onnx', 'input': {'name': model_in.name, 'shape': [1, 64], 'dtype': 'float32'},
                         'output': {'name': model_out.name, 'shape': [1, 12], 'dtype': 'float32'}, 'recurrent': False},
               'observation': {'source_conventions': {'robot_joint_order': names, 'model_input_joint_order': names,
                                  'robot_quaternion': {'component_order': 'wxyz', 'from_frame': 'base', 'to_frame': 'world'},
                                  'world_unit_gravity': [0, 0, -1]}, 'terms': terms, 'layout': 'term_major',
                               'current_term_ids': [], 'normalization': 'in_model'},
               'action': {'template': 'reference_pose_residual', 'joint_names': names,
                          'base': 'same_tick_reference.joint_pos', 'squash': c.action.squash,
                          'scale': scale.tolist(), 'output_unit': 'rad', 'direction_sign': [1] * 12,
                          'zero_offset': [0] * 12, 'kp': kp.tolist(), 'kd': kd.tolist(), 'lower': lower, 'upper': upper,
                          'target_limit_behavior': 'clip' if c.action.clip_target_to_limits else 'none',
                          'dq': {'constant': [0] * 12, 'unit': 'rad/s'}, 'tau': {'constant': [0] * 12, 'unit': 'N*m'}},
               'reference': {'kind': 'fixed_asset', 'fields': fields,
                             'time': {'kind': 'uniform', 'fps': fps, 'duration_s': duration},
                             'reference_time_offset_steps': c.observation.reference_time_offset_steps,
                             'future_reference_offsets': [], 'sampling': {'vector': 'linear', 'rotation': 'shortest_arc_slerp',
                             'near_parallel_dot_threshold': .9995}, 'end_sampling': 'clamp_last', 'loop': 'none'},
               'execution': {'policy_dt_s': dt, 'last_action_init': [0] * 12,
                             'kind': 'continuous' if args.static_standby else 'finite',
                             'end_condition': 'none' if args.static_standby else 'reference_or_duration',
                             'duration_s': 0},
               'annotations': {'bridge_scope': 'explicit_rl_infra_stateless_64d_reference_residual_subset',
                               'source_training_target_clipping': bool(c.action.clip_target_to_limits),
                               'pd_target_range_policy': 'preserve training targets; URDF ranges are actual-position diagnostics, not PD target bounds',
                               'frontend_reference': {'fps': fps, 'joint_names': names, 'body_names': body_names,
                                   'base_body_name': motion.manifest['base_body_name'], 'component_order': 'wxyz',
                                   'rotation_direction': 'local_to_world', 'fields': frontend}}}
    if not args.static_standby:
        # Defaults preserve full-reference one-shot playback; the upper layer
        # fills them from motion.json before sending a complete runtime request.
        frame_count = len(reference['joint_pos'])
        motion_json['reference'] = {'fps': fps, 'frame_count': frame_count}
        motion_json['parameters'], runtime['parameter_bindings'] = mimic_parameters(frame_count)
        runtime['policy_type'] = 'mimic'
        # A bound slot cannot also contain an internal literal/default.
        del runtime['execution']['duration_s']
    if args.static_standby:
        # Repeated static training reference and an explicitly held reference
        # give identical observations/targets, including after episode horizon.
        runtime['reference']['clock'] = {'kind': 'hold', 'time_s': 0.}
        runtime['startup_pose'] = {'q': reference['joint_pos'][0].tolist(), 'joint_names': names}
        runtime['annotations']['static_standby'] = {
            'training_loop': loop['mode'],
            'all_reference_poses_identical': True, 'all_reference_velocities_zero': True,
            'mapping': 'static repeated reference equals held reference; policy inference remains live',
            'hardware_accepted': False}
    write_json(output / 'motion.json', motion_json)
    write_json(output / 'runtime.json', runtime)
    package_digest = freeze_motion(output)
    archive_sha = archive_package(output, archive)
    return {'package': str(output), 'motion_sha256': package_digest,
                      'archive': str(archive), 'archive_sha256': archive_sha,
                      'source_model_parity': 'passed',
                      'model_parity': 'not_run', 'cpp_runtime_parity': 'not_run',
                      'simulation': 'not_run', 'hardware': 'not_run'}


if __name__ == '__main__':
    main()
