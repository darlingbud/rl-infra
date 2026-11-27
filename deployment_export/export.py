"""Export a Go2 policy to go2.action-package v1 with runtime.v3 observation inputs.

Two interface formats are supported:

* ``tracking_two_input_v1`` (SuperMimic): ``obs_hist`` + ``goal`` inputs.
* schema 2.0 (Mimic): one configured flat ``observation_history`` input.

The package uses SDK joint order. Model-order inputs use explicit joint_reorder
operations; model outputs are reordered by a fixed ONNX permutation.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from deployment_export.package_helpers import motion_parameters, identity_part
from deployment_export.publication import publish_package

SDK = [f'{leg}_{part}_joint' for leg in ('FR', 'FL', 'RR', 'RL') for part in ('hip', 'thigh', 'calf')]


def reorder(order, column_names):
    """Return column indices that turn ``column_names`` order into ``order``."""
    return [list(column_names).index(name) for name in order]


def load_interface(source):
    return json.loads((source/'policy_interface.json').read_text())


def validate_runtime_layout(fmt, observation):
    """Reject flat-policy layouts the v1 action runtime cannot construct."""
    if fmt == 'tracking_two_input_v1':
        return
    actor_history = list(observation.get('actor_history_terms') or [])
    if actor_history:
        raise ValueError(
            'Go2 action-package runtime does not support actor observation history; '
            'export a single-frame actor layout or use the offline TorchScript artifact')
    supported_terms = {
        'torso_ang_vel_b', 'torso_gravity_b', 'joint_pos', 'joint_vel',
        'last_action', 'reference_base_height', 'reference_base_lin_vel_b',
        'reference_base_ang_vel_b', 'reference_gravity_b', 'reference_joint_pos',
        'reference_yaw_error_sincos', 'reference_base_position_error_xy',
    }
    unsupported = set(observation.get('actor_terms') or []) - supported_terms
    if unsupported:
        raise ValueError(
            'Go2 action-package runtime does not support actor observation terms: '
            + ', '.join(sorted(unsupported))
            + '; use the offline TorchScript artifact')


def joint_ops(model_names):
    return [{'op_id': 'joint_reorder', 'version': 1,
             'params': {'source_order': SDK, 'target_order': list(model_names)}}]


def affine(offset, scale=1.0):
    return {'op_id': 'affine', 'version': 1, 'params': {'offset': offset, 'scale': scale}}


def quat_decode():
    return {'op_id': 'quaternion_decode', 'version': 1,
            'params': {'component_order': 'wxyz', 'normalization': 'normalize'}}


def rotate(frame, source=None, vector=None):
    params = {'from_frame': 'world', 'to_frame': frame, 'direction': 'inverse'}
    if source: params['quaternion_source'] = source
    if vector is not None: params['vector'] = vector
    return {'op_id': 'rotate_vector', 'version': 1, 'params': params}


def heading_delta():
    return {'op_id': 'reference_heading_position_delta', 'version': 1, 'params': {
        'anchor_position_source': 'anchor_reference.body_pos_w',
        'anchor_quaternion_source': 'anchor_reference.body_quat_w',
        'heading_method': 'projected_x_axis_eps', 'epsilon': 1e-9}}


def heading_rot6d():
    return {'op_id': 'reference_heading_rotation_6d', 'version': 1, 'params': {
        'anchor_quaternion_source': 'anchor_reference.body_quat_w', 'component_order': 'wxyz',
        'normalization': 'normalize', 'heading_method': 'projected_x_axis_eps',
        'epsilon': 1e-9, 'flatten_order': 'first_two_columns_row_major'}}


def yaw_error_sincos(target='reference.body_quat_w', component_order='wxyz'):
    """Target orientation relative to measured robot orientation, as ``[sin, cos]``.

    The term source must be the measured base quaternion (``robot.base_quat_w``).
    ``target`` is either a quaternion source (e.g. ``reference.body_quat_w`` or
    ``anchor_reference.body_quat_w``) or a scalar yaw source exposed as a goal
    parameter (e.g. ``parameter.target_yaw``).
    """
    params = ({'target_yaw_source': target} if target.startswith('parameter.')
              else {'target_quaternion_source': target})
    params.update(component_order=component_order, normalization='normalize')
    return {'op_id': 'yaw_error_sincos', 'version': 1, 'params': params}


def yaw_error_term(term_id='yaw_error', target='reference.body_quat_w'):
    return term(term_id, 'robot.base_quat_w', 2, [yaw_error_sincos(target)])


def term(term_id, source, width, operations=None):
    return {'id': term_id, 'source': source, 'output_width': width, 'operations': operations or []}


def wrap_onnx(path, permutation):
    """Append a Gather that maps model-order output columns to SDK order."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    model = onnx.load(str(path))
    old = model.graph.output[0].name
    model_order = old + '_model_order'
    for node in model.graph.node:
        for index, value in enumerate(node.output):
            if value == old:
                node.output[index] = model_order
    node = helper.make_node('Gather', [model_order, 'sdk_permutation'], [old], axis=1)
    model.graph.node.append(node)
    model.graph.initializer.append(numpy_helper.from_array(np.asarray(permutation, dtype=np.int64), 'sdk_permutation'))
    model.graph.output.pop()
    model.graph.output.append(helper.make_tensor_value_info(old, TensorProto.FLOAT, [1, 12]))
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def to_onnx(source, destination, interface):
    import torch
    policy = torch.jit.load(str(source/'policy.pt'), map_location='cpu').eval()
    fmt = interface.get('format')
    kwargs = dict(opset_version=17, dynamo=False, output_names=['raw_action_mean'])
    if fmt == 'tracking_two_input_v1':
        h, g = interface['history']['shape'], interface['goal']['shape']
        history = torch.zeros(1, h[1], h[2])
        goal = torch.zeros(1, g[1])
        torch.onnx.export(policy, (history, goal), str(destination),
                          input_names=['obs_hist', 'goal'],
                          dynamic_axes={'obs_hist': {0: 'batch'}, 'goal': {0: 'batch'}}, **kwargs)
        return [(1, h[1], h[2]), (1, g[1])]
    width = interface['observations']['actor']['dimension']
    torch.onnx.export(policy, (torch.zeros(1, width),), str(destination),
                      input_names=['observation_history'],
                      dynamic_axes={'observation_history': {0: 'batch'}}, **kwargs)
    return [(1, width)]


def load_reference(source, project_root, interface, config):
    """Return SDK-order reference arrays and fps/duration for the package."""
    if interface.get('format') == 'tracking_two_input_v1':
        manifest = Path(config.motion.manifest)
        npz = (project_root/manifest).parent/'motion.npz'
        bundle = np.load(npz, allow_pickle=False)
        model_names = [str(x) for x in bundle['joint_names']]
        idx = reorder(SDK, model_names)
        arrays = {k: bundle[k] for k in ('body_pos_w', 'body_quat_w', 'body_lin_vel_w', 'body_ang_vel_w')}
        arrays['joint_pos'] = bundle['joint_pos'][:, idx]
        arrays['joint_vel'] = bundle['joint_vel'][:, idx]
        fps = float(bundle['fps'])
    else:
        from rl_infra.validation.reference import select_trained_motion
        from rl_infra.environment.motion.loop import effective_loop, runtime_reference_arrays
        motion = select_trained_motion(config, interface, project_root)
        loop = effective_loop(motion, config.motion.loop_mode, config.motion.loop_stationary_s,
                              motion_config=config.motion)
        arrays = runtime_reference_arrays(motion, loop)
        model_names = [str(x) for x in arrays['joint_names']]
        idx = reorder(SDK, model_names)
        arrays = dict(arrays)
        arrays['joint_pos'] = arrays['joint_pos'][:, idx]
        arrays['joint_vel'] = arrays['joint_vel'][:, idx]
        fps = float(arrays['fps'])
    base = {k: np.asarray(arrays[k])[:, 0] for k in ('body_pos_w', 'body_quat_w', 'body_lin_vel_w', 'body_ang_vel_w')}
    return {'fps': fps, 'joint_pos': arrays['joint_pos'].astype('<f4'),
            'joint_vel': arrays['joint_vel'].astype('<f4'), **{k: v.astype('<f4') for k, v in base.items()}}


def robot_limits(project_root, config, model_names):
    path = project_root/'assets/robots/go2/isaaclab/asset_manifest.json'
    robot = json.loads(path.read_text())
    factor = float(getattr(config.robot, 'soft_joint_limit_factor', 0.9))
    names = list(model_names)
    lower, upper = target_bounds(robot, names, factor)
    idx = reorder(SDK, names)
    return [lower[i] for i in idx], [upper[i] for i in idx]


def target_bounds(robot, names, factor):
    if not np.isfinite(factor) or not 0 < factor <= 1:
        raise ValueError('Invalid soft joint limit factor')
    lower = np.array([robot['joints'][name]['lower'] for name in names])
    upper = np.array([robot['joints'][name]['upper'] for name in names])
    center, half = (lower + upper) / 2, (upper - lower) * factor / 2
    return (center - half).tolist(), (center + half).tolist()


def motion_document(action_id, version, display_name, frame_count):
    parameters, _ = motion_parameters(frame_count)
    return {'schema_version': 'go2.action-package.motion.v1',
            'identity': {'action_id': action_id, 'action_version': version,
                         'display_name': display_name, 'description': 'rl-infra export'},
            'parameters': parameters}


def export(source, output, project_root, action_id, version, display_name, *, contract_dir, verifier):
    identity_part(action_id)
    identity_part(version)
    source, output, project_root = Path(source).resolve(), Path(output).resolve(), Path(project_root).resolve()
    if output.exists():
        raise FileExistsError(output)
    interface = load_interface(source)
    config = OmegaConf.load(source/'resolved_config.yaml')
    fmt = interface.get('format')
    model_names = [str(x) for x in interface['joint_names']]
    validate_runtime_layout(fmt, config.observation)
    output.mkdir(parents=True)

    shutil.copy2(source/'policy.onnx', output/'policy.onnx') if (source/'policy.onnx').is_file() else None
    if not (output/'policy.onnx').is_file():
        to_onnx(source, output/'policy.onnx', interface)
    wrap_onnx(output/'policy.onnx', reorder(SDK, model_names))

    arrays = load_reference(source, project_root, interface, config)
    fields, frontend = [], {}
    for field, unit in (('body_pos_w', 'm'), ('body_quat_w', 'unit_quaternion'),
                        ('body_lin_vel_w', 'm/s'), ('body_ang_vel_w', 'rad/s'),
                        ('joint_pos', 'rad'), ('joint_vel', 'rad/s')):
        value = np.ascontiguousarray(arrays[field], dtype='<f4')
        if not value.flags.c_contiguous:
            raise ValueError(f'{field} is not C-contiguous')
        arrays[field] = value
        spec = {'name': field, 'key': field, 'dtype': '<f4', 'unit': unit,
                'frame': 'world' if field.startswith('body_') else 'joint'}
        if field.startswith('joint_'): spec['joint_names'] = SDK
        if field == 'body_quat_w': spec.update(component_order='wxyz', from_frame='ref_base', to_frame='world')
        fields.append(spec)

    if fmt == 'tracking_two_input_v1':
        default_q = [float(x) for x in interface['action']['default_q']]
        history = [
            term('joint_pos_relative', 'robot.joint_pos', 12, joint_ops(model_names) + [affine(default_q)]),
            term('joint_vel', 'robot.joint_vel', 12, joint_ops(model_names)),
            term('base_ang_vel_b', 'robot.base_ang_vel_b', 3),
            term('projected_gravity_b', 'robot.base_quat_w', 3, [quat_decode(), rotate('base', vector=[0, 0, -1])]),
            term('last_action', 'instance.last_raw_action', 12, joint_ops(model_names)),
        ]
        goal = [
            term('dp', 'reference.body_pos_w', 3, [heading_delta()]),
            term('rot6d', 'reference.body_quat_w', 6, [heading_rot6d()]),
            term('root_lin_vel_local', 'reference.body_lin_vel_w', 3, [rotate('ref_base', source='reference.body_quat_w')]),
            term('root_ang_vel_local', 'reference.body_ang_vel_w', 3, [rotate('ref_base', source='reference.body_quat_w')]),
            term('joint_pos', 'reference.joint_pos', 12, joint_ops(model_names)),
            term('joint_vel_scaled', 'reference.joint_vel', 12, joint_ops(model_names) + [affine(0.0, 0.1)]),
        ]
        inputs = [
            {'id': 'proprio_history', 'sampling': {'kind': 'history', 'offsets': list(range(-9, 1)),
                                                   'reset_fill': 'repeat_first'},
             'layout': 'frame_major', 'terms': history},
            {'id': 'future_goal', 'sampling': {'kind': 'reference_window', 'offsets': list(range(1, 11)),
                                               'boundary': 'clamp_segment_end'},
             'layout': 'frame_major', 'terms': goal},
        ]
        model = {'path': 'policy.onnx', 'inputs': [
            {'name': 'obs_hist', 'shape': [1, 10, 42], 'dtype': 'float32', 'observation': 'proprio_history'},
            {'name': 'goal', 'shape': [1, 390], 'dtype': 'float32', 'observation': 'future_goal'}],
            'output': {'name': 'raw_action_mean', 'shape': [1, 12], 'dtype': 'float32'}, 'recurrent': False}
        observation = {'source_conventions': {'robot_joint_order': SDK, 'robot_quaternion': {
            'component_order': 'wxyz', 'from_frame': 'base', 'to_frame': 'world'},
            'world_unit_gravity': [0, 0, -1]}, 'normalization': 'in_model', 'inputs': inputs}
        raw_scale = [float(x) for x in interface['action']['scale']]
        raw_kp = [float(x) for x in interface['action']['nominal_pd']['kp']]
        raw_kd = [float(x) for x in interface['action']['nominal_pd']['kd']]
        idx = reorder(SDK, model_names)
        scale, kp, kd = ([v[i] for i in idx] for v in (raw_scale, raw_kp, raw_kd))
        offset_steps = 0
    else:
        definitions = {
            'torso_ang_vel_b': ('robot.base_ang_vel_b', []),
            'torso_gravity_b': ('robot.base_quat_w', [quat_decode(), rotate('base', vector=[0, 0, -1])]),
            'joint_pos': ('robot.joint_pos', joint_ops(model_names)),
            'joint_vel': ('robot.joint_vel', joint_ops(model_names)),
            'last_action': ('instance.last_raw_action', joint_ops(model_names)),
            'reference_base_height': ('reference.body_pos_w', [{'op_id': 'select', 'version': 1, 'params': {'indices': [2]}}]),
            'reference_base_lin_vel_b': ('reference.body_lin_vel_w', [rotate('ref_base', source='reference.body_quat_w')]),
            'reference_base_ang_vel_b': ('reference.body_ang_vel_w', [rotate('ref_base', source='reference.body_quat_w')]),
            'reference_gravity_b': ('reference.body_quat_w', [quat_decode(), rotate('ref_base', vector=[0, 0, -1])]),
            'reference_joint_pos': ('reference.joint_pos', joint_ops(model_names)),
        }
        definitions['reference_yaw_error_sincos'] = ('robot.base_quat_w', [yaw_error_sincos()])
        definitions['reference_base_position_error_xy'] = ('odometry.base_pos_w', [
            {'op_id': 'base_position_error', 'version': 1, 'params': {
                'odometry_position_source': 'odometry.base_pos_w',
                'odometry_origin_source': 'odometry.origin_pos_w',
                'odometry_origin_yaw_source': 'odometry.origin_yaw',
                'reference_position_source': 'reference.body_pos_w',
                'reference_quaternion_source': 'reference.body_quat_w',
                'reference_origin_position_source': 'reference.origin_pos_w',
                'reference_origin_yaw_source': 'reference.origin_yaw',
                'heading_method': 'projected_x_axis_eps', 'epsilon': 1e-9}},
            {'op_id': 'select', 'version': 1, 'params': {'indices': [0, 1]}}])
        terms = [term(t['name'], definitions[t['name']][0], t['length'], definitions[t['name']][1])
                 for t in interface['observations']['actor']['terms']]
        inputs = [{'id': 'proprio', 'sampling': {'kind': 'history', 'offsets': [0], 'reset_fill': 'repeat_first'},
                   'layout': 'term_major', 'terms': terms}]
        model = {'path': 'policy.onnx', 'inputs': [
            {'name': 'observation_history', 'shape': [1, interface['observations']['actor']['dimension']], 'dtype': 'float32', 'observation': 'proprio'}],
            'output': {'name': 'raw_action_mean', 'shape': [1, 12], 'dtype': 'float32'}, 'recurrent': False}
        observation = {'source_conventions': {'robot_joint_order': SDK, 'robot_quaternion': {
            'component_order': 'wxyz', 'from_frame': 'base', 'to_frame': 'world'},
            'world_unit_gravity': [0, 0, -1]}, 'normalization': 'in_model', 'inputs': inputs}
        from rl_infra.environment.robot.gains import resolve_gain
        names = list(config.robot.joint_names)
        raw_scale = [float(x) for x in np.broadcast_to(resolve_gain(config.action.scale, names), (12,))]
        raw_kp = [float(x) for x in np.broadcast_to(resolve_gain(config.robot.stiffness, names), (12,))]
        raw_kd = [float(x) for x in np.broadcast_to(resolve_gain(config.robot.damping, names, allow_zero=True), (12,))]
        idx = reorder(SDK, config.robot.joint_names)
        scale, kp, kd = ([v[i] for i in idx] for v in (raw_scale, raw_kp, raw_kd))
        offset_steps = int(getattr(config.observation, 'reference_time_offset_steps', 1))

    lower, upper = robot_limits(project_root, config, model_names)
    dt = float(interface.get('control_dt', 0.02))
    frame_count = int(len(arrays['joint_pos']))
    _, bindings = motion_parameters(frame_count)
    runtime = {
        'schema_version': 'go2.policy.runtime.v3', 'robot': 'unitree_go2',
        'policy_type': 'finite_duration', 'parameter_bindings': bindings, 'model': model, 'observation': observation,
        'action': {'template': 'reference_pose_residual', 'joint_names': SDK,
                   'base': 'same_tick_reference.joint_pos', 'scale': scale,
                   'output_unit': 'rad', 'direction_sign': [1]*12, 'zero_offset': [0]*12,
                   'kp': kp, 'kd': kd, 'lower': lower, 'upper': upper, 'target_limit_behavior': 'none',
                   'dq': {'constant': [0]*12, 'unit': 'rad/s'}, 'tau': {'constant': [0]*12, 'unit': 'N*m'}},
        # start/end/repeat/duration 已由 parameter_bindings 提供，这里不能写固定值。
        'reference': {'kind': 'fixed_asset', 'fields': fields,
                      'asset': {'path': 'reference.npz'},
                      'playback': {},
                      'time': {'kind': 'uniform', 'fps': arrays['fps']},
                      # 训练在 reset 时用 RSI 把机器人放到参考位姿上（anchor=identity），
                      # 部署必须把参考首帧朝向对齐到实机初始朝向才能复现同一观测分布。
                      'alignment': 'start_pose',
                      'reference_time_offset_steps': offset_steps, 'future_reference_offsets': [],
                      'sampling': {'vector': 'linear', 'rotation': 'shortest_arc_slerp',
                                   'near_parallel_dot_threshold': .9995},
                      'end_sampling': 'clamp_last', 'loop': 'none'},
        'execution': {'policy_dt_s': dt, 'last_action_init': [0]*12, 'kind': 'finite',
                      'end_condition': 'reference_or_duration'},
        'safety': {'profile': 'standard'},

    }
    np.savez(output/'reference.npz', **{field['name']: arrays[field['name']] for field in fields})
    motion_json = motion_document(action_id, version, display_name, frame_count)
    (output/'runtime.json').write_text(json.dumps(runtime, ensure_ascii=False, indent=1)+'\n')
    (output/'motion.json').write_text(json.dumps(motion_json, ensure_ascii=False, indent=1)+'\n')
    return publish_package(output, contract_dir=contract_dir, verifier=verifier)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--action-id', required=True)
    parser.add_argument('--action-version', required=True)
    parser.add_argument('--display-name', default='动作导出')
    parser.add_argument('--contract-dir', type=Path, required=True)
    parser.add_argument('--verifier', type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(export(args.source, args.output, args.project_root, args.action_id,
                            args.action_version, args.display_name,
                            contract_dir=args.contract_dir, verifier=args.verifier), ensure_ascii=False, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
