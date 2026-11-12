"""Export a Go2 policy to go2.policy.package.v4 with runtime.v3 observation inputs.

Two interface formats are supported:

* ``tracking_two_input_v1`` (SuperMimic): ``obs_hist`` + ``goal`` inputs.
* schema 2.0 (Mimic): one 64-D ``observation_history`` input.

The package boundary is always SDK joint order. Model-order inputs are reordered by
``joint_reorder`` operations; model-order outputs are wrapped with a fixed permutation
inside the ONNX graph, because the runtime contract has no action-side reorder.
"""
import argparse
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from deployment_export.package_helpers import archive_package, freeze_motion

SDK = [f'{leg}_{part}_joint' for leg in ('FR', 'FL', 'RR', 'RL') for part in ('hip', 'thigh', 'calf')]


def reorder(order, column_names):
    """Return column indices that turn ``column_names`` order into ``order``."""
    return [list(column_names).index(name) for name in order]


def load_interface(source):
    return json.loads((source/'policy_interface.json').read_text())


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
    width = len(interface['observations']['actor']['terms']) and 64
    torch.onnx.export(policy, (torch.zeros(1, 64),), str(destination),
                      input_names=['observation_history'],
                      dynamic_axes={'observation_history': {0: 'batch'}}, **kwargs)
    return [(1, 64)]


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
    from deployment_export.export_rl_infra_v2 import target_bounds
    path = project_root/'assets/robots/go2/isaaclab/asset_manifest.json'
    robot = json.loads(path.read_text())
    factor = float(getattr(config.robot, 'soft_joint_limit_factor', 0.9))
    names = list(model_names)
    lower, upper = target_bounds(robot, names, factor)
    idx = reorder(SDK, names)
    return [lower[i] for i in idx], [upper[i] for i in idx]


def export(source, output, project_root, action_id, version, display_name):
    source, output, project_root = Path(source).resolve(), Path(output).resolve(), Path(project_root).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    (output/'assets').mkdir()
    interface = load_interface(source)
    config = OmegaConf.load(source/'resolved_config.yaml')
    fmt = interface.get('format')
    model_names = [str(x) for x in interface['joint_names']]

    shutil.copy2(source/'policy.onnx', output/'policy.onnx') if (source/'policy.onnx').is_file() else None
    if not (output/'policy.onnx').is_file():
        to_onnx(source, output/'policy.onnx', interface)
    wrap_onnx(output/'policy.onnx', reorder(SDK, model_names))

    arrays = load_reference(source, project_root, interface, config)
    fields, frontend = [], {}
    for field, unit in (('body_pos_w', 'm'), ('body_quat_w', 'unit_quaternion'),
                        ('body_lin_vel_w', 'm/s'), ('body_ang_vel_w', 'rad/s'),
                        ('joint_pos', 'rad'), ('joint_vel', 'rad/s')):
        path = f'assets/{field.replace("body_", "base_")}.npy'
        value = np.ascontiguousarray(arrays[field], dtype='<f4')
        if not value.flags.c_contiguous:
            raise ValueError(f'{field} is not C-contiguous')
        np.save(output/path, value, allow_pickle=False)
        arrays[field] = value
        spec = {'name': field, 'path': path, 'dtype': '<f4', 'shape': list(arrays[field].shape), 'unit': unit,
                'frame': 'world' if field.startswith('body_') else 'joint'}
        if field.startswith('joint_'): spec['joint_names'] = SDK
        if field == 'body_quat_w': spec.update(component_order='wxyz', from_frame='ref_base', to_frame='world')
        fields.append(spec)
        frontend[path.split('/')[-1].replace('.npy', '')] = path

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
        terms = [term(t['name'], definitions[t['name']][0], t['length'], definitions[t['name']][1])
                 for t in interface['observations']['actor']['terms']]
        inputs = [{'id': 'proprio', 'sampling': {'kind': 'history', 'offsets': [0], 'reset_fill': 'repeat_first'},
                   'layout': 'term_major', 'terms': terms}]
        model = {'path': 'policy.onnx', 'inputs': [
            {'name': 'observation_history', 'shape': [1, 64], 'dtype': 'float32', 'observation': 'proprio'}],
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
    runtime = {
        'schema_version': 'go2.policy.runtime.v3', 'robot': 'unitree_go2',
        'identity': {'action_id': action_id, 'action_version': version, 'role': 'motion'},
        'policy_type': 'mimic', 'parameter_bindings': [], 'model': model, 'observation': observation,
        'action': {'template': 'reference_pose_residual', 'joint_names': SDK,
                   'base': 'same_tick_reference.joint_pos', 'squash': 'none', 'scale': scale,
                   'output_unit': 'rad', 'direction_sign': [1]*12, 'zero_offset': [0]*12,
                   'kp': kp, 'kd': kd, 'lower': lower, 'upper': upper, 'target_limit_behavior': 'none',
                   'dq': {'constant': [0]*12, 'unit': 'rad/s'}, 'tau': {'constant': [0]*12, 'unit': 'N*m'}},
        'reference': {'kind': 'fixed_asset', 'fields': fields,
                      'time': {'kind': 'uniform', 'fps': arrays['fps'],
                               'duration_s': float(len(arrays['joint_pos'])/arrays['fps'])},
                      'reference_time_offset_steps': offset_steps, 'future_reference_offsets': [],
                      'sampling': {'vector': 'linear', 'rotation': 'shortest_arc_slerp',
                                   'near_parallel_dot_threshold': .9995},
                      'end_sampling': 'clamp_last', 'loop': 'none',
                      'playback': {'start_frame': 0, 'end_frame': int(len(arrays['joint_pos'])),
                                   'repeat_count': 1}},
        'execution': {'policy_dt_s': dt, 'last_action_init': [0]*12, 'kind': 'finite',
                      'end_condition': 'reference_or_duration',
                      'duration_s': float(len(arrays['joint_pos'])/arrays['fps'])},
        'safety': {'profile': 'standard'},
        'annotations': {'bridge_scope': 'rl_infra runtime.v3 contract',
                        'model_joint_order': model_names,
                        'frontend_reference': {'fps': arrays['fps'], 'joint_names': SDK,
                                               'component_order': 'wxyz', 'fields': frontend}},
    }
    motion_json = {'schema_version': 'go2.policy.motion.v3', 'package_format': 'go2.policy.package.v4',
                   'identity': {'action_id': action_id, 'action_version': version,
                                'display_name': display_name, 'description': 'rl-infra 导出', 'role': 'motion'},
                   'parameters': [], 'reference': {'fps': arrays['fps'], 'frame_count': len(arrays['joint_pos'])}}
    (output/'runtime.json').write_text(json.dumps(runtime, ensure_ascii=False, indent=1)+'\n')
    (output/'motion.json').write_text(json.dumps(motion_json, ensure_ascii=False, indent=1)+'\n')
    freeze_motion(output)
    archive = output.parent/f'{action_id}-{version}.go2pkg.zip'
    archive_package(output, archive)
    return {'package': str(archive), 'directory': str(output), 'format': fmt}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--action-id', required=True)
    parser.add_argument('--action-version', required=True)
    parser.add_argument('--display-name', default='动作导出')
    args = parser.parse_args(argv)
    print(json.dumps(export(args.source, args.output, args.project_root, args.action_id,
                            args.action_version, args.display_name), ensure_ascii=False, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
