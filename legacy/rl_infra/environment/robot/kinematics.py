"""Read-only URDF FK and reference compatibility checks, using NumPy only."""
import os
import xml.etree.ElementTree as ET

import numpy as np

from rl_infra.environment.motion.validation import require

# forward() 在部署控制步里每步都会被调用一次（足端位置），而 ET.parse 一次解析
# 16 个关节的 URDF 要 ~18 ms，占满 30 Hz 控制周期的 60%。这里按 (路径, mtime, size)
# 缓存解析结果：换文件或文件被改动会自动失效，运行时零解析开销。
_JOINT_CACHE = {}
_JOINT_CACHE_MAX = 4


def cached_joints(path):
    stat = os.stat(path)
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    joints = _JOINT_CACHE.get(key)
    if joints is None:
        joints = ET.parse(path).getroot().findall('joint')
        if len(_JOINT_CACHE) >= _JOINT_CACHE_MAX:
            _JOINT_CACHE.clear()
        _JOINT_CACHE[key] = joints
    return joints


# FK 计划缓存：forward() 每控制步调用一次，原实现每步都要重解析、反复重试未解析的关节
# （实测 origin() 被调 41 次、axis_rotation() 135 次，关节只有 16 个），单次 ~0.6 ms。
# 预解析成按拓扑排好序的常量表后，每步只剩 16 次小矩阵乘。
_PLAN_CACHE = {}


def fk_plan(path, joint_names):
    stat = os.stat(path)
    key = (str(path), stat.st_mtime_ns, stat.st_size, tuple(joint_names))
    plan = _PLAN_CACHE.get(key)
    if plan is not None:
        return plan
    columns = {name: i for i, name in enumerate(joint_names)}
    pending = {}
    for joint in cached_joints(path):
        child = joint.find('child').get('link')
        axis = joint.find('axis')
        revolute = joint.get('type') == 'revolute'
        if not revolute:
            require(joint.get('type') == 'fixed','fk.joint','unsupported joint type')
            axis_vector = None
        else:
            axis_vector = np.fromstring(axis.get('xyz','1 0 0') if axis is not None else '1 0 0',sep=' ')
            axis_vector = axis_vector / np.linalg.norm(axis_vector)   # 预先归一化，每步不再算
        pending[child] = (joint.find('parent').get('link'), origin(joint), axis_vector,
                          columns[joint.get('name')] if revolute else None)
    ordered = []
    while pending:
        ready = [child for child,(parent,*_) in pending.items() if parent not in pending]
        require(ready,'fk.topology','disconnected or cyclic joint tree')
        for child in ready:
            parent, (xyz, rotation), axis_vector, column = pending.pop(child)
            ordered.append((child, parent, np.asarray(xyz, dtype=np.float64), rotation, axis_vector, column))
    if len(_PLAN_CACHE) >= _JOINT_CACHE_MAX:
        _PLAN_CACHE.clear()
    _PLAN_CACHE[key] = ordered
    return ordered


def quaternion_matrix(q):
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                     2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                     2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)), axis=-1).reshape(q.shape[:-1]+(3,3))


def axis_rotation(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    require(np.isfinite(axis).all() and np.linalg.norm(axis) > 0, 'fk.axis', 'invalid axis')
    x,y,z = axis / np.linalg.norm(axis)
    skew = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    angle = np.asarray(angle)
    return np.eye(3) + np.sin(angle)[...,None,None]*skew + (1-np.cos(angle))[...,None,None]*(skew@skew)


def matrix_quaternion(rotation):
    """Rotation matrices to normalized wxyz using a stable symmetric eigenproblem."""
    r = np.asarray(rotation,dtype=np.float64)
    flat = r.reshape(-1,3,3)
    result = []
    for m in flat:
        k = np.array([
            [m[0,0]-m[1,1]-m[2,2],m[0,1]+m[1,0],m[0,2]+m[2,0],m[2,1]-m[1,2]],
            [m[0,1]+m[1,0],m[1,1]-m[0,0]-m[2,2],m[1,2]+m[2,1],m[0,2]-m[2,0]],
            [m[0,2]+m[2,0],m[1,2]+m[2,1],m[2,2]-m[0,0]-m[1,1],m[1,0]-m[0,1]],
            [m[2,1]-m[1,2],m[0,2]-m[2,0],m[1,0]-m[0,1],np.trace(m)]])/3
        _,vectors = np.linalg.eigh(k)
        q = vectors[:, -1][[3,0,1,2]]
        result.append(q if q[0] >= 0 else -q)
    return np.asarray(result).reshape(r.shape[:-2]+(4,))


def origin(node):
    item = node.find('origin')
    xyz = np.fromstring(item.get('xyz','0 0 0') if item is not None else '0 0 0', sep=' ')
    rpy = np.fromstring(item.get('rpy','0 0 0') if item is not None else '0 0 0', sep=' ')
    require(xyz.shape == rpy.shape == (3,) and np.isfinite(xyz).all() and np.isfinite(rpy).all(),
            'fk.origin', 'invalid origin')
    rotation = axis_rotation([0,0,1],rpy[2]) @ axis_rotation([0,1,0],rpy[1]) @ axis_rotation([1,0,0],rpy[0])
    return xyz, rotation


def check_go2_joint(name, parent, child, axis, rotation):
    """go2-12dof-v1 fixes named topology, zero-frame orientation and positive joint axes.

    Link lengths, masses and file identities may vary without changing this contract.
    """
    leg, part, suffix = name.split('_')
    require(leg in ('FL','FR','RL','RR') and part in ('hip','thigh','calf') and suffix == 'joint',
            'robot.interface', f'unknown Go2 joint {name}')
    expected_parent = 'base' if part == 'hip' else f'{leg}_{"hip" if part == "thigh" else "thigh"}'
    expected_axis = [1,0,0] if part == 'hip' else [0,1,0]
    require(parent == expected_parent and child == f'{leg}_{part}', 'robot.interface', f'{name}: topology mismatch')
    require(np.allclose(axis,expected_axis,atol=1e-7,rtol=0) and np.allclose(rotation,np.eye(3),atol=1e-7,rtol=0),
            'robot.interface', f'{name}: joint axis/zero-frame mismatch')


def validate_go2_urdf(path):
    for joint in cached_joints(path):
        if joint.get('type') == 'fixed':
            continue
        axis = joint.find('axis')
        axis = np.fromstring(axis.get('xyz','1 0 0') if axis is not None else '1 0 0',sep=' ')
        check_go2_joint(joint.get('name'),joint.find('parent').get('link'),joint.find('child').get('link'),axis,origin(joint)[1])


def forward(path, base_name, base_pos, base_quat, joint_names, joint_pos):
    poses = {base_name: (np.asarray(base_pos,dtype=np.float64),quaternion_matrix(base_quat))}
    # 每步只做计划和常量都已经备好的 16 次链式变换，不再解析/重试。
    for child, parent, xyz, rotation, axis_vector, column in fk_plan(path, joint_names):
        p,r = poses[parent]
        child_pos = p + np.einsum('tij,j->ti',r,xyz)
        child_rotation = r @ rotation
        if axis_vector is not None:
            child_rotation = child_rotation @ axis_rotation(axis_vector, joint_pos[:,column])
        poses[child] = child_pos,child_rotation
    return poses


def reference_fk_report(motion, urdf_path, position_tolerance, orientation_tolerance):
    a,m = motion.arrays,motion.manifest
    names = a['body_names'].tolist()
    base = names.index(m['base_body_name'])
    poses = forward(urdf_path,m['base_body_name'],a['body_pos_w'][:,base],a['body_quat_w'][:,base],
                    a['joint_names'].tolist(),a['joint_pos'])
    report = {'position_tolerance_m': position_tolerance, 'orientation_tolerance_rad': orientation_tolerance, 'bodies': {}}
    for i,name in enumerate(names):
        p,r = poses[name]
        position_error = np.linalg.norm(p-a['body_pos_w'][:,i],axis=-1)
        delta = r @ np.swapaxes(quaternion_matrix(a['body_quat_w'][:,i]),-1,-2)
        angle = np.arccos(np.clip((np.trace(delta,axis1=-2,axis2=-1)-1)/2,-1,1))
        report['bodies'][name] = {'max_position_error_m':float(position_error.max()),
                                'max_orientation_error_rad':float(angle.max())}
    bad = {name:values for name,values in report['bodies'].items()
           if values['max_position_error_m'] > position_tolerance or values['max_orientation_error_rad'] > orientation_tolerance}
    require(not bad,'reference.fk',f'training model/reference mismatch (limits {position_tolerance} m, {orientation_tolerance} rad): {bad}')
    report['status'] = 'passed'
    return report
