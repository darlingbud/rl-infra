# Archived: retired grouped/initialization DR contract.
"""Batched reset rejection sampling from training URDF collision primitives.

Ground support distances are exact for boxes, spheres and cylinders. Self
collision uses enclosing oriented boxes: conservative, not an exact PhysX
narrow phase. Fixed assemblies and adjacent articulated assemblies are filtered.
No stepping, impulses, base lifting, or reference mutations are used.
"""
import xml.etree.ElementTree as ET

import numpy as np
import torch

from sim2real.artifacts.kinematics import origin
from sim2real.mdp.zest import rotate


class ResetGeometry:
    def __init__(self, path, base_name, joint_names, device='cpu', capsules=False):
        self.device = device
        root = ET.parse(path).getroot()
        columns = {name: i for i, name in enumerate(joint_names)}
        self.base_name = base_name
        self.joints = []
        groups = {base_name: base_name}
        adjacent = set()
        pending = list(root.findall('joint'))
        while pending:
            count = len(pending)
            for joint in pending[:]:
                parent, child = joint.find('parent').get('link'), joint.find('child').get('link')
                if parent not in groups:
                    continue
                kind = joint.get('type')
                if kind not in ('fixed', 'revolute'):
                    raise ValueError(f'Reset collision check: unsupported joint type {kind}')
                xyz, rotation = origin(joint)
                column, axis = None, None
                if kind == 'revolute':
                    column = columns[joint.get('name')]
                    node = joint.find('axis')
                    axis = np.fromstring(node.get('xyz', '1 0 0') if node is not None else '1 0 0', sep=' ')
                    axis = self.tensor(axis / np.linalg.norm(axis))
                    groups[child] = child
                    adjacent.add(frozenset((groups[parent], child)))
                else:
                    groups[child] = groups[parent]
                self.joints.append((parent, child, self.tensor(xyz), self.tensor(rotation), column, axis))
                pending.remove(joint)
            if len(pending) == count:
                raise ValueError('Reset collision check: disconnected URDF tree')
        self.geoms = []
        for link in root.findall('link'):
            for collision in link.findall('collision'):
                xyz, rotation = origin(collision)
                geometry = list(collision.find('geometry'))
                if len(geometry) != 1 or geometry[0].tag not in ('box', 'sphere', 'cylinder'):
                    raise ValueError('Reset collision check requires box/sphere/cylinder collision geometry')
                shape = geometry[0]
                if shape.tag == 'box':
                    half = np.fromstring(shape.get('size'), sep=' ') / 2
                elif shape.tag == 'sphere':
                    half = np.repeat(float(shape.get('radius')), 3)
                else:
                    half = np.array([float(shape.get('radius'))]*2 + [float(shape.get('length'))/2])
                if half.shape != (3,) or not np.isfinite(half).all() or (half <= 0).any():
                    raise ValueError('Reset collision check: invalid geometry dimensions')
                kind = shape.tag
                if capsules and kind == 'cylinder':
                    kind = 'capsule'
                    half[2] += half[0]
                self.geoms.append((link.get('name'), self.tensor(xyz), self.tensor(rotation), kind, self.tensor(half)))
        if not self.geoms:
            raise ValueError('Reset collision check: no collision geometry')
        self.pairs = [(i,j) for i in range(len(self.geoms)) for j in range(i+1,len(self.geoms))
                      if groups[self.geoms[i][0]] != groups[self.geoms[j][0]]
                      and frozenset((groups[self.geoms[i][0]], groups[self.geoms[j][0]])) not in adjacent]

    def tensor(self, value):
        return torch.tensor(np.array(value, copy=True), dtype=torch.float32, device=self.device)

    def geometry(self, base_pos, base_quat, joint_pos):
        axes = torch.eye(3, device=base_pos.device).expand(len(base_pos),3,3)
        rotation = rotate(base_quat[:,None,:].expand(-1,3,-1), axes).transpose(1,2)
        poses = {self.base_name: (base_pos, rotation)}
        for parent, child, xyz, fixed_r, column, axis in self.joints:
            p, r = poses[parent]
            child_p, child_r = p + (r @ xyz), r @ fixed_r
            if column is not None:
                angle = joint_pos[:,column] / 2
                q = torch.cat((angle.cos()[:,None], angle.sin()[:,None]*axis), dim=1)
                dynamic = rotate(q[:,None,:].expand(-1,3,-1), axes).transpose(1,2)
                child_r = child_r @ dynamic
            poses[child] = child_p, child_r
        result = []
        for link, xyz, fixed_r, kind, half in self.geoms:
            p, r = poses[link]
            result.append((p + r @ xyz, r @ fixed_r, kind, half))
        return result

    def valid(self, base_pos, base_quat, joint_pos, ground_height, tolerance, check_self=True):
        geometry = self.geometry(base_pos, base_quat, joint_pos)
        valid = torch.isfinite(joint_pos).all(-1) & torch.isfinite(base_pos).all(-1) & torch.isfinite(base_quat).all(-1)
        for p, r, kind, half in geometry:
            if kind == 'sphere':
                extent = half[0]
            elif kind == 'cylinder':
                cosine = r[:,2,2].clamp(-1,1)
                extent = cosine.abs()*half[2] + (1-cosine.square()).clamp(min=0).sqrt()*half[0]
            elif kind == 'capsule':
                extent = half[0]+r[:,2,2].abs()*(half[2]-half[0])
            else:
                extent = (r[:,2,:].abs()*half).sum(-1)
            valid &= p[:,2]-extent >= ground_height-tolerance
        if check_self:
            for i,j in self.pairs:
                p,a,_,ha = geometry[i]
                q,b,_,hb = geometry[j]
                # Cheap enclosing-sphere broad phase before the conservative OBB SAT.
                candidates = (valid & ((p-q).square().sum(-1) < (ha.norm()+hb.norm()).square())).nonzero().flatten()
                if not len(candidates):
                    continue
                aa, bb = a[candidates], b[candidates]
                axes_a, axes_b = aa.transpose(1,2), bb.transpose(1,2)
                cross = torch.cross(axes_a[:,:,None,:].expand(-1,3,3,-1),
                                    axes_b[:,None,:,:].expand(-1,3,3,-1), dim=-1).flatten(1,2)
                axes = torch.cat((axes_a,axes_b,cross), dim=1)
                norms = axes.norm(dim=-1)
                axes = axes / norms.clamp(min=1e-8)[...,None]
                distance = ((q[candidates]-p[candidates])[:,None,:]*axes).sum(-1).abs()
                radius = ((axes @ aa).abs()*ha).sum(-1) + ((axes @ bb).abs()*hb).sum(-1)
                separated = ((distance >= radius-tolerance) & (norms > 1e-6)).any(-1)
                valid[candidates] &= separated
        return valid


def noise_amplitude(reset, curriculum, iteration):
    if not reset.enabled:
        return 0.0
    scale = 1.0
    # Reset-noise scheduling is independent from motion-feasibility curricula.
    if curriculum.enabled and curriculum.name == 'reset_noise':
        scale = min(1.0, max(0.0, (iteration-curriculum.warmup_iterations) /
                             (curriculum.full_iterations-curriculum.warmup_iterations)))
    return reset.joint_position_rad * scale


def sample_joint_positions(reference, lower, upper, config, is_valid, amplitude=None):
    """Uniform independent proposals around reference; rejected samples never accumulate."""
    if not bool((((reference >= lower) & (reference <= upper)).all(-1) & is_valid(reference)).all()):
        raise ValueError('Unsafe reference reset state; cannot use it as fallback')
    result = reference.clone()
    pending = torch.ones(len(reference), dtype=torch.bool, device=reference.device)
    amplitude = config.joint_position_rad if amplitude is None else amplitude
    for _ in range(config.max_attempts):
        if not bool(pending.any()):
            break
        proposal = reference + (2*torch.rand_like(reference)-1)*amplitude
        accepted = pending & ((proposal >= lower) & (proposal <= upper)).all(-1) & is_valid(proposal)
        result[accepted] = proposal[accepted]
        pending &= ~accepted
    return result, pending
