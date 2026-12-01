"""Nominal encoder-based four-foot FK and velocity, shared by all backends.

Velocity is d(base-relative position)/dt, not world velocity rotated into base.
No floating-base state or simulator-only information is needed.
"""
import xml.etree.ElementTree as ET
import numpy as np
from rl_infra.environment.robot.kinematics import origin

FOOT_NAMES = ('FL_foot', 'FR_foot', 'RL_foot', 'RR_foot')
FOOT_TERMS = {'foot_pos_b', 'foot_vel_b'}


class FootKinematics:
    def __init__(self, urdf, names, base='base'):
        nodes = {j.find('child').get('link'): j for j in ET.parse(urdf).getroot().findall('joint')}
        chains = []
        for foot in FOOT_NAMES:
            chain, body = [], foot
            while body != base:
                if body not in nodes or len(chain) > len(nodes):
                    raise ValueError('Foot is not connected to base: '+foot)
                j = nodes[body]
                xyz, rotation = origin(j)
                movable = j.get('type') != 'fixed'
                if movable and j.get('type') not in ('revolute', 'continuous'):
                    raise ValueError('Unsupported foot-chain joint type')
                axis = np.fromstring(j.find('axis').get('xyz'), sep=' ') if movable else np.array([1.,0.,0.])
                axis = axis/np.linalg.norm(axis)
                index = names.index(j.get('name')) if movable else 0
                chain.append((xyz, rotation, axis, index, float(movable)))
                body = j.find('parent').get('link')
            chains.append(chain[::-1])
        identity = (np.zeros(3), np.eye(3), np.array([1.,0.,0.]), 0, 0.)
        self.steps = []
        for depth in range(max(map(len, chains))):
            items = [chain[depth] if depth < len(chain) else identity for chain in chains]
            xyz, rotation, axis, index, movable = map(np.asarray, zip(*items))
            skew = np.zeros((4,3,3))
            x,y,z = axis.T
            skew[:,0,1],skew[:,0,2] = -z,y
            skew[:,1,0],skew[:,1,2] = z,-x
            skew[:,2,0],skew[:,2,1] = -y,x
            self.steps.append((xyz, rotation, axis, index, movable, skew, skew@skew))
        self._torch = {}

    def numpy(self, q, dq):
        return self._evaluate(np.asarray(q), np.asarray(dq), self.steps, np)

    def torch(self, q, dq, *, full=False):
        import torch
        key = (q.device, q.dtype)
        if key not in self._torch:
            self._torch[key] = [tuple(torch.as_tensor(x, device=q.device,
                dtype=torch.long if i == 3 else q.dtype) for i,x in enumerate(step)) for step in self.steps]
        return self._evaluate(q, dq, self._torch[key], torch, full=full)

    @staticmethod
    def _evaluate(q, dq, steps, xp, *, full=False):
        # Batch over environments and all four legs; only chain depth is a loop.
        is_numpy = xp is np
        zeros = (lambda shape: np.zeros(shape, dtype=q.dtype)) if is_numpy else (lambda shape: q.new_zeros(shape))
        eye = np.eye(3, dtype=q.dtype) if is_numpy else xp.eye(3, device=q.device, dtype=q.dtype)
        cross = (lambda a,b: np.cross(a,b)) if is_numpy else (lambda a,b: xp.linalg.cross(a,b,dim=-1))
        shape = q.shape[:-1]+(4,3)
        p,v,w = zeros(shape),zeros(shape),zeros(shape)
        R = zeros(shape+(3,))+eye
        for xyz, fixed_R, axis, indices, movable, skew, skew2 in steps:
            offset = (R@xyz[...,None])[...,0]
            p = p+offset
            v = v+cross(w,offset)
            R = R@fixed_R
            world_axis = (R@axis[...,None])[...,0]
            w = w+world_axis*(dq[...,indices]*movable)[...,None]
            angle = q[...,indices]*movable
            turn = eye+xp.sin(angle)[...,None,None]*skew+(1-xp.cos(angle))[...,None,None]*skew2
            R = R@turn
        if full:
            return p, R, v, w
        return p.reshape(q.shape[:-1]+(12,)),v.reshape(q.shape[:-1]+(12,))
