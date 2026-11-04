"""Independent named address maps at the MuJoCo boundary.

Index tuples are in robot standard order. Never infer actuator indices from
qpos or qvel addresses. Parameters authored in standard order use actuator_ids
for drives and qvel_indices for passive dynamics; state/control use the same
maps. This contract accepts arbitrary tree/actuator ordering, not extra DOFs.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class JointMapping:
    names: tuple
    joint_ids: tuple
    qpos_indices: tuple
    qvel_indices: tuple
    actuator_ids: tuple
    base_qpos: int
    base_qvel: int

    @classmethod
    def from_model(cls, model, names):
        import mujoco
        names = tuple(names)
        if not names or len(set(names)) != len(names):
            raise ValueError('Standard joint names must be nonempty and unique')
        ids, actuators = [], []
        for name in names:
            j = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,name)
            if j < 0 or model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
                raise ValueError('Missing or incompatible hinge joint: '+name)
            matches = [a for a in range(model.nu)
                       if model.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT
                       and model.actuator_trnid[a,0] == j]
            if len(matches) != 1:
                raise ValueError('Expected exactly one joint actuator for '+name)
            a = matches[0]
            if abs(model.actuator_gear[a,0]-1) > 1e-8 or any(abs(model.actuator_gear[a,1:]) > 1e-8):
                raise ValueError('Only unit joint transmission is supported: '+name)
            ids.append(j); actuators.append(a)
        free = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        if len(free) != 1 or (model.nq,model.nv,model.nu) != (len(names)+7,len(names)+6,len(names)):
            raise ValueError('Expected one free base and exactly the declared driven hinge joints')
        return cls(names,tuple(ids),tuple(int(model.jnt_qposadr[j]) for j in ids),
                   tuple(int(model.jnt_dofadr[j]) for j in ids),tuple(actuators),
                   int(model.jnt_qposadr[free[0]]),int(model.jnt_dofadr[free[0]]))

    def torch_indices(self, device):
        import torch
        return {key:torch.tensor(getattr(self,key),dtype=torch.long,device=device)
                for key in ('qpos_indices','qvel_indices','actuator_ids')}
