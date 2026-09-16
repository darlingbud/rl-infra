# Archived historical reward/observation contract; not part of active runtime.
import unittest
from pathlib import Path
import numpy as np
import torch

from sim2real.config.runtime import compose_experiment
from sim2real.backends.mujoco.observations import ActorObservation
from sim2real.policy.tensor import History, assemble, anchor_errors, split_observation_terms, term_width
from sim2real.mdp.zest import rotate, conjugate


class ObservationParityTests(unittest.TestCase):
    def test_numpy_matches_training_history_and_reference(self):
        root=Path(__file__).resolve().parents[2]
        c=compose_experiment(root,['experiment=kuabu_freebase_stepping']).config
        with np.load(root/c.motion.bundle/'motion.npz',allow_pickle=False) as a:
            r={k:a[k] for k in a.files}
        rng=np.random.default_rng(3)
        o=c.observation
        builder=ActorObservation(o,r,r['joint_names'].tolist())
        current,history=split_observation_terms(o,'actor')
        widths=[term_width(n,12,o.future_reference_steps) for n in history]
        h=History(1,o.history_length,sum(widths),'cpu',o.history_order,o.reset_fill,o.history_layout,widths)
        t=lambda x:torch.tensor(np.asarray(x),dtype=torch.float32)[None]
        for i in range(24):
            if i==12:
                builder.reset(); h.reset(torch.tensor([0]))
            f=(138+i)%len(r['timestamps'])
            q=r['joint_pos'][f]+rng.normal(0,.01,12); dq=r['joint_vel'][f]+rng.normal(0,.01,12)
            pos=r['body_pos_w'][f,0]+rng.normal(0,.01,3)
            quat=rng.normal(size=4); quat/=np.linalg.norm(quat)
            vel,omega=rng.normal(size=(2,3)); raw,target=rng.normal(size=(2,12))
            actual=builder.build(f,pos,quat,vel,omega,q,dq,raw,target,0,True)
            p,rotation=anchor_errors(t(pos),t(quat),t(r['body_pos_w'][f,0]),t(r['body_quat_w'][f,0]))
            future=(f+np.arange(1,o.future_reference_steps+1))%len(r['timestamps'])
            state=dict(motion_command=t(np.concatenate((r['joint_pos'][f],r['joint_vel'][f]))),
                future_motion_command=t(np.concatenate((r['joint_pos'][future],r['joint_vel'][future]),-1).reshape(-1)),
                motion_anchor_position=p,motion_anchor_orientation=rotation,
                projected_gravity=rotate(conjugate(t(quat)),t([0,0,-1])),base_lin_vel=t(vel),base_ang_vel=t(omega),
                joint_pos_rel=t(q-builder.offset),joint_vel_rel=t(dq),last_action=t(raw),nominal_joint_target=t(target))
            expected=torch.cat([assemble(current,state),h.push(assemble(history,state))],-1).numpy()
            np.testing.assert_allclose(actual,expected,rtol=1e-5,atol=1e-6)


if __name__=='__main__':
    unittest.main()
