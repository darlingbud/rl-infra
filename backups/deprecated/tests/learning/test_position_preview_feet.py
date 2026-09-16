# Archived historical reward/observation contract; not part of active runtime.
from pathlib import Path
import numpy as np
import pytest
import torch

from sim2real.artifacts.kinematics import forward
from sim2real.backends.mujoco.observations import ActorObservation
from sim2real.config.runtime import compose_experiment
from sim2real.policy.foot_kinematics import FootKinematics, FOOT_NAMES
from sim2real.policy.tensor import interface, future_offsets, future_frame_indices, validate_interface

ROOT = Path(__file__).resolve().parents[2]
URDF = ROOT/'assets/robots/go2/isaaclab/urdf/go2_description.urdf'
NAMES = [f'{leg}_{part}_joint' for leg in ('FR','FL','RR','RL') for part in ('hip','thigh','calf')]


def config():
    return compose_experiment(ROOT,['experiment=kaihe0915_feet_only']).config


def test_width_and_old_contract_unchanged():
    c = config()
    meta = interface(c,NAMES)
    assert meta['observations']['actor']['dimension'] == 762
    assert meta['observations']['critic']['dimension'] == 915
    assert meta['future_reference']['offsets'] == list(range(1,11))+[15,20,25,30,35]
    for group in ('actor','critic'):
        terms = getattr(c.observation,group+'_terms')
        assert not set(terms) & {'motion_command','future_motion_command','reference_joint_vel'}
        assert {'foot_pos_b','foot_vel_b'} <= set(terms)
    old = compose_experiment(ROOT,['experiment=zuoyou_kuabu_feet_only']).config
    assert interface(old,NAMES)['observations']['actor']['dimension'] == 690
    assert interface(old,NAMES)['observations']['critic']['dimension'] == 829
    with pytest.raises(ValueError,match='mismatch'):
        validate_interface(c,interface(old,NAMES),NAMES)


def test_numpy_torch_fk_and_velocity_against_independent_fk():
    rng = np.random.default_rng(7)
    q,dq = rng.normal(size=(2,6,12))*.2
    feet = FootKinematics(URDF,NAMES)
    pos,vel = feet.numpy(q,dq)
    actual = feet.torch(torch.tensor(q),torch.tensor(dq))
    np.testing.assert_allclose(actual[0].numpy(),pos,atol=1e-12)
    np.testing.assert_allclose(actual[1].numpy(),vel,atol=1e-12)
    def fk(q):
        poses = forward(URDF,'base',np.zeros((6,3)),np.tile([1.,0,0,0],(6,1)),NAMES,q)
        return np.stack([poses[n][0] for n in FOOT_NAMES],axis=1).reshape(6,12)
    np.testing.assert_allclose(pos,fk(q),atol=1e-12)
    eps = 1e-6
    np.testing.assert_allclose(vel,(fk(q+eps*dq)-fk(q-eps*dq))/(2*eps),atol=1e-9)
    np.testing.assert_allclose(feet.numpy(q,np.zeros_like(dq))[1],0,atol=1e-12)


def test_preview_padding_even_when_episode_repeats_and_foot_values():
    c = config(); n = 50
    r = dict(timestamps=np.arange(n)*.02,joint_pos=np.arange(n*12,dtype=np.float32).reshape(n,12)*.001,
             joint_vel=np.ones((n,12))*999,body_pos_w=np.zeros((n,1,3)),
             body_quat_w=np.tile([1.,0,0,0],(n,1,1)))
    builder = ActorObservation(c.observation,r,NAMES,URDF)
    spec = {s['name']:s for s in interface(c,NAMES)['observations']['actor']['current_terms']}
    frames = torch.tensor([0,20,45,49])
    future = future_frame_indices(frames,n,c.observation,True).numpy()
    for k,frame in enumerate(frames.tolist()):
        q = np.linspace(-.3,.3,12); dq = np.linspace(-1.,1.,12)
        obs = builder.build(frame,np.zeros(3),np.array([1.,0,0,0]),np.zeros(3),np.zeros(3),q,dq,
                            np.zeros(12),q,0,True)
        assert obs.shape == (1,762)
        def field(name):
            s=spec[name]; return obs[0,s['offset']:s['offset']+s['length']]
        expected = np.minimum(frame+np.array(future_offsets(c.observation)),n-1)
        np.testing.assert_array_equal(future[k],expected)
        np.testing.assert_allclose(field('future_joint_pos'),r['joint_pos'][expected].reshape(-1))
        np.testing.assert_allclose(field('reference_joint_pos'),r['joint_pos'][frame])
        p,v = builder.feet.numpy(q,dq)
        np.testing.assert_allclose(field('foot_pos_b'),p,atol=1e-7)
        np.testing.assert_allclose(field('foot_vel_b'),v,atol=1e-7)
    builder.reset()
    with pytest.raises(ValueError,match='URDF'):
        ActorObservation(c.observation,r,NAMES)


@pytest.mark.parametrize('override',[
    'observation.future_reference_offsets=[1,1]',
    'observation.future_reference_offsets=[0,1]',
    'observation.future_reference_offsets=[10,2]',
    'observation.future_reference_boundary=loop',
])
def test_reject_ambiguous_preview(override):
    with pytest.raises(ValueError):
        compose_experiment(ROOT,['experiment=kaihe0915_feet_only',override])
