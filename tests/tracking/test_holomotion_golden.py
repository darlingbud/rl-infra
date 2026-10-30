"""Independent opt-in oracle; production never imports the external checkout.

HOLOMOTION_SOURCE=/path/to/pinned/HoloMotion pytest ...
Requires mujoco, pytorch-kinematics and the source reader's logging dependencies.
"""
import importlib
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest
import torch

from rl_infra.environment.task.reference_tracking.kinematics import G1Kinematics
from rl_infra.environment.task.reference_tracking.model import build_model
from rl_infra.environment.task.reference_tracking.motion import MotionLib
from tests.tracking.test_hdf5_motion import make_bundle

SOURCE = os.environ.get('HOLOMOTION_SOURCE')
pytestmark = pytest.mark.skipif(not SOURCE, reason='set HOLOMOTION_SOURCE for independent source golden')


@pytest.mark.parametrize('orientation', [False, True])
def test_full_hdf5_reader_and_actual_g1_fk_against_pinned_source(tmp_path, monkeypatch, orientation):
    source = Path(SOURCE).resolve()
    revision = subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'], text=True).strip()
    assert revision == 'f52dd81ae935a828b0296f5ee0f833beb7378bf0'
    monkeypatch.syspath_prepend(str(source))
    # Avoid writing bytecode to the read-only oracle checkout.
    monkeypatch.setattr(sys, 'dont_write_bytecode', True)
    oracle = importlib.import_module('holomotion.src.env.reference_tracking.motion')
    original_model = importlib.import_module('holomotion.src.env.reference_tracking.model')
    original_kin = importlib.import_module('holomotion.src.env.reference_tracking.kinematics')
    source_urdf = source/'assets/robots/unitree/G1/29dof/g1_29dof_rev_1_0.urdf'
    # The pinned checkout's meshes symlink targets an unpopulated submodule.
    # For this test only, explicitly stage its own holoretarget mesh set;
    # preserve every URDF attribute except the filename. No production fallback.
    robot = ET.parse(source_urdf)
    for mesh in robot.findall('.//mesh'):
        geometry = source/'holoretarget/assets/unitree_g1/meshes'/Path(mesh.get('filename')).name
        assert geometry.is_file(), geometry
        mesh.set('filename', str(geometry))
    urdf = tmp_path/'source_g1.urdf'
    robot.write(urdf)
    path, _, _ = make_bundle(tmp_path)
    model = build_model(urdf, tmp_path/'local.xml', self_collisions=True, physics_dt=.005)
    kin = G1Kinematics('cpu', model)
    reference_model = original_model.build_model(urdf, tmp_path/'oracle.xml', self_collisions=True)
    reference_kin = original_kin.G1Kinematics('cpu', reference_model)
    expected = oracle.MotionLib.from_hdf5(path, reference_kin, urdf, 'cpu')
    actual = MotionLib.from_hdf5(path, kin, 'cpu', minimum_frames=44,
                               normalize_initial_xy=True, normalize_initial_yaw=True)
    assert actual.names == expected.names
    for field in ('clip_len','clip_start','clip_end','clip_id','bin_clip','bin_start','frame_bin',
                  'root_p','root_R','root_v','root_w','q','qd','body_p','body_R','body_v','body_w',
                  'root_v_local','root_w_local','root_gz'):
        torch.testing.assert_close(getattr(actual,field), getattr(expected,field), atol=3e-5, rtol=3e-4, msg=field)
    frames = torch.tensor([0,1,62,63,64,126,127])
    torch.testing.assert_close(actual.goal(frames,10), expected.goal(frames,10), atol=3e-5, rtol=3e-4)
    # An independent simulator FK check uses the actual named bodies and SDK joint order.
    import mujoco
    data = mujoco.MjData(model)
    p,R,v,w,q,qd = actual.ref_state(torch.tensor([10]))
    from rl_infra.environment.task.reference_tracking.rotations import mat_to_quat
    data.qpos[:] = torch.cat((p,mat_to_quat(R),q),-1).numpy()[0]
    data.qvel[:] = torch.cat((v,(R.transpose(-1,-2)@w[...,None]).squeeze(-1),qd),-1).numpy()[0]
    mujoco.mj_forward(model,data)
    bp,bR,bv,bw = kin.forward(p,R,v,w,q,qd)
    from rl_infra.environment.task.reference_tracking.robot import TRACKED_BODIES
    for index,name in enumerate(TRACKED_BODIES):
        body = model.body(name).id
        torch.testing.assert_close(bp[0,index], torch.tensor(data.xpos[body],dtype=torch.float32),atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(bR[0,index],torch.tensor(data.xmat[body].reshape(3,3),dtype=torch.float32),atol=1e-6,rtol=1e-5)
        velocity = torch.empty(6,dtype=torch.float64).numpy()
        mujoco.mj_objectVelocity(model,data,mujoco.mjtObj.mjOBJ_XBODY,body,velocity,0)
        torch.testing.assert_close(bw[0,index],torch.tensor(velocity[:3],dtype=torch.float32),atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(bv[0,index],torch.tensor(velocity[3:],dtype=torch.float32),atol=1e-6,rtol=1e-5)
    # Compare extracted shared heads to independent source methods, using actual
    # G1 kinematics and perturbed states (perfect tracking can conceal errors).
    from rl_infra.environment.task.reference_tracking.mdp import MDP
    original_mdp = importlib.import_module('holomotion.src.env.reference_tracking.mdp')
    default = torch.zeros(29)
    local_task = MDP(kin, actual, default, reference_orientation=orientation)
    source_task = original_mdp.MDP(reference_kin, expected, default, reference_orientation=orientation)
    frame = torch.tensor([3,60,65])
    state = tuple(x.detach().clone() for x in expected.ref_state(frame))
    state[0][:,2] += .035
    state[4][:,3] += .15
    state[5][:,5] += .04
    state = tuple(x.requires_grad_() for x in state)
    previous = torch.full((3,29),.01)
    action = torch.full((3,29),.025,requires_grad=True)
    context = torch.zeros(3,33)
    for method,args in [('obs',(state,previous,context,frame)),
                        ('critic_features',(state,frame,context)),
                        ('soft_termination',(state,frame)),
                        ('termination',(state,frame))]:
        torch.testing.assert_close(getattr(local_task,method)(*args),getattr(source_task,method)(*args),atol=3e-5,rtol=3e-4)
    local_reward, local_terms = local_task.reward(state,frame,action,previous,terms=True)
    source_reward, source_terms = source_task.reward(state,frame,action,previous,terms=True)
    torch.testing.assert_close(local_reward,source_reward,atol=1e-6,rtol=1e-4)
    assert local_terms.keys() == source_terms.keys()
    for key in local_terms:
        torch.testing.assert_close(local_terms[key],source_terms[key],atol=3e-5,rtol=3e-4)
    left = torch.autograd.grad(local_reward.sum(),(*state,action),retain_graph=True)
    right = torch.autograd.grad(source_reward.sum(),(*state,action))
    for a,b in zip(left,right,strict=True):
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a,b,atol=3e-5,rtol=3e-4)
    # Evaluate differences in float64 to avoid subtracting FP32 rewards whose
    # change is below one ULP. Stay away from the clamp/joint-limit boundaries.
    import copy
    double_task = copy.deepcopy(local_task)
    for owner in (double_task, double_task.motion, double_task.kin):
        for key,value in vars(owner).items():
            if isinstance(value,torch.Tensor) and value.is_floating_point():
                setattr(owner,key,value.double())
    double_state = tuple(x.detach().double().requires_grad_() for x in state)
    double_action = action.detach().double().requires_grad_()
    double_previous = previous.double()
    gradients = torch.autograd.grad(double_task.reward(double_state,frame,double_action,double_previous).sum(),(*double_state,double_action))
    for component,index in ((0,2),(4,3),(5,5),(6,0)):
        epsilon = 1e-5
        plus = [x.detach().clone() for x in (*double_state,double_action)]
        minus = [x.detach().clone() for x in (*double_state,double_action)]
        plus[component][0,index] += epsilon
        minus[component][0,index] -= epsilon
        numerical = (double_task.reward(tuple(plus[:6]),frame,plus[6],double_previous)[0]
                    -double_task.reward(tuple(minus[:6]),frame,minus[6],double_previous)[0])/(2*epsilon)
        torch.testing.assert_close(gradients[component][0,index],numerical,atol=1e-7,rtol=.002,msg=f"component={component} index={index}")


def test_network_initialization_and_outputs_against_source(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(SOURCE).resolve()))
    monkeypatch.setattr(sys,'dont_write_bytecode',True)
    source = importlib.import_module('holomotion.src.algo.supermimic.networks')
    from rl_infra.learning.network import reference_tracking as local
    # Test each construction with exactly the same CPU RNG state and compare
    # every parameter/buffer, independently of the paired-factory assertion.
    for name,args in [('WorldModel',()),('Policy',(93,146)),('Critic',(330,))]:
        torch.manual_seed(231)
        expected = getattr(source,name)(*args)
        expected_rng = torch.random.get_rng_state()
        torch.manual_seed(231)
        actual = getattr(local,name)(*args)
        assert torch.equal(torch.random.get_rng_state(),expected_rng)
        assert actual.state_dict().keys() == expected.state_dict().keys()
        for key,value in actual.state_dict().items():
            torch.testing.assert_close(value,expected.state_dict()[key],rtol=0,atol=0,msg=key)
        if name == 'Policy':
            history,goal = torch.randn(3,10,93),torch.randn(3,146)
            torch.testing.assert_close(actual(history,goal),expected(history,goal),rtol=0,atol=0)
        if name == 'Critic':
            features = torch.randn(3,330)
            torch.testing.assert_close(actual(features),expected(features),rtol=0,atol=0)
        del expected,actual
