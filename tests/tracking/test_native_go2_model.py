"""Native MJCF identity, control settings and independent physical FK."""
import json
from pathlib import Path

import mujoco
import numpy as np
import pytest
import torch

from rl_infra.config.experiment import compose_experiment, ConfigurationError
from rl_infra.learning.runtime.tracking.factory import load_task
from rl_infra.learning.runtime.tracking.checkpoints import make_contract
from rl_infra.learning.action.reference_tracking import transform
from rl_infra.environment.task.reference_tracking.rotations import mat_to_quat


@pytest.fixture(scope='module')
def native(tmp_path_factory):
    torch.set_num_threads(1)
    e=compose_experiment(overrides=['experiment=supermimic_go2_warp54_mimic_smoke'])
    model,motion,mdp=load_task(e.config,e.paths(),tmp_path_factory.mktemp('native-go2'),device='cpu')
    return e,model,motion,mdp


def test_native_inertials_limits_meshes_and_actuation(native):
    e,m,_,mdp=native
    from rl_infra.environment.robot.control import effective_reference_profile
    controls=effective_reference_profile(e.config.robot,e.config.action)
    original=mujoco.MjModel.from_xml_path('assets/robots/go2/mujoco_grounded/model/scene.xml')
    assert e.config.sim.robot.urdf is None
    assert m.nmesh==original.nmesh==16 and m.nmat==original.nmat
    assert m.opt.timestep==.002 and e.config.sim.control_substeps==10
    assert m.opt.impratio==1.
    assert m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_MULTICCD
    assert m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_NATIVECCD
    np.testing.assert_allclose(m.geom_margin,original.geom_margin)
    for name in ['base']+[f'{leg}_{part}' for leg in ['FL','FR','RL','RR'] for part in ['hip','thigh','calf']]:
        a,b=m.body(name).id,original.body(name).id
        for field in ['body_mass','body_inertia','body_ipos','body_iquat']:
            np.testing.assert_allclose(getattr(m,field)[a],getattr(original,field)[b],rtol=1e-7,atol=1e-9)
    for i,name in enumerate(e.config.robot.joint_names):
        a,b=m.joint(name).id,original.joint(name).id
        np.testing.assert_allclose(m.jnt_range[a],original.jnt_range[b])
        dof=m.jnt_dofadr[a]
        assert m.dof_armature[dof]==pytest.approx(e.config.sim.robot.armature[i])
        assert m.dof_frictionloss[dof]==pytest.approx(e.config.sim.robot.frictionloss[i])
        assert m.actuator_gainprm[i,0]==pytest.approx(controls['kp'][i])
        assert m.actuator_biasprm[i,2]==pytest.approx(-controls['kd'][i])
        np.testing.assert_allclose(m.actuator_forcerange[i],[-controls['effort'][i],controls['effort'][i]])
    assert mdp.reward_actuation['kp'].tolist()==list(controls['kp'])


def test_contact_frame_fk_matches_native_simulator(native):
    e,m,motion,mdp=native
    frames=torch.tensor([10,110,320]);state=motion.ref_state(frames)
    expected=mdp.kin.forward(*state)
    for row in range(3):
        data=mujoco.MjData(m)
        data.qpos[:]=torch.cat((state[0][row],mat_to_quat(state[1][row]),state[4][row])).numpy()
        mujoco.mj_forward(m,data)
        for i,name in enumerate(e.config.robot.tracked_bodies):
            body=m.body(name).id
            np.testing.assert_allclose(expected[0][row,i].numpy(),data.xpos[body],atol=2e-6)
            np.testing.assert_allclose(expected[1][row,i].numpy(),data.xmat[body].reshape(3,3),atol=2e-6)


def test_configuration_drives_model_reward_and_executed_action(tmp_path):
    e=compose_experiment(overrides=['experiment=supermimic_go2_warp54_mimic_smoke',
        'robot.stiffness=[30.0,20.0,40.0,20.0,20.0,40.0,20.0,20.0,40.0,20.0,20.0,40.0]',
        'action.scale=[0.5,0.25,0.25,0.125,0.25,0.25,0.125,0.25,0.25,0.125,0.25,0.25]'])
    m,_,mdp=load_task(e.config,e.paths(),tmp_path,device='cpu')
    assert m.actuator_gainprm[0,0]==mdp.reward_actuation['kp'][0]==30
    a=torch.ones(2,12);xi=torch.zeros(2,16)
    _,target=transform(a,xi,robot_name=e.config.robot.name,profile=mdp.actuation_profile)
    torch.testing.assert_close(target[:,0],torch.full((2,),.5))
    assert mdp.reward_actuation['action_scale'][0]==.5


def test_checkpoint_hashes_native_mjcf_and_mesh_dependencies(native):
    e,_,_,_=native
    contract=make_contract(e,{})
    files=contract['input_sha256']
    assert any(x.endswith('mujoco_grounded/model/assets/base_0.obj') for x in files)
    assert any(x.endswith('mujoco_grounded/model/go2.xml') for x in files)
    assert not any('/isaaclab/' in x for x in files)


def test_single_ballet_manifest_selects_only_requested_motion(tmp_path):
    e=compose_experiment(overrides=['experiment=supermimic_go2_ballet_turn_2cm'])
    assert e.resources(strict=True)['issues']==[]
    _,motion,_=load_task(e.config,e.paths(),tmp_path,device='cpu')
    assert motion.names==['dstudio_ballet_turn_foot_raise_2cm']
    assert motion.num_frames==412


def test_export_uses_configured_mujoco_action_mapping(tmp_path):
    from rl_infra.model.network.actor.reference_tracking import Policy
    from rl_infra.environment.robot.control import effective_reference_profile
    from rl_infra.policy.reference_tracking import export_policy
    e=compose_experiment(overrides=['experiment=supermimic_go2_warp54_mimic_smoke',
        'network.encoder_hidden=[16]','network.decoder_hidden=[16]',
        'action.scale=[0.5,0.25,0.25,0.125,0.25,0.25,0.125,0.25,0.25,0.125,0.25,0.25]'])
    c=e.config
    policy=Policy(42,390,num_joints=12,hist=10,z_dim=32,encoder_hidden=[16],decoder_hidden=[16])
    export_policy(policy,c,tmp_path/'export')
    interface=json.loads((tmp_path/'export/policy_interface.json').read_text())
    assert interface['action']['scale']==effective_reference_profile(c.robot,c.action)['action_scale']
    assert interface['action']['default_q']==effective_reference_profile(c.robot,c.action)['default_q']
    assert interface['action']['kind']==c.action.kind=='reference_residual'
    assert interface['action']['reference_frame_offset']==1
    assert interface['output']['name']=='raw_reference_residual'


@pytest.mark.parametrize('override,field',[
    ('sim.robot.urdf=assets/robots/go2/isaaclab/urdf/go2_description.urdf','sim.robot.mjcf_manifest'),
    ('sim.robot.mjcf_manifest=null','sim.robot.mjcf_manifest'),
    ('robot.stiffness=[20.0]','robot/action'),
    ('sim.solver_iterations=0','sim.solver_iterations'),
    ('sim.robot.armature=[-1.0]','sim.robot.armature'),
    ('sim.robot.frictionloss=[0.0]','sim.robot.frictionloss'),
    ('robot.keypoint_semantics=native_contact_center_v1','robot.keypoint_semantics'),
    ('sim.cone=unknown','sim'),('sim.impratio=0','sim.impratio'),
])
def test_unsupported_native_settings_fail_before_training(override,field):
    import re
    with pytest.raises(ConfigurationError,match=re.escape(field)):
        compose_experiment(overrides=['experiment=supermimic_go2_warp54_mimic',override])
