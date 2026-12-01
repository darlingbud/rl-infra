"""Named ghost joints and post-tick capture, with real MuJoCo FK on the CPU."""
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
from numpy import testing as npt
import pytest

from rl_infra.backends.mujoco.model import load_model, apply_reference_ghost
from rl_infra.backends.mujoco.observations import sample
from rl_infra.config.experiment import compose_experiment
from rl_infra.environment.motion.validation import inspect_motion

ROOT = Path(__file__).resolve().parents[2]
ASSET = ROOT/'assets/robots/go2/mujoco_grounded/asset_manifest.json'
NAMES = [f'{leg}_{part}_joint' for leg in ('FR','FL','RR','RL') for part in ('hip','thigh','calf')]
Q = np.array([.12,.8,-1.5,-.2,.9,-1.6,.15,1.,-1.7,-.1,1.1,-1.8])


@pytest.mark.parametrize('indices', [list(range(12)), list(reversed(range(12))), [0,3,6,9,1,4,7,10,2,5,8,11]])
def test_reference_matches_joint_names_and_policy_robot_fk(indices):
    model,data,mapping = load_model(ASSET,.002,reference_ghost=True)
    names = [NAMES[i] for i in indices];q = Q[indices]
    for name,value in zip(names,q):
        joint = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,name)
        data.qpos[model.jnt_qposadr[joint]] = value
    data.qpos[:7] = [.1,.2,.35,1,0,0,0]
    before = data.qpos[:19].copy()
    apply_reference_ghost(model,data,mapping['ghost'],q,[.1,.2,.35],[1,0,0,0],joint_names=names)
    npt.assert_array_equal(data.qpos[:19],before)
    for name,expected in zip(names,q):
        joint = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,'ghost_'+name)
        assert data.qpos[model.jnt_qposadr[joint]] == expected
    for name in ['base']+[f'{leg}_{part}' for leg in ('FR','FL','RR','RL') for part in ('hip','thigh','calf')]:
        real = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,name)
        ghost = mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'ghost_'+name)
        npt.assert_allclose(data.xpos[real],data.xpos[ghost],atol=1e-12)
        npt.assert_allclose(data.xmat[real],data.xmat[ghost],atol=1e-12)


def test_duplicate_or_missing_names_cannot_silently_pose_another_leg():
    model,data,mapping = load_model(ASSET,.002,reference_ghost=True)
    with pytest.raises(ValueError):
        apply_reference_ghost(model,data,mapping['ghost'],Q,[0,0,.35],[1,0,0,0],joint_names=[NAMES[0]]*12)


def prepare_fixture(tmp_path,monkeypatch):
    from rl_infra.validation.evaluation import mujoco as validation
    motion_path = ROOT/'assets/motions/dstudio/dstudio_jumping_jacks_8patterns'
    c = compose_experiment(ROOT,['experiment=mimic',f'motion.bundle={motion_path}','motion.loop_mode=manifest']).config
    motion = inspect_motion(motion_path);names=motion.arrays['joint_names'].tolist()
    asset = json.loads((ROOT/c.sim.robot.models.isaaclab.asset_manifest).read_text())
    metadata = {'joint_names':names,'control_dt':.02,'observations':{'actor':{'dimension':64}}}
    class ZeroResidual:
        def run(self,*args):return [np.zeros((1,12),dtype=np.float32)]
    monkeypatch.setattr(validation,'prepare',lambda *args:(c,motion,asset,metadata,ZeroResidual(),0.))
    model_path=tmp_path/'model';model_path.mkdir()
    (model_path/'export_manifest.json').write_text(json.dumps({'checkpoint':'fixture.pt'}))
    return c,motion,names,model_path


def test_capture_receives_completed_tick_and_same_time_reference(tmp_path,monkeypatch):
    from rl_infra.validation.evaluation import mujoco as validation
    c,motion,names,model_path=prepare_fixture(tmp_path,monkeypatch)
    captured=[]
    def capture(model,data,base,seconds):
        assert abs(float(data.time)-seconds) < 1e-10
        frame=seconds*50
        expected=sample(motion.arrays['joint_pos'],np.array([seconds]),.02)[0]
        for name,value in zip(names,expected):
            joint=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_JOINT,'ghost_'+name)
            assert data.qpos[model.jnt_qposadr[joint]] == pytest.approx(value,abs=1e-7)
        expected_base=motion.arrays['body_pos_w'][round(frame),motion.arrays['body_names'].tolist().index('base')]
        ghost=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'ghost_base')
        npt.assert_allclose(data.xpos[ghost],expected_base,atol=1e-7)
        captured.append(seconds)
    options=SimpleNamespace(project_root=ROOT,model=model_path,output=tmp_path/'validation',duration=.1,
        dynamics_model='native',show_reference=True,loop_mode=None,loop_stationary_s=None,start_frame=0,
        headless=True,video=False,speed=1.)
    original_step=mujoco.mj_step
    validation.run(options,frame_callback=capture)
    assert mujoco.mj_step is original_step
    npt.assert_allclose(captured,[.02,.04,.06,.08,.1])


def test_console_recorder_uses_post_tick_callback_without_mj_step_patch(tmp_path,monkeypatch):
    import sys
    monkeypatch.syspath_prepend(str(ROOT/'apps/training-console/server/src'))
    from training_console.adapters import validate_entry
    c,motion,names,model_path=prepare_fixture(tmp_path,monkeypatch)
    frames=[]
    class Renderer:
        def __init__(self,model,**kwargs):self.model=model
        def update_scene(self,data,**kwargs):
            expected=sample(motion.arrays['joint_pos'],np.array([data.time]),.02)[0]
            for name,value in zip(names,expected):
                joint=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_JOINT,'ghost_'+name)
                assert data.qpos[self.model.jnt_qposadr[joint]]==pytest.approx(value,abs=1e-7)
            frames.append(data.time)
        def render(self):return np.zeros((720,1280,3),dtype=np.uint8)
        def close(self):pass
    class Encoder:
        def __init__(self,*args,**kwargs):self.stdin=self
        def write(self,raw):assert len(raw)==720*1280*3
        def close(self):pass
        def wait(self,**kwargs):return 0
    # MuJoCo 3.11 does not expose Renderer on the package module until its
    # optional rendering dependencies are importable. This test supplies a
    # fake renderer, so it should not require that optional attribute first.
    monkeypatch.setattr(mujoco,'Renderer',Renderer,raising=False)
    monkeypatch.setattr(validate_entry.subprocess,'Popen',Encoder)
    monkeypatch.setattr(validate_entry.subprocess,'run',lambda *args,**kwargs:None)
    monkeypatch.setitem(sys.modules,'imageio_ffmpeg',SimpleNamespace(get_ffmpeg_exe=lambda:'fixture-ffmpeg'))
    output=tmp_path/'recorded'
    monkeypatch.setattr(sys,'argv',['validate_entry','--root',str(ROOT),'--model',str(model_path),
                                  '--output',str(output),'--duration','.1'])
    original=mujoco.mj_step
    validate_entry.main()
    assert mujoco.mj_step is original
    npt.assert_allclose(frames,[.02,.04,.08,.1])
    result=json.loads((output/'result.json').read_text())
    assert result['tracking_semantics']=='physical_tracking_v1'
    assert result['keypoint_semantics']=='standard_foot_link_origin_v1'
    assert result['video']['frames']==4
    assert result['video']['decode_verified']
