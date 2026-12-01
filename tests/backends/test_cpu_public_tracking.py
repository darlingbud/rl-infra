"""CPU physical keypoint adaptation and public terminal-inclusive metrics."""
from pathlib import Path
import numpy as np
import pytest
import torch
mujoco=pytest.importorskip('mujoco')
from rl_infra.backends.mujoco.model import load_model
from rl_infra.config.experiment import compose_experiment
from rl_infra.validation.evaluation.public_tracking import CpuTransitionTracking

ROOT=Path(__file__).resolve().parents[2]


def test_cpu_keypoints_are_standard_link_origins_without_changing_contacts():
    c=compose_experiment(overrides=['experiment=mimic_control_transition']).config
    path=ROOT/c.sim.robot.models.mujoco.asset_manifest
    model,data,mapping=load_model(path,.002,keypoint_positions=c.robot.keypoint_positions)
    old,_,legacy=load_model(path,.002)
    np.testing.assert_array_equal(model.geom_pos,old.geom_pos)
    np.testing.assert_array_equal(model.body_mass,old.body_mass)
    with np.load(ROOT/'assets/motions/board_actions54/dstudio_sequential_foot_lift_taps/motion.npz') as z:
        qi=mapping['qpos_indices'];base=mapping['base_body_id'];free=model.body_jntadr[base];bq=model.jnt_qposadr[free]
        data.qpos[bq:bq+3]=z['body_pos_w'][0,0];data.qpos[bq+3:bq+7]=z['body_quat_w'][0,0]
        data.qpos[qi]=z['joint_pos'][0,[list(z['joint_names']).index(n) for n in mapping['joint_names']]]
        mujoco.mj_forward(model,data)
        parent=mapping['keybody_parent_ids'];rotation=data.xmat[parent].reshape(-1,3,3)
        points=data.xpos[parent]+np.einsum('bij,bj->bi',rotation,mapping['keybody_local_positions'])
        expected=z['body_pos_w'][0,[list(z['body_names']).index(n) for n in mapping['keybody_names']]]
        np.testing.assert_allclose(points,expected,atol=1e-5,rtol=0)
        contact=data.xpos[parent]+np.einsum('bij,bj->bi',rotation,legacy['keybody_local_positions'])
        np.testing.assert_allclose(np.linalg.norm(contact-points,axis=-1),.002,atol=1e-12,rtol=0)


def test_cpu_metrics_keep_terminal_and_mask_continued_viewing():
    arrays=dict(joint_pos=np.zeros((2,2)),joint_vel=np.zeros((2,2)),body_pos_w=np.zeros((2,3,3)),
        body_quat_w=np.tile([1.,0,0,0],(2,3,1)),body_lin_vel_w=np.zeros((2,3,3)),body_ang_vel_w=np.zeros((2,3,3)))
    tracker=CpuTransitionTracking(arrays,0,[1,2],.02)
    ref=tracker.sample(np.array([.02]))
    state=tracker.current(np.array([.01,0.,0.]),np.array([1.,0,0,0]),np.zeros(3),np.zeros(3),
                          np.zeros(2),np.zeros(2),np.tile([.01,0.,0.],(2,1)))
    terminal=tracker.record(state,ref,True)
    assert terminal['tracking_valid'] is True
    assert terminal['physical_tracking_v1/mean_root_position_error_mm']==pytest.approx(10.)
    invalid=tracker.current(np.full(3,np.nan),np.array([1.,0,0,0]),np.zeros(3),np.zeros(3),
                          np.zeros(2),np.zeros(2),np.zeros((2,3)))
    tail=tracker.record(invalid,ref,False)
    assert tail['tracking_valid'] is False and tail['physical_tracking_v1/mean_root_position_error_mm'] is None
    result=tracker.finish()
    assert result['tracking_valid_transitions']==1
    assert result['tracking']['mean_root_position_error_mm']==pytest.approx(10.)
