"""Collection uses interpolated endpoint references, including contact holds."""
import numpy as np
from sim2real.collection.sdk import reference_row


def test_endpoint_between_frames_and_wrap():
    q = np.arange(3,dtype=float)[:,None]*np.ones((1,12))
    positions = np.repeat(q[:,:3,None],2,axis=2).transpose(0,2,1)
    r = dict(fps=np.array(25.),joint_pos=q,joint_vel=q*2,
             body_names=np.array(['base','foot']),contact_names=np.array(['foot']),
             body_pos_w=positions,body_lin_vel_w=positions*2,body_ang_vel_w=positions*3,
             body_quat_w=np.tile([1.,0.,0.,0.],(3,2,1)),contact_state=np.array([[0],[1],[0]]))
    c = dict(base=0,foot_names=['foot'])
    row = reference_row(c,r,time_s=.02)
    np.testing.assert_allclose(row['ref_q'],.5)
    np.testing.assert_array_equal(row['ref_contact'],[0])
    np.testing.assert_allclose(row['ref_base_quat_w'],[1,0,0,0])
    row = reference_row(c,r,time_s=.06)
    np.testing.assert_allclose(row['ref_q'],1.5)
    np.testing.assert_array_equal(row['ref_contact'],[1])
    row = reference_row(c,r,time_s=.10)
    np.testing.assert_allclose(row['ref_q'],1.)
    row = reference_row(c,r,time_s=.12)
    np.testing.assert_allclose(row['ref_q'],0.)
