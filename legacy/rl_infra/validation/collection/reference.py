"""Reference fields shared by offline training-log verification."""
import numpy as np

from rl_infra.backends.mujoco.observations import sample


def reference_row(c, r, *, time_s):
    """Interpolate endpoint references at control time, not a frame counter."""
    base = c['base']
    feet = [r['body_names'].tolist().index(n) for n in c['foot_names']]
    contacts = [r['contact_names'].tolist().index(n) for n in c['foot_names']]

    def value(key):
        return sample(r[key], np.array([time_s]), 1. / float(r['fps']),
                      quaternion=key == 'body_quat_w', discrete=key == 'contact_state')[0]

    return dict(ref_q=value('joint_pos'), ref_dq=value('joint_vel'),
                ref_base_pos_w=value('body_pos_w')[base], ref_base_quat_w=value('body_quat_w')[base],
                ref_base_lin_vel_w=value('body_lin_vel_w')[base], ref_base_ang_vel_w=value('body_ang_vel_w')[base],
                ref_foot_pos_w=value('body_pos_w')[feet], ref_contact=value('contact_state')[contacts])
