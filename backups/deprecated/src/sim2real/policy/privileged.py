# Archived historical reward/observation contract; not part of active runtime.
"""Critic-only DR terms; scalar widths and policy-joint ordered vectors."""
DR_WIDTHS = {'dr_mass': 2, 'dr_com': 3, 'dr_material': 3,
             'dr_kp': None, 'dr_kd': None, 'dr_strength': None,
             'dr_encoder_offset': None, 'dr_target_bias': None,
             'dr_delay': 1, 'dr_tau': 1, 'dr_push_remaining': 1,
             'dr_filtered_target': None, 'dr_previous_target': None,
             'dr_noise_amplitude': 7, 'dr_push_bounds': 4,
             'dr_foot_force': 12, 'dr_foot_force_remaining': 1, 'dr_foot_force_wait': 1}
NOISE_ORDER = ('motion_anchor_orientation','projected_gravity','base_ang_vel',
               'joint_pos_rel','joint_vel_rel','joint_pos','joint_vel')
