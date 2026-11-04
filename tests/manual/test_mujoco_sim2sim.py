"""Headless regressions for direct sim2sim state frames and explicit zero overrides."""
from types import SimpleNamespace
import unittest

import mujoco
import numpy as np

from rl_infra.validation.evaluation.mujoco import base_angular_velocity, apply_passive_dynamics


class BaseVelocityTests(unittest.TestCase):
    def test_link_angular_velocity_matches_imu_not_rotated_inertial_axes(self):
        model = mujoco.MjModel.from_xml_string('''
        <mujoco><worldbody><body name="base">
          <freejoint/>
          <inertial pos=".02 0 -.005" quat=".70710678 0 .70710678 0"
                    mass="6.9" diaginertia=".107 .098 .024"/>
          <geom size=".1" contype="0" conaffinity="0"/>
          <site name="imu" pos="-.02557 0 .04232"/>
        </body></worldbody><sensor><gyro site="imu"/></sensor></mujoco>''')
        data = mujoco.MjData(model)
        base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'base')
        for quaternion in ([1., 0., 0., 0.], [.5, .5, .5, .5]):
            data.qpos[3:7] = quaternion
            data.qvel[:] = [.1, .2, .3, 1., 2., 3.]
            mujoco.mj_forward(model, data)
            actual = base_angular_velocity(model, data, base)
            np.testing.assert_allclose(actual, data.sensordata[:3], atol=1e-12)
            old = np.zeros(6)
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, base, old, 1)
            self.assertGreater(float(np.max(np.abs(old[:3]-actual))), 1.)


class PassiveDynamicsTests(unittest.TestCase):
    names = ['FR_calf_joint', 'FL_hip_joint', 'RR_thigh_joint']
    indices = np.array([8, 6, 7])

    def model(self):
        return SimpleNamespace(dof_damping=np.full(9, 2.), dof_frictionloss=np.full(9, .2))

    def test_explicit_scalar_zero_clears_xml_defaults_only_for_selected_joints(self):
        model = self.model()
        config = SimpleNamespace(robot=SimpleNamespace(joint_friction=0., viscous_friction=0.))
        apply_passive_dynamics(config, model, self.indices, self.names)
        np.testing.assert_array_equal(model.dof_damping[:6], np.full(6, 2.))
        np.testing.assert_array_equal(model.dof_frictionloss[:6], np.full(6, .2))
        np.testing.assert_array_equal(model.dof_damping[self.indices], np.zeros(3))
        np.testing.assert_array_equal(model.dof_frictionloss[self.indices], np.zeros(3))

    def test_none_preserves_xml_and_mapping_is_name_ordered_including_zero(self):
        model = self.model()
        config = SimpleNamespace(robot=SimpleNamespace(joint_friction=None, viscous_friction=None))
        apply_passive_dynamics(config, model, self.indices, self.names)
        np.testing.assert_array_equal(model.dof_damping, np.full(9, 2.))
        np.testing.assert_array_equal(model.dof_frictionloss, np.full(9, .2))
        config.sim.robot.models.mujoco.joint_friction = {'hip_joint': .25, 'thigh_joint': .15, 'calf_joint': .9}
        config.sim.robot.models.mujoco.viscous_friction = {'hip_joint': .1, 'thigh_joint': 0., 'calf_joint': .2}
        apply_passive_dynamics(config, model, self.indices, self.names)
        np.testing.assert_allclose(model.dof_frictionloss[self.indices], [.9, .25, .15])
        np.testing.assert_allclose(model.dof_damping[self.indices], [.2, .1, 0.])


if __name__ == '__main__':
    unittest.main()
