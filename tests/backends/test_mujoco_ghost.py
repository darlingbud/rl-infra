"""Offline tests for the display-only reference ghost drawn in the MuJoCo scene."""
import unittest
from pathlib import Path

import numpy as np

try:
    import mujoco
    from sim2real.backends.mujoco.model import apply_reference_ghost, load_model
except ModuleNotFoundError:
    mujoco = None

ASSET = Path(__file__).resolve().parents[2] / 'assets/robots/go2/mujoco/asset_manifest.json'
TIMESTEP = 0.005


@unittest.skipIf(mujoco is None, 'Requires the MuJoCo environment')
class ReferenceGhostTests(unittest.TestCase):
    def test_plain_load_has_no_ghost(self):
        model, _, mapping = load_model(ASSET, TIMESTEP)
        self.assertEqual((model.nq, model.nv), (19, 18))
        self.assertNotIn('ghost', mapping)

    def test_ghost_is_non_colliding_and_posable(self):
        """The ghost must be drawable at an arbitrary reference pose and stay out of contact.

        It shares the scene with the policy robot, so a colliding or simulated ghost would
        change the very dynamics it is meant to be compared against.
        """
        model, data, mapping = load_model(ASSET, TIMESTEP, reference_ghost=True)
        ghost = mapping['ghost']
        bodies = {i for i in range(model.nbody)
                  if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) or '').startswith('ghost_')}
        self.assertTrue(bodies)
        geoms = [i for i in range(model.ngeom) if int(model.geom_bodyid[i]) in bodies]
        self.assertTrue(geoms)
        self.assertTrue((model.geom_contype[geoms] == 0).all())
        self.assertTrue((model.geom_conaffinity[geoms] == 0).all())
        robot_before = data.qpos[:19].copy()
        joints = np.linspace(-0.2, 0.2, 12)
        apply_reference_ghost(model, data, ghost, joints, [0.3, -0.2, 0.35], [1., 0., 0., 0.])
        np.testing.assert_allclose(data.qpos[ghost['qpos_base']:ghost['qpos_base'] + 3], [0.3, -0.2, 0.35])
        np.testing.assert_allclose(data.qpos[ghost['qpos_indices']], joints)
        base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'ghost_base')
        np.testing.assert_allclose(data.xpos[base], [0.3, -0.2, 0.35], atol=1e-9)
        np.testing.assert_allclose(data.qpos[:19], robot_before)

    def test_ghost_state_is_overwritten_and_not_integrated(self):
        model, data, mapping = load_model(ASSET, TIMESTEP, reference_ghost=True)
        ghost = mapping['ghost']
        for _ in range(5):
            mujoco.mj_step(model, data)
            apply_reference_ghost(model, data, ghost, np.zeros(12), [0., 0., 0.4], [1., 0., 0., 0.])
        np.testing.assert_allclose(data.qpos[ghost['qpos_base']:ghost['qpos_base'] + 3],
                                   [0., 0., 0.4], atol=1e-12)

    def test_reference_ghost_reuses_the_policy_mapping(self):
        """Attaching a ghost must not rename or renumber the policy robot's own joints."""
        model, _, mapping = load_model(ASSET, TIMESTEP, reference_ghost=True)
        plain, _, plain_mapping = load_model(ASSET, TIMESTEP)
        self.assertEqual(mapping['joint_names'], plain_mapping['joint_names'])
        self.assertEqual(mapping['joint_ids'], plain_mapping['joint_ids'])
        self.assertEqual(mapping['base_body_id'], plain_mapping['base_body_id'])
        self.assertEqual(model.opt.timestep, plain.opt.timestep)
        # The ghost brings no motors: the policy robot's actuator count must not change.
        self.assertEqual(model.nu, plain.nu)
        self.assertEqual(len(mapping['actuator_ids']), 12)


if __name__ == '__main__':
    unittest.main()
