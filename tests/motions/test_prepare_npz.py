"""Standalone NPZ to complete training-bundle conversion tests."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from sim2real.motions.prepare_npz import prepare_npz
from sim2real.motions.validation import inspect_motion


ROOT = Path(__file__).resolve().parents[2]
ASSET = ROOT / "assets/robots/go2/isaaclab/asset_manifest.json"
SOURCE_BUNDLE = ROOT / "assets/motions/side_step_keyframe"


class PrepareNpzTests(unittest.TestCase):
    def test_explicit_retime_and_sphere_contacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary)/'source.npz'
            q = np.tile([0.,.8,-1.5],(198,4))
            np.savez(source, fps=np.array(59), root_pos=np.tile([0.,0.,.32],(198,1)),
                     root_rot=np.tile([1.,0.,0.,0.],(198,1)),dof_pos=q)
            names = [f'{leg}_{part}_joint' for leg in ('FL','FR','RL','RR') for part in ('hip','thigh','calf')]
            kw = dict(adapter='gmr',fps=50,motion_id='test',revision='1',joint_names=names,
                      quaternion_order='wxyz',contacts_mode='infer',contact_geometry='collision_spheres')
            with self.assertRaisesRegex(ValueError,'grid'):
                prepare_npz(source,ASSET,Path(temporary)/'strict',**kw)
            prepare_npz(source,ASSET,Path(temporary)/'retimed',time_grid='retime',base_height_offset=.0051,**kw)
            m = inspect_motion(Path(temporary)/'retimed')
            self.assertEqual(len(m.arrays['timestamps']),168)
            self.assertAlmostEqual(m.arrays['timestamps'][-1],3.34)
            np.testing.assert_allclose(m.arrays['body_pos_w'][:,0,2],.3251)
            self.assertTrue(np.isin(m.arrays['contact_state'],[0,1]).all())
            self.assertEqual(len(m.manifest['contacts']['parameters']['collision_spheres']),4)
            self.assertAlmostEqual(m.manifest['provenance']['parameters']['time_scale'],3.34/(197/59))

    def test_canonical_single_npz_becomes_complete_training_bundle(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "prepared"
            report = prepare_npz(SOURCE_BUNDLE / "motion.npz", ASSET, output,
                adapter="canonical", fps=50, motion_id="prepared-test", revision="1",
                contacts_mode="preserve")
            motion = inspect_motion(output)
            self.assertEqual(set(path.name for path in output.iterdir()),
                             {"motion.npz", "motion_manifest.json", "validation.json"})
            self.assertEqual(motion.manifest["profile"], "training")
            self.assertEqual(motion.arrays["body_pos_w"].shape[1], 5)
            self.assertEqual(motion.arrays["fps"].shape, ())
            self.assertEqual(report["checks"]["kinematics"], "passed")
            self.assertEqual(report["checks"]["dynamics_and_tracking"], "not_run")

    def test_missing_unnamed_joint_mapping_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "input.npz"
            np.savez(source, time=np.arange(2) / 50, qpos=np.zeros((2, 19)),
                     contacts=np.ones((2, 4), dtype=np.int8))
            with self.assertRaisesRegex(Exception, "joint_names"):
                prepare_npz(source, ASSET, Path(temporary) / "out",
                    adapter="keyframe-studio", fps=50, motion_id="bad", revision="1",
                    contacts_mode="preserve")
            self.assertFalse((Path(temporary) / "out").exists())


if __name__ == "__main__":
    unittest.main()
