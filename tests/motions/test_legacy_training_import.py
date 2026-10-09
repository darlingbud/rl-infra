from pathlib import Path
import tempfile
import unittest
import numpy as np

from rl_infra.artifacts.kinematics import matrix_quaternion, quaternion_matrix
from rl_infra.motions.import_legacy_training import convert_training
from rl_infra.motions.validation import inspect_motion, MotionValidationError

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT.parent/'source/unitree_rl_lab/unitree_rl_lab/tasks/mimic/robots/go2/jumping_jack/jumping_jack_11_3_50hz_mimic.npz'


class LegacyTests(unittest.TestCase):
    def test_quaternion_roundtrip_including_pi(self):
        q = np.array([[1.,0,0,0],[0,1.,0,0],[0,0,1.,0],[0,0,0,1.],[.5,.5,.5,.5]])
        rotation = quaternion_matrix(q)
        np.testing.assert_allclose(quaternion_matrix(matrix_quaternion(rotation)),rotation,atol=1e-12)

    def test_boss_11_3_preserved_and_complete(self):
        if not SOURCE.exists():
            self.skipTest('legacy source not present in standalone checkout')
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/'boss'
            arguments = (SOURCE,ROOT/'assets/robots/go2/isaaclab/asset_manifest.json',
                         ROOT/'backups/deprecated/configs/imports/boss_11_3.json',dest)
            report = convert_training(*arguments)
            bundle = inspect_motion(dest)
            with np.load(SOURCE) as old:
                np.testing.assert_array_equal(bundle.arrays['joint_pos'],old['joint_angles'])
                expected_base = old['base_positions'].copy()
                expected_base[:,2] += .005
                expected_feet = old['fk_positions'][:,[3,7,11,15]].copy()
                expected_feet[:,:,2] += .005
                np.testing.assert_array_equal(bundle.arrays['body_pos_w'][:,0],expected_base)
                np.testing.assert_array_equal(bundle.arrays['body_pos_w'][:,1:],expected_feet)
                np.testing.assert_array_equal(bundle.arrays['contact_state'],old['contacts'])
                raw_body = np.concatenate((old['base_positions'][:,None],old['fk_positions'][:,[3,7,11,15]]),axis=1)
                expected_velocity = np.gradient(raw_body.astype(np.float64),old['timestamps'],axis=0).astype(np.float32)
                np.testing.assert_array_equal(bundle.arrays['body_lin_vel_w'],expected_velocity)
            self.assertEqual(bundle.manifest['loop']['period_s'],1.82)
            self.assertFalse(bundle.manifest['loop']['source_endpoint_included'])
            self.assertEqual(bundle.arrays['body_ang_vel_w'].shape,(91,5,3))
            self.assertEqual(report['checks']['kinematics'],'passed')
            self.assertEqual(report['checks']['foot_sphere_ground'],'passed')
            self.assertFalse(report['training_ready'])
            self.assertIn('motion.npz',report['hashes'])
            with self.assertRaises(MotionValidationError):
                convert_training(*arguments)
