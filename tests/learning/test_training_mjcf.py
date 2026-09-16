"""Run with m2kdr: same-source MJCF provenance, inertials and reproducibility."""
import unittest
from pathlib import Path
import numpy as np
from sim2real.backends.mujoco.model import load_model
from sim2real.backends.mujoco.training_model import convert, verify_inertials


ROOT=Path(__file__).resolve().parents[2]
ASSET=ROOT/'assets/robots/go2/mujoco_training'
URDF=ROOT/'assets/robots/go2/isaaclab/urdf/go2_description.urdf'


class TrainingModelTests(unittest.TestCase):
    def test_reproducible_conversion(self):
        self.assertEqual(convert(URDF,ASSET/'legacy_template.xml'),(ASSET/'model.xml').read_text())

    def test_inertials_and_direct_torque_actuators(self):
        import mujoco
        model,_,mapping=load_model(ASSET/'asset_manifest.json',.004)
        report=verify_inertials(model,URDF)
        self.assertEqual(report['links_checked'],31)
        self.assertAlmostEqual(report['total_mass_kg'],16.087)
        ids=mapping['qvel_indices']
        for values in (model.dof_damping,model.dof_frictionloss,model.dof_armature):
            np.testing.assert_array_equal(values[ids],0)
        np.testing.assert_array_equal(model.actuator_biastype,mujoco.mjtBias.mjBIAS_NONE)
        self.assertEqual(mapping['keybody_parent_ids'],[model.body(n).id for n in mapping['keybody_names']])
        model.body_mass[mapping['base_body_id']]+=.1
        with self.assertRaisesRegex(ValueError,'inertial mismatch'):
            verify_inertials(model,URDF)


if __name__=='__main__': unittest.main()
