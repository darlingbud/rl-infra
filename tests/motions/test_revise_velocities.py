from pathlib import Path
import tempfile
import unittest

import numpy as np

from rl_infra.motions.prepare import angular_velocity, derivative
from rl_infra.motions.revise_velocities import revise
from rl_infra.motions.validation import inspect_motion


class ReviseVelocitiesTests(unittest.TestCase):
    def test_drops_duplicate_endpoint_and_recomputes_periodic_velocities(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = Path(__file__).resolve().parents[2]
            source = project / "assets/motions/kuabu_freebase_dynamics_experimental"
            asset = project / "assets/robots/go2/isaaclab/asset_manifest.json"
            revise(source, asset, root / "new", "closed", "velocity-v1")
            result = inspect_motion(root / "new")
            a = result.arrays
            self.assertEqual(len(a["timestamps"]), 140)
            self.assertEqual(result.manifest["loop"]["mode"], "repeat")
            self.assertAlmostEqual(result.manifest["loop"]["period_s"], 2.8)
            np.testing.assert_array_equal(a["joint_vel"], derivative(a["joint_pos"].astype(np.float64), .02, True).astype(np.float32))
            np.testing.assert_array_equal(a["body_lin_vel_w"], derivative(a["body_pos_w"].astype(np.float64), .02, True).astype(np.float32))
            expected = np.stack([angular_velocity(a["body_quat_w"][:, i].astype(np.float64), .02, True)
                                 for i in range(a["body_quat_w"].shape[1])], axis=1).astype(np.float32)
            np.testing.assert_array_equal(a["body_ang_vel_w"], expected)


if __name__ == "__main__":
    unittest.main()
