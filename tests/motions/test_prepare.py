import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from test_asset_import import make_inputs
from rl_infra.motions.import_human2go2 import convert
from rl_infra.motions.prepare import angular_velocity, derivative, prepare
from rl_infra.motions.validation import inspect_motion, MotionValidationError


class PrepareTests(unittest.TestCase):
    def test_base_only_training_package_without_fk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            asset, source, config = make_inputs(root)
            convert(source, asset, config, root/'source')
            prepare(root/'source', asset, root/'training')
            result = inspect_motion(root/'training')
            self.assertEqual(result.manifest['profile'], 'training')
            self.assertEqual(result.arrays['body_names'].tolist(), ['base'])
            self.assertNotIn('base_pos_w', result.arrays)
            self.assertEqual(result.arrays['body_pos_w'].shape, (4,1,3))
            self.assertTrue((result.arrays['joint_vel'] == 0).all())

    def test_linear_velocity_and_rotational_velocity(self):
        t = np.arange(10)*.01
        positions = np.stack([2*t, -3*t, 0*t], axis=-1)
        np.testing.assert_allclose(derivative(positions,.01,False), np.tile([2,-3,0],(10,1)), atol=1e-12)
        quat = np.stack([np.cos(t/2), 0*t, 0*t, np.sin(t/2)], axis=-1)
        np.testing.assert_allclose(angular_velocity(quat,.01,False), np.tile([0,0,1],(10,1)), atol=1e-12)

    def test_loop_drops_duplicate_endpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            asset, source, config = make_inputs(root)
            settings = json.loads(config.read_text())
            settings['loop'] = {'mode':'repeat','start_frame':0,'end_frame_exclusive':4,'period_s':.06,
                                'cycle_translation_w':[0,0,0],'cycle_yaw_rad':0,'source_endpoint_included':True}
            config.write_text(json.dumps(settings))
            convert(source,asset,config,root/'source')
            prepare(root/'source',asset,root/'training')
            result = inspect_motion(root/'training')
            self.assertEqual(len(result.arrays['timestamps']),3)
            self.assertEqual(result.manifest['loop']['end_frame_exclusive'],3)
            self.assertEqual(result.manifest['loop']['period_s'],.06)

    def test_moving_loop_is_rejected_without_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            asset,source,config = make_inputs(root)
            settings = json.loads(config.read_text())
            settings['loop'] = {'mode':'repeat','start_frame':0,'end_frame_exclusive':4,'period_s':.08,
                                'cycle_translation_w':[1,0,0],'cycle_yaw_rad':0,'source_endpoint_included':False}
            config.write_text(json.dumps(settings))
            convert(source,asset,config,root/'source')
            with self.assertRaisesRegex(MotionValidationError,'moving/turning'):
                prepare(root/'source',asset,root/'training')
            self.assertFalse((root/'training').exists())


if __name__ == '__main__':
    unittest.main()
