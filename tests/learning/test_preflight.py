"""End-to-end resource preparation and training CLI preflight, without physics."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tests/motions'))
from test_asset_import import make_inputs
from test_validation import fixture, describe, write_package
from rl_infra.motions.import_human2go2 import convert
from rl_infra.motions.prepare import prepare
from rl_infra.motions.validation import inspect_motion
from rl_infra.cli.train import main


class PreflightTests(unittest.TestCase):
    def test_training_requires_50hz_before_asset_or_physics_initialization(self):
        from types import SimpleNamespace as NS
        from unittest.mock import patch
        from rl_infra.learning.preflight import preflight
        from rl_infra.config.runtime import compose_experiment
        experiment = compose_experiment(ROOT,['motion.bundle=assets/motions/kaihe0915'])
        for fps in (25.,100.,0.,float('nan')):
            with self.subTest(fps=fps), \
                 patch('rl_infra.learning.preflight.inspect_motion',return_value=NS(arrays={'fps':fps})), \
                 patch('rl_infra.learning.preflight.resolve_asset',side_effect=AssertionError('must fail before model checks')):
                with self.assertRaisesRegex(ValueError,'must be 50 Hz'):
                    preflight(experiment)

    def test_kuabu_requires_keybodies_and_known_contacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            asset, source, config = make_inputs(root)
            convert(source,asset,config,root/'source')
            prepare(root/'source',asset,root/'training')
            arguments = ['--project-root',str(ROOT),'--preflight',
                         f'robot.asset_manifest={asset}',f'motion.bundle={root / "training"}', 'train.num_envs=4']
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out),contextlib.redirect_stderr(err):
                self.assertEqual(main(arguments),1)
            self.assertIn('missing keybodies',err.getvalue())
            m = inspect_motion(root/'training').manifest
            arrays, _ = fixture(training=True)
            arrays['contact_state'][:] = -1
            m['contacts']['unknown_count'] = 16
            describe(arrays,m)
            write_package(root/'training',arrays,m)
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out),contextlib.redirect_stderr(err):
                self.assertEqual(main(arguments),1)
            self.assertIn('requires known binary contact labels',err.getvalue())

    def test_prepared_reference_and_asset_reach_runner_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            asset, source, config = make_inputs(root)
            convert(source,asset,config,root/'source')
            prepare(root/'source',asset,root/'training')
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = main(['--project-root',str(ROOT),'--preflight',
                             'motion.bundle=assets/motions/kaihe0915',
                             'train.num_envs=4'])
            self.assertEqual(code,0,err.getvalue())
            report = json.loads(out.getvalue())
            self.assertEqual(report['status'],'preflight_passed')
            self.assertFalse(report['simulation_verified'])
            self.assertEqual(report['policy_interface']['observations']['actor']['dimension'],64)
            self.assertIsNone(report['policy_interface']['observations']['critic'])
            self.assertNotIn('isaaclab',sys.modules)

    def test_missing_new_resources_reported_before_simulation(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(['--project-root',str(ROOT),'--preflight'])
        self.assertEqual(code,1)
        self.assertIn('select an explicit trajectory',err.getvalue())


if __name__ == '__main__':
    unittest.main()
