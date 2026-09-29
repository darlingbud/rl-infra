"""Shared model resources and MJCF loader, without requiring an Isaac application."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from sim2real.artifacts.robot_asset import resolve_asset, sha256
from sim2real.backends.mujoco.model import MUJOCO_MAX_PHYSICS_TIMESTEP, inspect_model, load_model
from sim2real.motions.validation import MotionValidationError

ROOT = Path(__file__).resolve().parents[2]
MJCF = ROOT / 'assets/robots/go2/mujoco/asset_manifest.json'
URDF = ROOT / 'assets/robots/go2/isaaclab/asset_manifest.json'


class ModelTests(unittest.TestCase):
    def test_shared_models_have_same_named_joint_interface(self):
        mjcf, urdf = inspect_model(MJCF), resolve_asset(URDF)
        self.assertEqual(mjcf['robot_interface_id'], urdf['robot_interface_id'])
        self.assertEqual(set(mjcf['joint_names']), set(urdf['joints']))
        self.assertEqual(mjcf['base_body_name'], urdf['base_body_name'])
        self.assertEqual({p['name'] for p in mjcf['contacts']}, {p['name'] for p in urdf['contacts']})
        self.assertNotEqual(sha256(MJCF), sha256(URDF))

    def test_mjcf_is_not_accepted_as_training_urdf(self):
        with self.assertRaisesRegex(MotionValidationError, 'urdf only'):
            resolve_asset(MJCF)

    def test_mjcf_rejects_untracked_include_and_tampered_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            xml = root / 'scene.xml'
            xml.write_text('<mujoco><include file="missing.xml"/></mujoco>')
            manifest = root / 'asset_manifest.json'
            manifest.write_text(json.dumps({'format': 'mjcf', 'entrypoint': 'scene.xml',
                                            'files': {'scene.xml': sha256(xml)}}))
            with self.assertRaisesRegex(MotionValidationError, 'untracked dependency'):
                inspect_model(manifest)
            xml.write_text('<mujoco/>')
            with self.assertRaisesRegex(MotionValidationError, 'mujoco.hash'):
                inspect_model(manifest)

    @unittest.skipUnless(importlib.util.find_spec('mujoco'), 'MuJoCo not installed')
    def test_mujoco_loads_and_maps_all_joints(self):
        model, data, mapping = load_model(MJCF, 0.005)
        self.assertEqual((model.nq, model.nv, model.nu), (19, 18, 12))
        self.assertEqual(len(set(mapping['actuator_ids'])), 12)
        self.assertEqual(len(mapping['keybody_parent_ids']), 4)
        # Coarser steps are capped for contact fidelity, while finer requests are honoured.
        self.assertEqual(model.opt.timestep, MUJOCO_MAX_PHYSICS_TIMESTEP)
        self.assertEqual(load_model(MJCF, 0.001)[0].opt.timestep, 0.001)
