"""Archived historical asset-directory alias tests."""
import unittest

from omegaconf import OmegaConf

from sim2real.config.asset_paths import GO2_DIRECTORY_ALIASES, normalize_asset_paths


class AssetPathsTests(unittest.TestCase):
    def test_old_relative_paths_are_mapped_without_changing_other_settings(self):
        for old, new in GO2_DIRECTORY_ALIASES.items():
            with self.subTest(old=old):
                path = f'assets/robots/go2/{old}/asset_manifest.json'
                c = OmegaConf.create({'robot': {'asset_manifest': path,
                    'stiffness': 50., 'models': {'mujoco': {'asset_manifest': path},
                    'isaaclab': {'asset_manifest': path}}}})
                normalize_asset_paths(c)
                expected = f'assets/robots/go2/{new}/asset_manifest.json'
                self.assertEqual(c.robot.asset_manifest, expected)
                self.assertEqual(c.robot.models.mujoco.asset_manifest, expected)
                self.assertEqual(c.robot.models.isaaclab.asset_manifest, expected)
                self.assertEqual(c.robot.stiffness, 50.)
                normalize_asset_paths(c)
                self.assertEqual(c.robot.asset_manifest, expected)

    def test_custom_absolute_and_unselected_paths_are_untouched(self):
        for value in (None, '/custom/assets/robots/go2/b56123ea2bf0/asset_manifest.json',
                      'assets/robots/go2/custom/asset_manifest.json'):
            c = OmegaConf.create({'robot': {'asset_manifest': value}})
            normalize_asset_paths(c)
            self.assertEqual(c.robot.asset_manifest, value)
