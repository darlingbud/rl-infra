from datetime import datetime, timezone
import unittest

from training_console.package_version import package_version, validate_checkpoint_version


class PackageVersionTests(unittest.TestCase):
    def test_beijing_date_and_final_checkpoint(self):
        # UTC November 2, but already November 3 in Beijing.
        seconds = datetime(2026, 11, 2, 16, tzinfo=timezone.utc).timestamp()
        self.assertEqual(package_version(7000, seconds), '20261103.model6999')
        self.assertEqual(package_version(1, seconds - 1), '20261102.model0')

    def test_invalid_iterations(self):
        for iterations in (0, -1, True, 7000.5, '7000'):
            with self.assertRaises(ValueError):
                package_version(iterations, 0)

    def test_checkpoint_mismatch_is_rejected_before_export(self):
        validate_checkpoint_version('20261102.model6999', '/run/model_6999.pt')
        with self.assertRaises(ValueError):
            validate_checkpoint_version('20261102.model6999', '/run/model_5999.pt')
        validate_checkpoint_version('v-legacy-attempt', '/run/model_6999.pt')
