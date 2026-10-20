"""Protocol acceptance tests using synthetic data, independent of simulators."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from rl_infra.cli.motion import main
from rl_infra.environment.motion.validation import MotionValidationError, inspect_motion, validate_arrays


def fixture(training=False):
    legs = ("FL", "FR", "RL", "RR")
    arrays = {
        "timestamps": np.arange(4, dtype=np.float64) / 50,
        "joint_names": np.array([f"{leg}_{joint}_joint" for leg in legs for joint in ("hip", "thigh", "calf")]),
        "joint_pos": np.zeros((4, 12), dtype=np.float32),
        "contact_names": np.array([f"{leg}_foot" for leg in legs]),
        "contact_state": np.ones((4, 4), dtype=np.int8),
    }
    if training:
        arrays.update(fps=np.array(50., dtype=np.float64), joint_vel=np.zeros((4, 12), np.float32),
                      body_names=np.array(["base", *arrays["contact_names"]]),
                      body_pos_w=np.zeros((4, 5, 3), np.float32),
                      body_quat_w=np.tile(np.array([1, 0, 0, 0], np.float32), (4, 5, 1)),
                      body_lin_vel_w=np.zeros((4, 5, 3), np.float32),
                      body_ang_vel_w=np.zeros((4, 5, 3), np.float32))
    else:
        arrays.update(base_pos_w=np.zeros((4, 3), np.float64),
                      base_quat_w=np.tile([1., 0., 0., 0.], (4, 1)))
    manifest = {
        "schema_version": "1.0", "profile": "training" if training else "source",
        "motion_id": "synthetic-test", "revision": "1", "robot_interface_id": "go2",
        "asset": {"id": "test-only", "version": "1", "manifest_sha256": "0" * 64},
        "base_body_name": "base",
        "coordinates": {"handedness": "right", "up_axis": "Z", "quaternion_order": "wxyz",
                        "rotation_direction": "local_to_world", "units": "SI",
                        "base_axes": {"x": "forward", "y": "left", "z": "up"},
                        "world_origin": "synthetic test origin", "initial_heading_rad": 0.},
        "environment": {"kind": "flat", "ground_height_m": 0.},
        "sampling": {"frames": 4, "mode": "uniform", "fps": 50., "span_s": .06},
        "loop": {"mode": "none"},
        "contacts": {"points": [{"name": name, "body_name": name, "local_position_m": [0, 0, 0]}
                                for name in arrays["contact_names"].tolist()],
                     "source": "synthetic", "method": "constant", "parameters": {}, "unknown_count": 0},
        "provenance": {"inputs": [], "generator": {"name": "unit-test", "version": "1"},
                       "parameters": {}, "seed": None, "parent": None},
        "processing": [], "arrays": {}, "files": {"motion.npz": {"sha256": "0" * 64}},
    }
    describe(arrays, manifest)
    return arrays, manifest


def describe(arrays, manifest):
    manifest["arrays"] = {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in arrays.items()}


def write_package(root, arrays, manifest):
    np.savez(root / "motion.npz", **arrays)
    manifest["files"]["motion.npz"]["sha256"] = hashlib.sha256((root / "motion.npz").read_bytes()).hexdigest()
    (root / "motion_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


class MotionTests(unittest.TestCase):
    def test_source_and_training_inspection_is_read_only_and_partial(self):
        for training in (False, True):
            with self.subTest(training=training), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                a, m = fixture(training)
                write_package(root, a, m)
                before = {p.name: p.read_bytes() for p in root.iterdir()}
                result = inspect_motion(root)
                self.assertFalse(result.arrays["joint_pos"].flags.writeable)
                self.assertEqual(result.report()["status"], "partial")
                self.assertFalse(result.report()["training_ready"])
                self.assertEqual(before, {p.name: p.read_bytes() for p in root.iterdir()})

    def test_reject_bad_arrays(self):
        cases = [
            ("timestamps", lambda a: a["timestamps"].__setitem__(1, 0)),
            ("timestamps", lambda a: a["timestamps"].__setitem__(0, .001)),
            ("joint_names", lambda a: a["joint_names"].__setitem__(0, a["joint_names"][1])),
            ("joint_pos", lambda a: a["joint_pos"].__setitem__((0, 0), np.nan)),
            ("contact_state", lambda a: a["contact_state"].__setitem__((0, 0), 2)),
            ("quaternion", lambda a: a["base_quat_w"].__setitem__((0, 0), 2)),
            ("quaternion", lambda a: a["base_quat_w"].__setitem__((1, 0), -1)),
            ("joint_pos", lambda a: a.update(joint_pos=np.zeros((4, 11), np.float32))),
            ("contact_state", lambda a: a.update(contact_state=a["contact_state"].astype(bool))),
        ]
        for path, mutate in cases:
            with self.subTest(path=path, mutate=mutate):
                a, m = fixture()
                mutate(a)
                describe(a, m)
                with self.assertRaisesRegex(MotionValidationError, path):
                    validate_arrays(a, m)

    def test_manifest_disagrees_with_arrays(self):
        a, m = fixture()
        m["arrays"]["joint_pos"]["dtype"] = "float64"
        with self.assertRaisesRegex(MotionValidationError, "differs from manifest"):
            validate_arrays(a, m)

    def test_nonuniform_source_supported_training_rejected(self):
        for training in (False, True):
            a, m = fixture(training)
            a["timestamps"][1] = .019
            m["sampling"].update(mode="nonuniform", fps=None)
            if training:
                with self.assertRaisesRegex(MotionValidationError, "training requires uniform"):
                    validate_arrays(a, m)
            else:
                validate_arrays(a, m)

    def test_unknown_contact_preserved_and_counted(self):
        a, m = fixture()
        a["contact_state"][0, 0] = -1
        with self.assertRaisesRegex(MotionValidationError, "unknown label count"):
            validate_arrays(a, m)
        m["contacts"]["unknown_count"] = 1
        validate_arrays(a, m)
        self.assertEqual(a["contact_state"][0, 0], -1)

    def test_fps_is_not_assumed_50(self):
        a, m = fixture(True)
        a["timestamps"] = np.arange(4, dtype=np.float64) / 100
        a["fps"] = np.array(100., dtype=np.float64)
        m["sampling"].update(fps=100., span_s=.03)
        validate_arrays(a, m)
        m["sampling"]["fps"] = 50.
        with self.assertRaisesRegex(MotionValidationError, "timestamps do not match"):
            validate_arrays(a, m)

    def test_loop_period_uses_frame_count_not_last_timestamp(self):
        a, m = fixture(True)
        m["loop"] = {"mode": "repeat", "start_frame": 0, "end_frame_exclusive": 4,
                     "period_s": .08, "cycle_translation_w": [.2, 0, 0], "cycle_yaw_rad": .1,
                     "source_endpoint_included": False}
        validate_arrays(a, m)
        m["loop"]["period_s"] = .06
        with self.assertRaisesRegex(MotionValidationError, "interval frame count"):
            validate_arrays(a, m)

    def test_training_rejects_duplicate_base_and_missing_base(self):
        a, m = fixture(True)
        m["base_body_name"] = "missing"
        with self.assertRaisesRegex(MotionValidationError, "base_body_name"):
            validate_arrays(a, m)
        m["base_body_name"] = "base"
        a["base_pos_w"] = np.zeros((4, 3), np.float32)
        describe(a, m)
        with self.assertRaisesRegex(MotionValidationError, "unsupported fields"):
            validate_arrays(a, m)

    def test_events_must_point_to_current_time_grid(self):
        a, m = fixture()
        m["events"] = [{"name": "touchdown", "source": "test", "time_s": .02, "frame_index": 1}]
        validate_arrays(a, m)
        m["events"][0]["frame_index"] = 2
        with self.assertRaisesRegex(MotionValidationError, "frame and time differ"):
            validate_arrays(a, m)

    def test_reject_wrong_version_and_coordinates(self):
        for key, value in (("quaternion_order", "xyzw"), ("up_axis", "Y")):
            a, m = fixture()
            m["coordinates"][key] = value
            with self.assertRaisesRegex(MotionValidationError, key):
                validate_arrays(a, m)
        a, m = fixture()
        m["schema_version"] = "2.0"
        with self.assertRaisesRegex(MotionValidationError, "schema_version"):
            validate_arrays(a, m)

    def test_extensions_require_description(self):
        a, m = fixture()
        a["ext_target"] = np.zeros((4, 3))
        describe(a, m)
        with self.assertRaisesRegex(MotionValidationError, "description"):
            validate_arrays(a, m)
        m["arrays"]["ext_target"]["description"] = "Synthetic target position, world frame, m"
        validate_arrays(a, m)

    def test_hash_tampering_and_pickle_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, m = fixture()
            write_package(root, a, m)
            with (root / "motion.npz").open("ab") as stream:
                stream.write(b"tampered")
            with self.assertRaisesRegex(MotionValidationError, "checksum mismatch"):
                inspect_motion(root)
            a["ext_object"] = np.array([{}], dtype=object)
            describe(a, m)
            write_package(root, a, m)
            with self.assertRaisesRegex(MotionValidationError, "allow_pickle=False"):
                inspect_motion(root)

    def test_cli_missing_file_and_valid_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main([tmp]), 1)
            self.assertEqual(json.loads(output.getvalue())["status"], "failed")
            a, m = fixture()
            write_package(Path(tmp), a, m)
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main([tmp]), 0)
            self.assertFalse(json.loads(output.getvalue())["training_ready"])

    def test_duplicate_json_keys_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "motion_manifest.json").write_text('{"profile":"source","profile":"training"}')
            with self.assertRaisesRegex(MotionValidationError, "duplicate JSON key"):
                inspect_motion(root)

    def test_corrupt_archive_is_reported_without_traceback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, m = fixture()
            write_package(root, a, m)
            damaged = (root / "motion.npz").read_bytes()[:64]
            (root / "motion.npz").write_bytes(damaged)
            m["files"]["motion.npz"]["sha256"] = hashlib.sha256(damaged).hexdigest()
            (root / "motion_manifest.json").write_text(json.dumps(m))
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(main([tmp]), 1)
            self.assertEqual(json.loads(output.getvalue())["status"], "failed")

    def test_package_import_has_no_numpy_or_backend_side_effects(self):
        subprocess.run([sys.executable, "-B", "-c",
                        "import sys, rl_infra; assert not set(sys.modules).intersection("
                        "{'numpy','torch','isaaclab','isaacsim','mujoco','unitree_sdk2py'})"], check=True)


if __name__ == "__main__":
    unittest.main()
