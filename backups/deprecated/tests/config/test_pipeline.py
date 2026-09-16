"""Archived pipeline composition tests; pipeline configs are no longer active."""

import contextlib
import io
from pathlib import Path
import unittest
import shutil
import tempfile

from sim2real.cli.pipeline import _expand, _load, main
from sim2real.config.runtime import compose_experiment


ROOT = Path(__file__).resolve().parents[2]


class PipelineTests(unittest.TestCase):
    def setUp(self):
        # Archived templates are fixtures only, not active project configs.
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.fixture_root = Path(temporary.name)
        shutil.copytree(ROOT/'configs', self.fixture_root/'configs')
        shutil.copytree(ROOT/'backups/deprecated/configs/pipeline',
                        self.fixture_root/'configs/pipeline')
        shutil.copy2(ROOT/'pyproject.toml', self.fixture_root/'pyproject.toml')

    def test_delivery_pipeline_is_ordered_and_has_manual_real_gate(self):
        config = _load(self.fixture_root, "stepping_delivery", [])
        self.assertEqual(
            [stage["id"] for stage in config["stages"]],
            ["phase1", "phase2", "export", "isaaclab", "sim2sim_same",
             "sim2sim_alternate", "sdk", "real"],
        )
        self.assertEqual(config["stages"][-1]["kind"], "manual_gate")

    def test_phase_algorithms_have_deliberately_different_learning_rates(self):
        phase1 = compose_experiment(ROOT, ["algorithm=ppo_phase1"])
        phase2 = compose_experiment(ROOT, ["algorithm=ppo_phase2"])
        self.assertEqual(phase1.config.algorithm.learning_rate, 1e-3)
        self.assertEqual(phase1.config.algorithm.schedule, "adaptive")
        self.assertEqual(phase2.config.algorithm.learning_rate, 1e-5)
        self.assertEqual(phase2.config.algorithm.schedule, "fixed")

    def test_runtime_stage_output_substitution(self):
        context = {"stage": {"phase1": {"checkpoint": "/tmp/model_300.pt"}}}
        self.assertEqual(_expand("train.checkpoint={stage.phase1.checkpoint}", context),
                         "train.checkpoint=/tmp/model_300.pt")

    def test_dry_run_does_not_create_pipeline_directory(self):
        run_name = "unit-test-dry-run"
        target = self.fixture_root / "runs" / "pipelines" / "stepping_delivery" / run_name
        self.assertFalse(target.exists())
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(main(["stepping_delivery", "--project-root", str(self.fixture_root),
                                   "--run-name", run_name, "--dry-run"]), 0)
        self.assertFalse(target.exists())


if __name__ == "__main__":
    unittest.main()
