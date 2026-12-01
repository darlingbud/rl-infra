"""Independent integration validation of configured Mimic task boundaries."""

import json
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def test_standalone_mimic_integration_reports_synthetic_boundary_evidence():
    completed = subprocess.run(
        [sys.executable, "scripts/validate_mimic_integration.py", "--json"],
        cwd=PROJECT,
        check=True,
        capture_output=True,
        text=True,
    )

    report = json.loads(completed.stdout)
    assert report["task_interface_validation"] == "passed"
    assert report["robot_state_source"] == "synthetic_reference_playback"
    assert report["real_backend_validation"] == "not_accepted"
    assert report["checks"]["full_duration_rsi_feedback"]
    assert report["checks"]["final_frame_timeout_overlap"]
    assert report["checks"]["slot_local_reset"]
    assert report["rllib_metrics"]["synthetic"]["tracking_completion"]["count"] > 0
