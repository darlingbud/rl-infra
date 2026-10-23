"""Reference retiming and measured expert packaging, without IsaacLab/GPU."""
import copy
from pathlib import Path

import numpy as np
import pytest

from rl_infra.environment.motion.validation import inspect_motion
from rl_infra.environment.robot.kinematics import reference_fk_report
from rl_infra.environment.robot.robot_asset import resolve_asset, contained
from rl_infra.validation.collection.expert import retime_reference, rate_label, write_expert

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'assets/motions/panda_walk_sway_standard'
ASSET = ROOT/'assets/robots/go2/isaaclab/asset_manifest.json'


@pytest.mark.parametrize('rate', [.8, 1., 1.2])
def test_reference_rate_changes_cadence_not_sample_rate(tmp_path, rate):
    original = inspect_motion(SOURCE)
    output, effective = retime_reference(SOURCE, tmp_path/'reference', rate)
    a, b = original.arrays, output.arrays
    assert float(b['fps']) == 50.
    assert abs(effective-rate) < .002
    np.testing.assert_allclose(b['joint_pos'][[0,-1]], a['joint_pos'][[0,-1]], atol=1e-6)
    np.testing.assert_allclose(b['joint_vel'][[0,-1]], a['joint_vel'][[0,-1]]*effective, atol=1e-6)
    assert output.manifest['loop']['mode'] == 'none'
    assert output.manifest['provenance']['parameters']['physics_and_control_dt_unchanged']
    asset = resolve_asset(ASSET)
    reference_fk_report(output, contained(ASSET.parent, asset['entrypoint']), .005, .02)
    assert inspect_motion(SOURCE).hashes == original.hashes


@pytest.mark.parametrize('rate', [0., -1., float('inf'), float('nan')])
def test_invalid_reference_rate_rejected(rate):
    with pytest.raises(ValueError):
        rate_label(rate)


def test_expert_contains_recorded_values_not_reference(tmp_path):
    reference = inspect_motion(SOURCE)
    keys = ['joint_pos','joint_vel','body_pos_w','body_quat_w','body_lin_vel_w','body_ang_vel_w','contact_state']
    rows = [{k: reference.arrays[k][i].copy() for k in keys} for i in range(3)]
    # A translated measured rollout must remain translated, not become the reference.
    for row in rows:
        row['body_pos_w'][:,0] += .03
    rows[0]['contact_state'][:] = -1
    unchanged = copy.deepcopy(rows)
    provenance = dict(motion_id='test_recorded_expert', inputs=[], parameters={}, seed=42)
    result, report = write_expert(tmp_path/'expert', rows, reference, ASSET, provenance)
    np.testing.assert_allclose(result.arrays['body_pos_w'][0], rows[0]['body_pos_w'])
    assert result.manifest['contacts']['unknown_count'] == 4
    assert report['training_ready']
    for row, old in zip(rows, unchanged):
        for key in keys:
            np.testing.assert_array_equal(row[key], old[key])
    with pytest.raises(FileExistsError):
        write_expert(tmp_path/'expert', rows, reference, ASSET, provenance)
