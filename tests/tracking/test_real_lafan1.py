"""Opt-in real public G1 data: independent oracle and bounded physical runs."""
import importlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

from rl_infra.learning.runtime.tracking.factory import load_task
from tests.tracking.test_gpu_lifecycle import prepare

pytestmark = pytest.mark.skipif(os.environ.get('TRACKING_REAL_LAFAN1') != '1',reason='opt-in downloaded public LAFAN1 data')


def archive():
    return Path(os.environ.get('TRACKING_REAL_OUTPUT','runs/tracking-lafan1-20261030')).resolve()


def manifest():
    return Path(os.environ.get('TRACKING_LAFAN1_MANIFEST','imports/supermimic-lafan1/hdf5/manifest.json')).resolve()


def test_downloaded_full_clips_match_original_reader_and_converter(tmp_path,monkeypatch):
    torch.set_num_threads(1)
    source = Path(os.environ['HOLOMOTION_SOURCE']).resolve()
    monkeypatch.syspath_prepend(str(source))
    monkeypatch.setattr(sys,'dont_write_bytecode',True)
    cfg = prepare(tmp_path,algorithm='ppo',manifest_path=manifest())
    model,motion,mdp = load_task(cfg.config,cfg.paths(),tmp_path/'models',device='cpu')
    assert len(motion.names) == 40
    source_motion = importlib.import_module('holomotion.src.env.reference_tracking.motion')
    source_converter = importlib.import_module('holomotion.scripts.training.prepare_supermimic_lafan1')
    expected = source_motion.MotionLib.from_hdf5(manifest(),mdp.kin,cfg.paths()['robot.urdf'],'cpu')
    assert motion.names == expected.names
    errors = {}
    for field in ('root_p','root_R','root_v','root_w','q','qd','body_p','body_R','body_v','body_w'):
        left,right = getattr(motion,field),getattr(expected,field)
        error = float((left-right).abs().max())
        errors[field] = error
        # Large world coordinates produce cancellation in FP32 velocity
        # differences. Bound the absolute effect and report it explicitly.
        tolerance = 1e-3 if field in ('root_v','root_w','body_v','body_w') else 3e-5
        torch.testing.assert_close(left,right,atol=tolerance,rtol=3e-4,msg=field)
    from rl_infra.environment.motion.prepare_reference_lafan1 import resample_csv
    path = Path('imports/supermimic-lafan1/source/g1')
    for csv in sorted(path.glob('*.csv')):
        raw = np.loadtxt(csv,delimiter=',')
        np.testing.assert_array_equal(resample_csv(raw),source_converter.resample_csv(raw))
    output = archive()
    output.mkdir(parents=True,exist_ok=True)
    (output/'real_data_golden.json').write_text(json.dumps({'clips':len(motion.names),
        'frames':motion.num_frames,'max_absolute_errors':errors,
        'conversion':'all 40 clips exactly equal to original converter',
        'scope':'fixed public training dataset; not an unseen-motion evaluation'},indent=2)+'\n')


@pytest.mark.parametrize('algorithm',['supermimic','ppo'])
def test_bounded_gpu_lifecycle_on_all_40_real_clips(algorithm):
    from rl_infra.learning.runtime.tracking.runner import run
    torch.set_num_threads(1)
    inputs = archive()/(algorithm+'-inputs')
    inputs.mkdir(parents=True,exist_ok=False)
    cfg = prepare(inputs,algorithm=algorithm,manifest_path=manifest())
    output = archive()/(algorithm+'-real')
    result = run(cfg,output)
    assert result['status'] == 'completed'
    assert result['run_increments']['policy_optimizer_steps'] > 0
    assert result['algorithm_updates'] == 4
    assert result['physics_status']['capacity_overflow_worlds_seen'] == 0
    evaluation = json.loads((output/'evaluation/final.json').read_text())
    assert len(evaluation['names']) == 40 and evaluation['complete']
    assert (output/'checkpoints/final.pt').is_file()
    assert (output/'policy_export/policy.pt').is_file()
