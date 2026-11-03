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


def test_g1_cli_real_motion_history_and_source_critic_updates(tmp_path):
    """Thin networks bound runtime; history/goal/H and 5x4 Critic stay explicit."""
    import subprocess
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    output = archive()/'cli-supermimic'
    cfg = prepare(tmp_path, algorithm='supermimic', manifest_path=manifest(), extra=[
        'observation.history_length=10', 'observation.future_frames=10',
        'algorithm.imagination.horizon=24', 'algorithm.imagination.batch_size=8',
        'execution.policy_microbatch=4', 'algorithm.critic_epochs=5',
        'algorithm.critic_minibatches=4', 'train.budget.algorithm_updates=2',
        'train.budget.real_vector_steps=12', 'machine.runs_dir='+str(output),
    ])
    # Preserve composed overrides rather than introducing a second smoke recipe.
    command = [sys.executable, '-m', 'rl_infra.cli.train', '--run-name', 'smoke', *cfg.overrides]
    result = subprocess.run(command, cwd=cfg.root, text=True, capture_output=True, timeout=240)
    archive().mkdir(parents=True, exist_ok=True)
    (archive()/'cli-smoke.log').write_text(result.stdout+'\n'+result.stderr)
    assert result.returncode == 0, result.stderr[-4000:]
    directory = output/cfg.config.name/'smoke'
    report = json.loads((directory/'training_result.json').read_text())
    assert report['status'] == 'completed'
    assert report['real_vector_steps'] == 10
    assert report['real_transitions'] == 20
    assert report['cache_pressure']['policy'] == 'pre_physics_pressure_v1'
    assert report['cache_pressure']['checks'] == 10
    assert report['cache_pressure']['releases'] <= 10
    assert report['policy_optimizer_steps'] == 2
    assert report['critic_optimizer_steps'] == 40
    assert report['imagined_transitions'] == 2*8*24
    assert report['phase_host_totals']['world_update_host_s'] > 0
    assert report['phase_host_totals']['actor_host_s'] > 0
    assert report['phase_host_totals']['critic_host_s'] > 0
    assert report['first_call_host_s']['actor_critic_update_host_s'] > 0
    assert report['checkpoint_and_diagnostics_s'] > 0 and report['export_s'] > 0
    rows = [json.loads(row) for row in (directory/'metrics.jsonl').read_text().splitlines()]
    assert rows[0]['phase'] == 'replay_warmup' and rows[-1]['phase'] == 'joint_learning'
    assert sum(row['phase_timings']['world_update_host_s'] for row in rows) == pytest.approx(
        report['phase_host_totals']['world_update_host_s'])
    assert report['physics_status']['capacity_overflow_worlds_seen'] == 0
    evaluation = json.loads((directory/'evaluation/final.json').read_text())
    assert evaluation['complete'] and len(evaluation['names']) == 40
    assert 0 <= evaluation['completed_clip_fraction'] <= 1
    assert len(evaluation['clips']) == 40
    clips = evaluation['clips']
    assert evaluation['normalized_return'] == pytest.approx(sum(v['normalized_return'] for v in clips)/40)
    assert evaluation['frame_weighted_normalized_return'] == pytest.approx(
        sum(v['total_reward'] for v in clips)/(.1*sum(v['planned_steps'] for v in clips)))
    assert all(v['mean_root_position_error_mm'] >= 0 and v['mean_global_tracked_body_error_mm'] >= 0 for v in clips)
    assert evaluation['evaluation_protocol']['action_clip'] == 20
    assert evaluation['evaluation_protocol']['holomotion_native_action_clip'] is None
    initial_evaluation = json.loads((directory/'evaluation/initial.json').read_text())
    assert initial_evaluation['complete'] and len(initial_evaluation['clips']) == 40
    events = EventAccumulator(str(directory/'tensorboard')).Reload()
    assert events.Scalars('Evaluation/normalized_return')[0].step == 0
    assert events.Scalars('Evaluation/normalized_return')[-1].step == 10
    assert events.Scalars('Evaluation/completed_clip_fraction')[-1].value == pytest.approx(evaluation['completed_clip_fraction'])
    assert events.Scalars('clock/critic_optimizer_steps')[-1].value == 40
    assert events.Scalars('Timing/critic_host_s')[-1].value > 0
    initial_diagnostic = json.loads((directory/'world_diagnostic_initial.json').read_text())
    assert not initial_diagnostic['available']
    diagnostic = json.loads((directory/'world_diagnostic_final.json').read_text())
    assert diagnostic['available'] and not diagnostic['unseen_physical_holdout']
    assert diagnostic['horizon'] == cfg.config.algorithm.world_model.rollout_window
    assert diagnostic['real_vector_steps'] == 10
    assert len(diagnostic['steps']) == diagnostic['horizon']
    assert events.Scalars('WorldModelDiagnostics/step_1/root_position_component_rmse_m')[-1].step == 10
    for tag in ('world_last_step_normalized_mse', 'actor_gradient_norm_before_clipping', 'imagined_survival'):
        assert events.Scalars('optimization/'+tag)
    policy = torch.jit.load(str(directory/'policy_export/policy.pt'), map_location='cpu')
    assert policy(torch.zeros(2,10,93),torch.zeros(2,730)).shape == (2,29)
    assert not (directory/'training_error.json').exists()
