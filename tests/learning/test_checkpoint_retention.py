"""Checkpoint publication and retirement without simulation or a GPU."""
from pathlib import Path

import pytest

from rl_infra.config.experiment import compose_experiment, ConfigurationError
from rl_infra.learning.algorithm.checkpoints import save_checkpoint

ROOT = Path(__file__).resolve().parents[2]


def write(path):
    Path(path).write_bytes(b'complete checkpoint')


@pytest.mark.parametrize('profile', ['mimic', 'amp_yaw_turn', 'amp_multi_turn'])
def test_default_frequency_and_retention(profile):
    config = compose_experiment(ROOT, [f'experiment={profile}']).config
    assert config.train.save_interval == 500
    assert config.train.keep_last_checkpoints == 5


@pytest.mark.parametrize('value', ['0', '-1', 'true', '1.5'])
@pytest.mark.parametrize('profile', ['mimic', 'amp_multi_turn'])
def test_invalid_retention_rejected(profile, value):
    with pytest.raises((ConfigurationError, ValueError)):
        compose_experiment(ROOT, [f'experiment={profile}', f'train.keep_last_checkpoints={value}'])


def test_retains_five_by_iteration_and_final_not_mtime(tmp_path):
    for iteration in range(0, 7000, 500):
        save_checkpoint(tmp_path/f'model_{iteration}.pt', write, 5)
        assert len(list(tmp_path.glob('model_*.pt'))) <= 5
    save_checkpoint(tmp_path/'model_6999.pt', write, 5)
    assert {p.name for p in tmp_path.glob('model_*.pt')} == {
        'model_5000.pt', 'model_5500.pt', 'model_6000.pt', 'model_6500.pt', 'model_6999.pt'}
    assert not list(tmp_path.glob('.checkpoint-save-*'))


def test_failed_write_preserves_all_previous_and_target(tmp_path):
    for iteration in (0, 100, 200):
        (tmp_path/f'model_{iteration}.pt').write_bytes(b'old')
    def fail(path):
        Path(path).write_bytes(b'partial')
        raise OSError('disk full')
    with pytest.raises(OSError):
        save_checkpoint(tmp_path/'model_200.pt', fail, 1)
    assert len(list(tmp_path.glob('model_*.pt'))) == 3
    assert (tmp_path/'model_200.pt').read_bytes() == b'old'
    assert not list(tmp_path.glob('.checkpoint-save-*'))


def test_best_custom_symlink_other_run_and_numeric_order(tmp_path):
    run = tmp_path/'run';run.mkdir()
    other = tmp_path/'other';other.mkdir();(other/'model_1.pt').write_bytes(b'other')
    for name in ('model_9.pt', 'model_10.pt', 'best.pt', 'model_custom.pt'):
        (run/name).write_bytes(b'old')
    (run/'model_11.pt').symlink_to(other/'model_1.pt')
    save_checkpoint(run/'model_100.pt', write, 2)
    assert not (run/'model_9.pt').exists()
    for name in ('model_10.pt', 'best.pt', 'model_custom.pt', 'model_11.pt'):
        assert (run/name).exists()
    assert (other/'model_1.pt').read_bytes() == b'other'
    with pytest.raises(ValueError):save_checkpoint(run/'model_11.pt', write, 2)


def test_resaving_earlier_iteration_does_not_delete_just_written_file(tmp_path):
    for iteration in (100, 200, 300):
        (tmp_path/f'model_{iteration}.pt').write_bytes(b'old')
    save_checkpoint(tmp_path/'model_100.pt', write, 2)
    assert {p.name for p in tmp_path.glob('*.pt')} == {'model_100.pt', 'model_300.pt'}


def test_failed_publish_does_not_retire_any_checkpoint(tmp_path, monkeypatch):
    (tmp_path/'model_0.pt').write_bytes(b'old')
    def fail(*args):raise OSError('publish failure')
    monkeypatch.setattr('rl_infra.learning.algorithm.checkpoints.os.replace', fail)
    with pytest.raises(OSError):save_checkpoint(tmp_path/'model_500.pt', write, 1)
    assert (tmp_path/'model_0.pt').read_bytes() == b'old'
    assert not (tmp_path/'model_500.pt').exists()


def test_project_runner_keeps_resume_metadata_and_real_torch_format(tmp_path, monkeypatch):
    import torch
    from types import SimpleNamespace
    from rl_infra.learning.algorithm.rsl import load_rsl, make_runner
    config = compose_experiment(ROOT, ['experiment=mimic']).config
    load_rsl(ROOT/'third_party/rsl_rl')
    import rsl_rl.runners
    class BaseRunner:
        def __init__(self, env, *args, **kwargs):
            self.env=env
            self.current_learning_iteration=0
        def save(self, path, infos=None):
            torch.save({'iter':self.current_learning_iteration,'infos':infos,'weight':torch.ones(2)},path)
    monkeypatch.setattr(rsl_rl.runners, 'OnPolicyRunner', BaseRunner)
    env=SimpleNamespace(unwrapped=SimpleNamespace(adaptive_sampler=None))
    runner=make_runner(env,config,tmp_path,'contract')
    for iteration in range(0,3000,500):
        runner.current_learning_iteration=iteration
        runner.save(tmp_path/f'model_{iteration}.pt')
    assert len(list(tmp_path.glob('model_*.pt')))==5
    checkpoint=torch.load(tmp_path/'model_2500.pt',weights_only=True)
    assert checkpoint['infos']['completed_iterations']==2501
    assert checkpoint['infos']['contract_sha256']=='contract'
    assert torch.equal(checkpoint['weight'],torch.ones(2))
