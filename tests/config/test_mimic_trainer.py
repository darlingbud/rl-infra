from types import SimpleNamespace

from rl_infra.learning.trainer import MimicTrainer, TrainingOptions, create_trainer


def test_mimic_preflight_does_not_start_simulation(monkeypatch, capsys):
    from rl_infra.learning import preflight
    from rl_infra.learning.runtime import composition

    config = SimpleNamespace(runtime="go2_shared", algorithm=SimpleNamespace(name="mimic_ppo"))
    experiment = SimpleNamespace(config=config, paths=lambda: {})
    monkeypatch.setattr(composition, "preflight_training", lambda config: None)
    monkeypatch.setattr(preflight, "preflight", lambda exp: (None, None, {}, "digest"))
    trainer = create_trainer(experiment, TrainingOptions(preflight=True))
    assert isinstance(trainer, MimicTrainer)
    assert trainer.train() == 0
    assert 'preflight_passed' in capsys.readouterr().out
