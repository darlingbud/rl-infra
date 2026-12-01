import pytest

from rl_infra.config.experiment import ConfigurationError, compose_experiment


def test_mimic_composition_is_resolved_and_readonly():
    from omegaconf import OmegaConf

    experiment = compose_experiment(overrides=["experiment=ppo_go2_shared_warp"])
    assert experiment.config.runtime == "go2_shared"
    assert OmegaConf.is_readonly(experiment.config)


@pytest.mark.parametrize("experiment", [
    "mimic", "supermimic_go2_warp54_mimic", "amp_yaw_turn", "amp_multi_turn",
])
def test_retired_routes_are_rejected_during_composition(experiment):
    with pytest.raises(ConfigurationError, match="only Mimic go2_shared"):
        compose_experiment(overrides=[f"experiment={experiment}"])


def test_training_cli_reports_retired_route(capsys):
    from rl_infra.cli.train import main

    assert main(["experiment=mimic"]) == 1
    assert "only Mimic go2_shared" in capsys.readouterr().err
