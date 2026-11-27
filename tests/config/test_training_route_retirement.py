import pytest

from rl_infra.config.capabilities import is_retired_go2_training_route
from rl_infra.config.runtime import compose_experiment


def test_go2_reference_tracking_requires_the_registered_shared_runtime():
    legacy = compose_experiment(overrides=["experiment=mimic"]).config
    shared = compose_experiment(overrides=["experiment=ppo_go2_shared_warp"]).config
    amp = compose_experiment(overrides=["experiment=amp_yaw_turn"]).config

    assert is_retired_go2_training_route(legacy)
    assert not is_retired_go2_training_route(shared)
    assert not is_retired_go2_training_route(amp)


@pytest.mark.parametrize(
    "experiment",
    ["mimic", "supermimic_go2_warp54_mimic"],
)
def test_training_cli_rejects_legacy_go2_route_before_simulator_start(capsys, experiment):
    from rl_infra.cli.train import main

    assert main([f"experiment={experiment}"]) == 1
    assert "parallel RSL/tracking_shared Go2 route has been retired" in capsys.readouterr().err
