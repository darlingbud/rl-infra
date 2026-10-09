from pathlib import Path
import pytest
from rl_infra.config.runtime import compose_experiment, ConfigurationError

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize('ratio',[.4,.5,.6])
def test_gates_follow_termination_and_ratio(ratio):
    c = compose_experiment(ROOT,[f'randomization.capability.passing.termination_ratio={ratio}',
        'task.foot_position_error_m=.12','task.base_position_error_m=.2',
        'task.base_orientation_error_rad=.4']).config
    gates = c.randomization.capability.passing.error_gates
    assert gates.foot_position_max_m.threshold == pytest.approx(.12*ratio)
    assert gates.base_position_error_m.threshold == pytest.approx(.2*ratio)
    assert gates.base_orientation_error_rad.threshold == pytest.approx(.4*ratio)


@pytest.mark.parametrize('override',[
    'randomization.capability.passing.termination_ratio=0',
    'randomization.capability.passing.termination_ratio=1',
    'randomization.capability.passing.termination_ratio=.nan',
    'randomization.capability.passing.error_gates.foot_position_max_m.threshold=.03'])
def test_invalid_ratio_or_independent_threshold_is_rejected(override):
    with pytest.raises(ConfigurationError):
        compose_experiment(ROOT,[override])
