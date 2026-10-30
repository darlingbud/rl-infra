"""Named input recipes preserve defaults and compose with their real consumers."""
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from rl_infra.config.runtime import compose_experiment
from rl_infra.learning.preflight import preflight

ROOT = Path(__file__).resolve().parents[2]
GO2 = [('single_frame',64),('history10',484),('future10',284),('history10_future10',704)]


@pytest.mark.parametrize('profile,dimension',GO2)
def test_go2_presets_pass_actual_asset_motion_preflight(profile,dimension):
    experiment = compose_experiment(ROOT,[f'experiment=mimic_{profile}',
        'motion.bundle=assets/motions/go2_stand_10s','motion.loop_mode=repeat'])
    _,_,policy,_ = preflight(experiment)
    assert policy['observations']['actor']['dimension'] == dimension
    assert experiment.config.network.kind == 'actor_critic_mlp'
    assert experiment.config.algorithm.name == 'mimic_ppo'
    original = compose_experiment(ROOT,['experiment=mimic']).config
    for key in ('robot','task','action','reward','network','algorithm','initialization','randomization'):
        assert OmegaConf.to_container(experiment.config[key],resolve=True) == OmegaConf.to_container(original[key],resolve=True)


def test_explicit_single_frame_is_identical_to_original_mimic_inputs():
    original = compose_experiment(ROOT,['experiment=mimic']).config
    explicit = compose_experiment(ROOT,['experiment=mimic_single_frame']).config
    assert original.observation == explicit.observation
    assert original.observation.history_length == 1
    assert original.observation.future_reference_steps == 0


@pytest.mark.parametrize('algorithm',['supermimic_g1_reference','ppo_g1_reference'])
@pytest.mark.parametrize('profile,hist,future',[
    ('single_frame',1,1),('history10',10,1),('future10',1,10),('history10_future10',10,10)])
def test_g1_temporal_presets_are_algorithm_independent(profile,hist,future,algorithm):
    c = compose_experiment(ROOT,['experiment='+algorithm,
        'learning/observation@observation=reference_'+profile]).config
    assert c.observation.history_length == hist
    assert c.observation.future_frames == future
    assert c.network.kind == 'reference_encoder_decoder'
    assert c.network.latent_dim == 32
