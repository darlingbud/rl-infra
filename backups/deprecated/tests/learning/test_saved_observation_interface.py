# Archived historical reward/observation contract; not part of active runtime.
from copy import deepcopy
from pathlib import Path
import pytest
from omegaconf import OmegaConf
from sim2real.config.runtime import compose_experiment
from sim2real.policy.tensor import interface, validate_interface, term_width


def legacy_fixture():
    config=OmegaConf.create(OmegaConf.to_container(compose_experiment(
        Path(__file__).resolve().parents[2],[]).config,resolve=True))
    config.observation.future_reference_steps=0
    config.observation.actor_history_terms=None
    config.observation.critic_history_terms=None
    for role in ('actor','critic'):
        config.observation[role+'_terms']=[t for t in config.observation[role+'_terms'] if t!='future_motion_command']
    names=[str(i) for i in range(12)]
    saved=interface(config,names)
    saved.pop('future_reference')
    saved['semantics'].pop('future_motion_command',None)
    for role in ('actor','critic'):
        terms=[]
        offset=0
        for name in config.observation[role+'_terms']:
            width=term_width(name,12)
            terms.append(dict(name=name,offset=offset,length=width))
            offset+=width
        saved['observations'][role]=dict(terms_per_frame=terms,dimension=offset*config.observation.history_length)
    return config,saved,names


def test_legacy_representation_preserves_layout_and_rejects_future():
    config,saved,names=legacy_fixture()
    validate_interface(config,saved,names)
    config.observation.future_reference_steps=5
    with pytest.raises(ValueError,match='no future reference'):
        validate_interface(config,saved,names)


def test_legacy_metadata_still_checked():
    config,saved,names=legacy_fixture()
    bad=deepcopy(saved)
    bad['observations']['actor']['terms_per_frame'][0]['offset']=1
    with pytest.raises(ValueError,match='observations'):
        validate_interface(config,bad,names)
