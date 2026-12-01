from copy import deepcopy
from pathlib import Path
import pytest
from rl_infra.config.experiment import compose_experiment
from rl_infra.policy.contract import interface, validate_interface

ROOT = Path(__file__).resolve().parents[2]


def setup_contract():
    c = compose_experiment(ROOT).config
    names = [f'joint_{i}' for i in range(12)]
    topology = {'link_names':[f'link_{i}' for i in range(17)],'shape_count':21,
                'shape_order':'PhysX articulation material-property index'}
    return c,names,topology


def test_preflight_does_not_invent_critic_dimensions():
    c,names,_ = setup_contract()
    metadata = interface(c,names)
    assert metadata['observations']['actor']['dimension'] == 64
    assert metadata['observations']['critic'] is None
    with pytest.raises(ValueError,match='resolved'):
        validate_interface(c,metadata,names)


def test_critic_tracking_layout_follows_reward_configuration():
    c,names,topology = setup_contract()
    original = interface(c,names,topology)
    c = compose_experiment(ROOT, ['reward.terms.base_position.tracking=false',
                                  'reward.terms.joint_position.weight=0']).config
    changed = interface(c,names,topology)
    assert changed['observations']['critic']['dimension'] == original['observations']['critic']['dimension']-2
    assert changed['observations']['actor'] == original['observations']['actor']
    assert changed['semantics']['tracking_rewards']['names'] == [
        'base_orientation','keybody_position']
    with pytest.raises(ValueError):
        validate_interface(c,original,names)


def test_resolved_interface_dimensions_and_endpoint_semantics():
    c,names,topology = setup_contract()
    metadata = interface(c,names,topology)
    # Current contract includes the 6D relative rotation and four active tracking rewards.
    assert metadata['observations']['critic']['dimension'] == 244
    assert metadata['reference']['action_target_offset_steps'] == 1
    assert metadata['reference']['reward_target_offset_steps'] == 1
    validate_interface(c,metadata,names)
    for field in ('history','action','reference'):
        changed = deepcopy(metadata)
        changed[field] = {}
        with pytest.raises(ValueError,match=field):
            validate_interface(c,changed,names)


def test_old_layout_rejected_without_fallback():
    c,names,topology = setup_contract()
    metadata = interface(c,names,topology)
    metadata['schema_version'] = '1.0'
    with pytest.raises(ValueError,match='2.0'):
        validate_interface(c,metadata,names)


def test_runtime_topology_checks_order_not_only_critic_width():
    c,names,topology = setup_contract()
    metadata = interface(c,names,topology)
    validate_interface(c,metadata,names,topology=topology)
    changed = deepcopy(topology)
    changed['link_names'][0],changed['link_names'][1] = changed['link_names'][1],changed['link_names'][0]
    assert interface(c,names,changed)['observations']['critic']['dimension'] == metadata['observations']['critic']['dimension']
    with pytest.raises(ValueError,match='physical_topology'):
        validate_interface(c,metadata,names,topology=changed)
    changed = deepcopy(topology)
    changed['shape_count'] += 1
    with pytest.raises(ValueError,match='physical_topology'):
        validate_interface(c,metadata,names,topology=changed)


def test_same_width_reordered_joints_rejected():
    c,names,topology = setup_contract()
    metadata = interface(c,names,topology)
    with pytest.raises(ValueError,match='joint_names'):
        validate_interface(c,metadata,list(reversed(names)),topology=topology)
