"""Named source recipes must reach the real network and update-clock factories."""
import os
from fractions import Fraction
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from rl_infra.config.runtime import compose_experiment
from rl_infra.learning.runtime.tracking.factory import make_schedule,network_options
from rl_infra.config.tracking.resolve import compare_shared


def recipe(name):
    return compose_experiment(overrides=['experiment='+name]).config


def test_g1_source_contract_and_effective_factory_options():
    c=recipe('supermimic_g1_holomotion')
    assert c.runtime=='tracking_shared' and c.sim.backend=='mujoco_warp'
    assert len(c.robot.joint_names)==29
    assert c.observation.history_length==c.observation.future_frames==10
    assert not c.observation.reference_orientation and c.observation.noise
    options=network_options(c)
    assert options['actor']['encoder_hidden']==[2048,1024,512,256]
    assert options['actor']['decoder_hidden']==[2048,1024,512,256]
    assert options['actor']['z_dim']==32
    assert options['critic']['hidden']==[256,128]
    assert options['world']['hidden']==[2048,2048,2048]
    assert c.action.kind=='default_pose_scaled_residual' and c.action.execution_clip==20
    assert c.execution.precision=='bf16' and c.execution.compile and c.execution.capture_graph
    assert c.train.num_envs==4096 and c.execution.policy_microbatch==512
    # This preset adds a named, pinned source recipe without changing G1 task semantics.
    assert compare_shared(c,recipe('supermimic_g1_reference'))==[]


def test_source_warmup_schedule_and_data_reuse():
    schedule=make_schedule(recipe('supermimic_g1_holomotion'))
    for step in range(1,301):
        worlds,actors=schedule.advance()
        if step<=64:assert worlds==actors==0
        for _ in range(worlds):schedule.complete_world()
        for _ in range(actors):schedule.complete_actor()
    assert schedule.vector_steps==300 and schedule.world_updates==94
    assert schedule.actor_updates==0  # The source first 300 steps are world-only.
    ratios=schedule.ratios()
    assert ratios['collected_real_transitions']==300*4096
    assert Fraction(ratios['steady_fitted_steps_per_real_transition'])==16
    assert Fraction(ratios['steady_imagined_steps_per_real_transition'])==Fraction('12.8')
    selected=make_schedule(recipe('supermimic_g1_holomotion_30min'))
    assert Fraction(selected.ratios()['steady_imagined_steps_per_real_transition'])==Fraction('9.6')


def test_selected_30min_recipe_changes_only_selected_controls():
    c=recipe('supermimic_g1_holomotion_30min')
    assert c.algorithm.learning_rate==.0004 and c.algorithm.imagination.horizon==24
    assert c.train.budget.wall_time_s==1800
    assert c.execution.policy_microbatch==4096
    assert c.train.checkpoint_interval_s==c.evaluation.interval_s==3600
    assert compare_shared(c,recipe('supermimic_g1_holomotion'))==[]


@pytest.mark.skipif(not os.environ.get('HOLOMOTION_SOURCE'),reason='set HOLOMOTION_SOURCE for source-YAML oracle')
@pytest.mark.parametrize('selected',[False,True])
def test_presets_against_independent_holomotion_yaml(selected):
    import yaml
    root=Path(os.environ['HOLOMOTION_SOURCE'])/'holomotion/config'
    source=yaml.safe_load((root/'algo/supermimic.yaml').read_text())['algo']['config']
    if selected:
        override=yaml.safe_load((root/'training/motion_tracking/supermimic_30min.yaml').read_text())['algo']['config']
        source.update(override)
    c=recipe('supermimic_g1_holomotion'+('_30min' if selected else ''))
    mapping={'hist':'observation.history_length','goal_frames':'observation.future_frames',
             'buffer_steps':'algorithm.replay.capacity_vector_steps','utd':'algorithm.schedule.updates_per_vector_step',
             'warmup_steps':'algorithm.schedule.warmup_vector_steps','world_only_updates':'algorithm.schedule.world_only_updates',
             'wm_window':'algorithm.world_model.rollout_window','wm_batches':'algorithm.world_model.batches_per_update',
             'wm_batch':'algorithm.world_model.batch_size','horizon':'algorithm.imagination.horizon',
             'pi_batch':'algorithm.imagination.batch_size','pi_microbatch':'execution.policy_microbatch',
             'lr':'algorithm.learning_rate','gamma':'algorithm.gamma','lam':'algorithm.lam',
             'action_noise':'algorithm.exploration_std','critic_epochs':'algorithm.critic_epochs',
             'critic_minibatches':'algorithm.critic_minibatches','lr_decay_updates':'algorithm.lr_decay_updates',
             'amp':'execution.precision','compile':'execution.compile','capture_graph':'execution.capture_graph',
             'release_phase_cache':'execution.release_phase_cache','seed':'train.seed',
             'max_vector_steps':'train.budget.real_vector_steps','max_updates':'train.budget.algorithm_updates'}
    for field,target in mapping.items():
        assert OmegaConf.select(c,target)==source[field],(field,target)
    assert c.train.budget.wall_time_s==source['max_hours']*3600
    assert c.train.checkpoint_interval_s==source['checkpoint_minutes']*60
    assert c.evaluation.interval_s==source['evaluate_minutes']*60
