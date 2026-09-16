# Archived: retired grouped/initialization DR contract.
from pathlib import Path
from omegaconf import OmegaConf
from sim2real.config.runtime import compose_experiment
from sim2real.curricula.capability import CapabilityCurriculum
from sim2real.learning.capability import GroupedController


def test_twenty_percent_and_recovery():
    c=compose_experiment(Path(__file__).resolve().parents[2],[
        'experiment=jumping_jack_boss_dr_grouped','train.checkpoint=/tmp/source.pt']).config
    assert c.robot.stiffness == 25
    assert not c.randomization.ramp.enabled
    cfg=OmegaConf.to_container(c.randomization.capability,resolve=True)
    course=CapabilityCurriculum(cfg,{g:0. for g in ('c1','c2','c3','c4')})
    metrics={'success_rate':.99,'tracking_error':.02,'foot_rms':.01,
             'feet_within_2cm':.9,'mean_reward':100.}
    for i in range(19):
        assert course.observe(i,metrics) is None
    event=course.observe(19,metrics)
    assert event.kind=='upgraded' and event.group=='c1'
    assert course.levels=={'c1':.2,'c2':0.,'c3':0.,'c4':0.}
    for _ in range(3):
        course.observe(19,dict(metrics,mean_reward=80.))
    for i in range(20,39):
        assert course.observe(i,metrics) is None
    assert course.observe(39,metrics).kind=='recovered'
    assert course.observe(40,metrics).group=='c2'
    assert course.levels['c2']==.2
    restored=CapabilityCurriculum(cfg,{g:0. for g in course.levels})
    restored.load_state_dict(course.state_dict())
    assert restored.state_dict()==course.state_dict()


def test_no_completed_episode_no_decision():
    assert GroupedController.metrics({'Episode/completed_count':0}) is None
