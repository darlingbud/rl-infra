"""PPO-boundary course integration; no evaluation rollouts or simulator import."""
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock
from collections import deque
import torch
from rl_infra.config.runtime import compose_experiment
from rl_infra.curricula.unified import GateAccumulator
from rl_infra.learning.unified_curriculum import UnifiedController


ROOT = Path(__file__).resolve().parents[2]


def fixture(tmp_path):
    c = compose_experiment(ROOT,['randomization.capability.enabled=true',
        'randomization.capability.passing.window_iterations=2',
        'logging.tensorboard.enabled=false','logging.jsonl.enabled=false','logging.console.enabled=false']).config
    env = NS(project_config=c,dr=NS(set_strength=Mock()),
             course_counts=GateAccumulator(c.randomization.capability.passing,'cpu'))
    wrapper = NS(unwrapped=env,num_envs=2,device='cpu',reset=Mock(return_value=({'new':True},{})))
    runner = NS(env=wrapper,writer=None,alg=NS(policy=NS(reset=Mock())))
    controller = UnifiedController(wrapper,c.randomization.capability,tmp_path)
    buffers = dict(episode_infos=[],reward_buffer=deque([1]),length_buffer=deque([3]),
                   current_reward_sum=torch.ones(2),current_episode_length=torch.ones(2))
    return env,runner,controller,buffers


def add_pass(env):
    env.course_counts.add({'foot_position_max_m':torch.tensor([.02,.04]),
                          'base_position_error_m':torch.tensor([.03,.04]),
                          'base_orientation_error_rad':torch.tensor([.03,.04])},
                         torch.tensor([False,False]),torch.tensor([True,True]))


def test_upgrade_only_after_window_then_reset_at_new_strength(tmp_path):
    env,runner,controller,buffers = fixture(tmp_path)
    previous = {'old':True}
    add_pass(env)
    assert controller.after_training_iteration(runner=runner,iteration=0,obs=previous,**buffers) is previous
    runner.env.reset.assert_not_called()
    assert len(buffers['reward_buffer']) == 1
    add_pass(env)
    def reset():
        # Updated strength must be visible before any reset-time sampling.
        assert env.dr.set_strength.call_args.args == (.05,)
        return {'new':True},{}
    runner.env.reset.side_effect = reset
    observation = controller.after_training_iteration(runner=runner,iteration=1,obs=previous,**buffers)
    assert observation == {'new':True}
    assert runner.env.reset.call_count == 1
    torch.testing.assert_close(runner.alg.policy.reset.call_args.args[0],torch.ones(2,dtype=torch.bool))
    assert not controller.course.window
    assert env.course_counts.drain()['samples'] == 0
    assert not buffers['reward_buffer'] and not buffers['length_buffer']
    assert buffers['current_reward_sum'].sum() == 0
    assert buffers['current_episode_length'].sum() == 0
    assert list(tmp_path.iterdir()) == []  # no JSONL or writer when logs are off


def test_resume_partial_window_preserves_upgrade_timing(tmp_path):
    env,runner,controller,buffers = fixture(tmp_path)
    add_pass(env)
    controller.after_training_iteration(runner=runner,iteration=0,obs={},**buffers)
    state = controller.state_dict()
    env2,runner2,resumed,buffers2 = fixture(tmp_path)
    resumed.load_state_dict(state)
    assert resumed.state_dict() == state
    for e,r,ctl,b in ((env,runner,controller,buffers),(env2,runner2,resumed,buffers2)):
        add_pass(e)
        ctl.after_training_iteration(runner=r,iteration=1,obs={},**b)
    assert resumed.state_dict() == controller.state_dict()
    assert resumed.course.level == 1


def test_jsonl_records_unpassed_gates_without_tensorboard(tmp_path):
    import json
    from omegaconf import OmegaConf
    env,runner,controller,buffers = fixture(tmp_path)
    controller.logging = OmegaConf.create({'jsonl':{'enabled':True},'console':{'enabled':False}})
    env.course_counts.add({'foot_position_max_m':torch.tensor([.08,.09]),
                          'base_position_error_m':torch.tensor([.01,.02]),
                          'base_orientation_error_rad':torch.tensor([.01,.02])},
                         torch.tensor([True,True]),torch.tensor([False,False]))
    controller.after_training_iteration(runner=runner,iteration=0,obs={},**buffers)
    event = json.loads((tmp_path/'curriculum_events.jsonl').read_text())
    assert event['iteration'] == 0 and not event['upgraded']
    assert event['evaluated_window']['fractions']['foot_position_max_m'] == 0
    assert event['evaluated_window']['fractions']['base_position_error_m'] == 1
    runner.env.reset.assert_not_called()
