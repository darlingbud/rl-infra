import torch

from rl_infra.validation.evaluation.reference_tracking.paired import action_statistics


def test_action_bounds_distinguish_elements_trajectories_and_valid_prefix():
    actions = torch.tensor([[[30.,20.],[0.,-20.]], [[0.,0.],[-30.,0.]]])
    all_steps = action_statistics(actions,20.)
    assert all_steps['outside_element_fraction'] == .25
    assert all_steps['outside_trajectory_fraction'] == 1.
    assert all_steps['mean_absolute_clipping_delta'] == 2.5
    prefix = action_statistics(actions,20.,torch.tensor([[True,True],[True,False]]))
    assert prefix['valid_action_vectors'] == 3
    assert prefix['outside_trajectory_fraction'] == .5
    assert abs(prefix['outside_element_fraction']-1/6) < 1e-7
    assert not action_statistics(actions,20.,torch.zeros(2,2,dtype=torch.bool))['available']


def test_paired_state_errors_exclude_failure_tail_but_return_keeps_denominator():
    from types import SimpleNamespace
    from tests.tracking.test_source_reference import fixture_motion
    from rl_infra.environment.task.reference_tracking.mdp import MDP, flatten_state
    from rl_infra.learning.network.reference_tracking import WorldModel
    from rl_infra.validation.evaluation.reference_tracking.paired import paired_rollout

    kin, motion = fixture_motion()
    mdp = MDP(kin,motion,torch.zeros(29))
    class Env:
        N, execution_clip = 1, 20.
        done_eval = torch.zeros(1,dtype=torch.bool)
        failed_eval = torch.zeros(1,dtype=torch.bool)
        def reset(self, ids, frames):
            self.f = frames.clone()
            self.xi, self.a_prev = torch.zeros(1,33), torch.zeros(1,29)
            self.count = 0
        def state(self):
            return motion.ref_state(self.f)
        def step(self, action):
            self.count += 1
            self.f += 1
            self.done_eval[:] = self.count >= 2
            self.failed_eval[:] = self.done_eval
            self.a_prev = action.clamp(-20,20)
            return dict(a=self.a_prev,s1=flatten_state(self.state()),r=torch.ones(1)*.1)
        def status_summary(self):
            return {}
    learner = SimpleNamespace(motion=motion,mdp=mdp,Hh=3,K=2,
        pi=lambda history,goal:torch.zeros(1,29),
        wm=SimpleNamespace(step=lambda state,action,context:state,state_error=WorldModel.state_error),
        args=SimpleNamespace(height_temperature=.02,tilt_temperature=.04))
    result = paired_rollout(learner,Env(),torch.tensor([0]),horizon=32,
                            mode='imagined_policy_open_loop',seed=7,observation_noise=False)
    assert result['steps'][0]['valid_state_pairs'] == 1
    last = result['steps'][-1]
    assert last['valid_state_pairs'] == 0
    assert 'root_position_component_rmse_m' not in last
    assert abs(last['physical_mean_normalized_return']-2/32) < 1e-7
    assert result['action_statistics_physical_valid_prefix']['valid_action_vectors'] == 2
