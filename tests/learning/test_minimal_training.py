"""CPU algorithm-interface tests, NOT a substitute for Isaac Lab rollout tests."""
import contextlib
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
from tensordict import TensorDict

from sim2real.config.runtime import compose_experiment
from sim2real.learning.rsl import load_rsl, make_runner, restore, remaining_iterations
from sim2real.policy.tensor import action_target, interface
from sim2real.policy.observations import SparseHistory
from sim2real.tasks.mimic import evaluate_termination


ROOT = Path(__file__).resolve().parents[2]


class FakeEnv:
    """Tiny synthetic vector environment, deliberately no robot physics."""
    def __init__(self):
        self.device, self.num_envs, self.num_actions, self.max_episode_length = 'cpu',4,2,4
        self.episode_length_buf = torch.zeros(4,dtype=torch.long)
        self.state = torch.zeros(4,3)
        self.unwrapped = self
        self.adaptive_sampler = None

    def reset(self):
        self.state.zero_()
        self.episode_length_buf.zero_()
        return self.get_observations(),{}

    def get_observations(self):
        return TensorDict({'policy':self.state.clone(),'critic':self.state.clone()}, batch_size=[4])

    def step(self, action):
        self.state[:,:2] += .1*action
        rewards = torch.exp(-self.state.square().sum(-1))
        self.episode_length_buf += 1
        dones = self.episode_length_buf >= self.max_episode_length
        self.state[dones] = 0
        self.episode_length_buf[dones] = 0
        return self.get_observations(),rewards,dones,{}


class TensorTests(unittest.TestCase):
    def test_history_reset_does_not_leak_other_env(self):
        h = SparseHistory(2,[-2,-1,0],[1],'cpu')
        torch.testing.assert_close(h.push(torch.tensor([[1.],[10.]])),torch.tensor([[1.,1.,1.],[10.,10.,10.]]))
        h.push(torch.tensor([[2.],[20.]]))
        h.reset(torch.tensor([0]))
        torch.testing.assert_close(h.push(torch.tensor([[3.],[30.]])),torch.tensor([[3.,3.,3.],[10.,20.,30.]]))

    def test_first_frame_fills_sparse_history(self):
        h = SparseHistory(1,[-10,-1,0],[1],'cpu')
        torch.testing.assert_close(h.push(torch.tensor([[2.]])),torch.tensor([[2.,2.,2.]]))

    def test_action_order_squash_clip_scale_reference_limits(self):
        c = SimpleNamespace(squash='tanh',clip=.5,scale=.2)
        target = action_target(torch.tensor([[100.,-100.]]),torch.tensor([[.95,.5]]),c,torch.tensor([-1.,-1.]),torch.tensor([1.,1.]))
        torch.testing.assert_close(target,torch.tensor([[1.,.4]]))

    def test_reward_and_termination(self):
        c = compose_experiment(ROOT).config
        pos = torch.zeros(2,3)
        quat = torch.tensor([[1.,0.,0.,0.],[1.,0.,0.,0.]])
        actual = quat.clone()
        actual[1] = torch.tensor([0.,1.,0.,0.])
        feet = torch.zeros(2,4,3)
        reasons,_,_ = evaluate_termination(pos,pos,actual,quat,feet,feet,torch.zeros(2,1,3),torch.zeros(2,3),c.task)
        result = torch.stack(list(reasons.values())).any(dim=0)
        self.assertEqual(result.tolist(),[False,True])
        self.assertEqual(interface(c,[str(i) for i in range(12)])['observations']['actor']['dimension'],64)


class RunnerTests(unittest.TestCase):
    def test_startup_clock_offsets_only_shorten_first_episode(self):
        class TimedEnv(FakeEnv):
            def __init__(self):
                super().__init__()
                self.actual_steps = torch.zeros(4,dtype=torch.long)
                self.completed = [[] for _ in range(4)]
                self.initial_clock = None

            def step(self, action):
                if self.initial_clock is None:
                    self.initial_clock = self.episode_length_buf.clone()
                self.actual_steps += 1
                result = super().step(action)
                for i in result[2].nonzero().flatten().tolist():
                    self.completed[i].append(int(self.actual_steps[i]))
                    self.actual_steps[i] = 0
                return result

        torch.set_num_threads(1)
        load_rsl(ROOT/'third_party/rsl_rl')
        c = compose_experiment(ROOT,['machine.device=cpu','randomization.enabled=false','train.steps_per_env=12',
            'algorithm.num_mini_batches=2','algorithm.num_learning_epochs=1',
            'network.actor_hidden_dims=[8]','network.critic_hidden_dims=[8]']).config
        self.assertTrue(c.train.randomize_initial_episode_length)
        self.assertFalse(compose_experiment(ROOT,['train.randomize_initial_episode_length=false']).config.train.randomize_initial_episode_length)
        env = TimedEnv()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            runner = make_runner(env,c,tmp,'test-contract')
            torch.manual_seed(42)
            runner.learn(1,init_at_random_ep_len=c.train.randomize_initial_episode_length)
        self.assertGreater(env.initial_clock.unique().numel(),1)
        for i,episodes in enumerate(env.completed):
            self.assertEqual(episodes[0],4-int(env.initial_clock[i]))
            self.assertGreaterEqual(len(episodes),3)
            self.assertTrue(all(length == 4 for length in episodes[1:]))

    def test_cpu_ppo_save_resume_and_weight_only(self):
        torch.set_num_threads(1)
        load_rsl(ROOT/'third_party/rsl_rl')
        overrides = ['machine.device=cpu','randomization.enabled=false','train.num_envs=4','train.steps_per_env=4','train.iterations=2',
                     'algorithm.num_mini_batches=2','algorithm.num_learning_epochs=1',
                     'network.actor_hidden_dims=[8]','network.critic_hidden_dims=[8]',
                     'observation.normalization=running']
        c = compose_experiment(ROOT,overrides).config
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            runner = make_runner(FakeEnv(),c,folder/'first','test-contract')
            initial = {k:v.clone() for k,v in runner.alg.policy.state_dict().items()}
            iterations = []
            runner.iteration_callback = iterations.append
            runner.learn(2)
            self.assertEqual(iterations, [0,1])
            checkpoint = folder/'first/model_1.pt'
            self.assertTrue(checkpoint.is_file())
            self.assertTrue(any(not torch.equal(v,initial[k]) for k,v in runner.alg.policy.state_dict().items()))
            full = compose_experiment(ROOT,overrides+['train.resume_mode=full',f'train.checkpoint={checkpoint}']).config
            resumed = make_runner(FakeEnv(),full,folder/'resumed','test-contract')
            from unittest.mock import patch
            with patch('torch.load', wraps=torch.load) as read:
                self.assertEqual(restore(resumed,full,checkpoint,'test-contract'),2)
                self.assertEqual(read.call_count, 1)
            self.assertTrue(resumed.alg.optimizer.state)
            for key, value in runner.alg.policy.state_dict().items():
                torch.testing.assert_close(resumed.alg.policy.state_dict()[key], value)
            resumed.iteration_callback = iterations.append
            resumed.learn(1)
            self.assertEqual(iterations, [0,1,2])
            self.assertTrue((folder/'resumed/model_2.pt').is_file())
            data = torch.load(folder/'resumed/model_2.pt', weights_only=False)
            self.assertEqual(data['infos']['completed_iterations'],3)
            weights = compose_experiment(ROOT,overrides+['train.resume_mode=weights_only',f'train.checkpoint={checkpoint}']).config
            fresh = make_runner(FakeEnv(),weights,folder/'fresh','test-contract')
            self.assertEqual(restore(fresh,weights,checkpoint,'test-contract'),0)
            self.assertFalse(fresh.alg.optimizer.state)
            for key, value in fresh.alg.policy.state_dict().items():
                if 'normalizer' in key:
                    torch.testing.assert_close(value, initial[key])
            with self.assertRaisesRegex(ValueError,'matching'):
                restore(resumed,full,checkpoint,'wrong-contract')
            total = compose_experiment(ROOT,overrides+['train.iteration_mode=total','train.iterations=3']).config
            self.assertEqual(remaining_iterations(total,2),1)
            with self.assertRaises(ValueError):
                remaining_iterations(total,3)
            for r in (runner,resumed):
                r.writer.close()


if __name__ == '__main__':
    unittest.main()
