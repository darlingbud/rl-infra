from pathlib import Path
import math
import unittest
from omegaconf import OmegaConf
import torch
from rl_infra.config.schema import Observation
from rl_infra.policy.observations import (widths,layout,validate_observation,SparseHistory,
                                        reference_times,sample_uniform_reference,ObservationAssembler,
                                        reference_state,REFERENCE,sample_motion_state)


class ObservationContractTests(unittest.TestCase):
    def config(self, preview=False):
        root = Path(__file__).resolve().parents[2]/'configs/learning/observation'
        c = OmegaConf.merge(OmegaConf.structured(Observation),OmegaConf.load(root/'mimic.yaml'))
        if preview:
            other = OmegaConf.load(root/'mimic_history10_future10.yaml')
            del other['defaults']
            other.reference_horizon_s = 10.
            c = OmegaConf.merge(c,other)
        return c

    def test_default_and_sparse_dimensions(self):
        for preview,actor,critic in [(False,64,160+17+3*21),(True,704,800+17+3*21)]:
            c = self.config(preview)
            validate_observation(c)
            s = widths(12,4,17,21,len(c.future_reference_offsets),6)
            self.assertEqual(layout(c,'actor',s)['dimension'],actor)
            self.assertEqual(layout(c,'critic',s)['dimension'],critic)

    def test_unknown_terms_not_assumed_joint_width(self):
        c = self.config()
        c.actor_terms.append('typo')
        with self.assertRaises(ValueError):
            validate_observation(c)
        with self.assertRaises(ValueError):
            layout(c,'actor',widths(12,4,17,21,0,6))

    def test_actor_rejects_privilege(self):
        c = self.config()
        c.actor_terms.append('dr_joint_stiffness')
        with self.assertRaises(ValueError):
            validate_observation(c)

    def test_sparse_history_order_and_reset(self):
        c = self.config(True)
        offsets = list(c.history_offsets)
        h = SparseHistory(2,offsets,[1,2],'cpu')
        for t in range(41):
            result = h.push(torch.tensor([[t,100+t,200+t],[t+1000,1100+t,1200+t]],dtype=torch.float))
        expected = torch.tensor([40+v for v in offsets],dtype=torch.float)
        torch.testing.assert_close(result[0,:11],expected)
        torch.testing.assert_close(result[0,11:].reshape(11,2),torch.stack((expected+100,expected+200),dim=-1))
        h.reset(torch.tensor([0]))
        result = h.push(torch.tensor([[7.,8.,9.],[1041.,1141.,1241.]]))
        torch.testing.assert_close(result[0,:11],torch.full((11,),7.))
        self.assertEqual(result[1,0],1011.)

    def test_history_initial_fill_and_cache_size(self):
        h = SparseHistory(1,[-30,-1,0],[1],'cpu')
        self.assertEqual(h.data.shape,(1,31,1))
        torch.testing.assert_close(h.push(torch.tensor([[8.]])),torch.tensor([[8.,8.,8.]]))
        torch.testing.assert_close(h.push(torch.tensor([[9.]])),torch.tensor([[8.,8.,9.]]))

    def test_rsi_wrap_before_episode_end(self):
        # A 2s clip started at 1.9s must wrap within a 10s episode.
        t = reference_times(torch.tensor([1.9]),torch.tensor([0]),[1,5,10],.02,10.,2.)
        torch.testing.assert_close(t,torch.tensor([[1.92,0.,.1]]),atol=1e-6,rtol=0)

    def test_clamp_to_episode_end_then_wrap(self):
        t = reference_times(torch.tensor([.3]),torch.tensor([499]),[1,5,30],.02,10.,3.)
        torch.testing.assert_close(t,torch.tensor([[1.3,1.3,1.3]]),atol=1e-6,rtol=0)

    def test_interpolate_at_nonmatching_frame_rate_and_wrap(self):
        values = torch.tensor([[0.],[1.],[2.],[3.]])
        sampled = sample_uniform_reference(values,torch.tensor([[.015,.035]]),.01)
        torch.testing.assert_close(sampled,torch.tensor([[[1.5],[1.5]]]))
        contact = sample_uniform_reference(values,torch.tensor([[.015]]),.01,discrete=True)
        torch.testing.assert_close(contact,torch.tensor([[[1.]]]))

    def test_quaternion_slerp_and_sign(self):
        q = torch.tensor([[1.,0,0,0],[0.,0,0,1.]])
        v = sample_uniform_reference(q,torch.tensor([[.5]]),1.,quaternion=True)
        expected = torch.tensor([[[math.sqrt(.5),0.,0.,math.sqrt(.5)]]])
        torch.testing.assert_close(v,expected)
        q[1] = -q[0]
        v = sample_uniform_reference(q,torch.tensor([[.5]]),1.,quaternion=True)
        torch.testing.assert_close(v,torch.tensor([[[1.,0.,0.,0.]]]))

    def test_assembler_default_no_history_allocation(self):
        c = self.config()
        sizes = widths(12,4,17,21,0,6)
        assembler = ObservationAssembler(c,sizes,2,'cpu')
        self.assertFalse(assembler.histories)
        state = {name:torch.zeros(2,width) for name,width in sizes.items()}
        result = assembler.assemble({'actor':state,'critic':state},0)
        self.assertEqual(result['actor'].shape,(2,64))
        self.assertEqual(result['critic'].shape,(2,240))
        self.assertIs(result,assembler.assemble({},0))
        del state['dr_link_masses']
        with self.assertRaises(KeyError):
            assembler.assemble({'actor':state,'critic':state},1)

    def test_assembler_sparse_clean_critic_and_partial_reset(self):
        c = self.config(True)
        sizes = widths(12,4,17,21,10,6)
        assembler = ObservationAssembler(c,sizes,2,'cpu')
        clean = {name:torch.zeros(2,width) for name,width in sizes.items()}
        actor = {name:value+5 for name,value in clean.items()}
        result = assembler.assemble({'actor':actor,'critic':clean},0)
        self.assertEqual(result['actor'].shape,(2,704))
        self.assertEqual(result['critic'].shape,(2,880))
        self.assertTrue(torch.all(result['actor'] == 5))
        self.assertTrue(torch.all(result['critic'] == 0))
        assembler.reset(torch.tensor([0]))
        assembler.assemble({'actor':actor,'critic':clean},0)
        self.assertEqual(assembler.histories['actor'].cursor,0)
        assembler.assemble({'actor':actor,'critic':clean},1)
        self.assertEqual(assembler.histories['actor'].cursor,1)

    def test_reference_state_local_rotation_and_preview_packing(self):
        c = self.config(True)
        q = torch.tensor([math.sqrt(.5),0.,0.,math.sqrt(.5)])
        arrays = {
            'body_pos_w':torch.tensor([[[0.,0.,1.]],[[0.,0.,2.]]]),
            'body_quat_w':q.repeat(2,1,1),
            'body_lin_vel_w':torch.tensor([1.,0.,0.]).repeat(2,1,1),
            'body_ang_vel_w':torch.tensor([0.,0.,2.]).repeat(2,1,1),
            'joint_pos':torch.stack((torch.zeros(12),torch.ones(12))),
        }
        result = reference_state(arrays,torch.tensor([0.]),torch.tensor([499]),c,.02,10.,1.,0)
        torch.testing.assert_close(result['reference_base_lin_vel_b'],torch.tensor([[0.,-1.,0.]]),atol=1e-6,rtol=0)
        torch.testing.assert_close(result['reference_gravity_b'],torch.tensor([[0.,0.,-1.]]))
        future = result['future_reference'].reshape(1,10,22)
        # All future offsets clamp at the same 10s endpoint, then wrap to 0s.
        self.assertTrue(torch.allclose(future[:,0],future[:,-1]))
        self.assertEqual(future[0,0,0],1.)
        self.assertTrue(torch.all(future[0,0,-12:] == 0))

    def test_control_endpoint_matches_next_reference_preview(self):
        c = self.config()
        arrays = {
            'body_pos_w':torch.zeros(8,1,3),
            'body_quat_w':torch.tensor([1.,0,0,0]).repeat(8,1,1),
            'body_lin_vel_w':torch.zeros(8,1,3),
            'body_ang_vel_w':torch.zeros(8,1,3),
            'joint_pos':torch.arange(8.).unsqueeze(-1).repeat(1,12),
            'contact_state':torch.arange(8.).remainder(2).unsqueeze(-1),
        }
        start,step = torch.tensor([.01]),torch.tensor([0])
        times = reference_times(start,step,[1],.02,10.,.08)[:,0]
        endpoint = sample_motion_state(arrays,times,.01)
        observation = reference_state(arrays,start,step,c,.02,10.,.01,0)
        torch.testing.assert_close(endpoint['joint_pos'],observation['reference_joint_pos'])
        torch.testing.assert_close(endpoint['joint_pos'],torch.full((1,12),3.))
        self.assertTrue(torch.all((endpoint['contact_state'] == 0)|(endpoint['contact_state'] == 1)))

    def test_nonperiodic_future_holds_last_sample(self):
        times = reference_times(torch.tensor([.02]),torch.tensor([100]),[1,30],.02,10.,.08,
                                periodic=False,sample_dt=.01)
        torch.testing.assert_close(times,torch.full((1,2),.07))
