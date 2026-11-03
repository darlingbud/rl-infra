"""Bounded vector-step ring; masks retain valid prefixes of short episodes."""
import torch


class Replay:
    def __init__(self,capacity):
        self.capacity=capacity; self.data={}; self.size=0; self.cursor=0

    @torch.no_grad()
    def add(self,**fields):
        if not self.data:
            self.data={k:v.new_empty((self.capacity,)+v.shape) for k,v in fields.items()}
        if fields.keys() != self.data.keys():
            raise ValueError('Replay fields changed')
        for k,v in fields.items(): self.data[k][self.cursor].copy_(v)
        self.cursor=(self.cursor+1)%self.capacity; self.size=min(self.size+1,self.capacity)

    def sample(self,batch,window=1):
        if self.size < window: return None
        device=self.data['s0'].device
        oldest=self.cursor if self.size == self.capacity else 0
        # HoloMotion ReplayBuffer.sample_windows: sample time and environment
        # uniformly, including episodes shorter than the requested window.
        starts=torch.randint(self.size-window+1,(batch,),device=device)
        lanes=torch.randint(self.data['s0'].shape[1],(batch,),device=device)
        idx=(starts[None]+torch.arange(window,device=device)[:,None]+oldest)%self.capacity
        env=lanes[None].expand(window,-1)
        out={k:v[idx,env] for k,v in self.data.items()}
        # The terminal transition is valid. Only steps AFTER it belong to a
        # different physical episode, and must contribute no model loss.
        out['mask']=torch.cat((torch.ones(1,batch,device=device),
                              (~out['ended'][:-1]).float()),0).cumprod(0)
        return out

    def state_dict(self):
        return dict(capacity=self.capacity,data=self.data,size=self.size,cursor=self.cursor)

    def load_state_dict(self,state):
        if state['capacity'] != self.capacity: raise ValueError('Replay capacity changed')
        self.data=state['data']; self.size=state['size']; self.cursor=state['cursor']
        # Simulator restarts fresh episodes on resume. Prevent the final saved
        # transition from ever being connected to a newly collected episode.
        if self.size: self.data['ended'][(self.cursor-1)%self.capacity].fill_(True)
