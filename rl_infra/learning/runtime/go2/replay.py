"""Bounded vector-step ring; model windows never cross an auto-reset boundary."""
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
        starts=torch.arange(self.size-window+1,device=device)
        indices=(starts[:,None]+torch.arange(window,device=device)[None]+oldest)%self.capacity
        # For each start/env, all but the last transition must remain in episode.
        valid=~self.data['ended'][indices[:,:-1]].any(1)
        choices=valid.nonzero()
        if not len(choices): return None
        selected=choices[torch.randint(len(choices),(batch,),device=device)]
        idx=indices[selected[:,0]].T; env=selected[:,1][None].expand(window,-1)
        return {k:v[idx,env] for k,v in self.data.items()}

    def state_dict(self):
        return dict(capacity=self.capacity,data=self.data,size=self.size,cursor=self.cursor)

    def load_state_dict(self,state):
        if state['capacity'] != self.capacity: raise ValueError('Replay capacity changed')
        self.data=state['data']; self.size=state['size']; self.cursor=state['cursor']
        # Simulator restarts fresh episodes on resume. Prevent the final saved
        # transition from ever being connected to a newly collected episode.
        if self.size: self.data['ended'][(self.cursor-1)%self.capacity].fill_(True)
