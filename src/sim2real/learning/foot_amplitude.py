"""Complete-window foot excursion diagnostic; never used as a reward.

Skip one full reference cycle after a physical reset. Then measure successive
complete cycles, so long continuous play reports without artificial timeouts.
Default z-axis and near-static handling follow legacy mimic amplitude metrics.
"""
import torch


class FootAmplitude:
    def __init__(self,num_envs,num_feet,period,device,axes=('z',)):
        self.period = period
        self.axes = ['xyz'.index(axis) for axis in axes]
        self.age = torch.zeros(num_envs,device=device,dtype=torch.long)
        shape = (num_envs,num_feet,len(axes))
        self.actual_min = torch.full(shape,torch.inf,device=device)
        self.actual_max = torch.full(shape,-torch.inf,device=device)
        self.ref_min = self.actual_min.clone()
        self.ref_max = self.actual_max.clone()

    def clear(self,ids):
        self.actual_min[ids],self.ref_min[ids] = torch.inf,torch.inf
        self.actual_max[ids],self.ref_max[ids] = -torch.inf,-torch.inf

    def reset(self,ids):
        self.age[ids] = 0
        self.clear(ids)

    def update(self,actual,reference):
        active = self.age >= self.period
        a,r = actual[...,self.axes],reference[...,self.axes]
        self.actual_min[active] = torch.minimum(self.actual_min[active],a[active])
        self.actual_max[active] = torch.maximum(self.actual_max[active],a[active])
        self.ref_min[active] = torch.minimum(self.ref_min[active],r[active])
        self.ref_max[active] = torch.maximum(self.ref_max[active],r[active])
        self.age += 1
        ready = active & (self.age % self.period == 0)
        amplitude = self.actual_max[ready]-self.actual_min[ready]
        reference_amplitude = self.ref_max[ready]-self.ref_min[ready]
        epsilon = 1e-4
        error = torch.where(reference_amplitude > epsilon,
            (amplitude/reference_amplitude.clamp(min=epsilon)-1).abs(),amplitude/epsilon)
        result = {'FootAmplitude/mean_relative_error':error.flatten(1).mean(-1),
                  'FootAmplitude/max_relative_error':error.flatten(1).amax(-1),
                  'FootAmplitude/actual_m':amplitude,
                  'FootAmplitude/reference_m':reference_amplitude}
        self.clear(ready)
        return result
