"""Rollout reductions with explicit sample weighting; no stale episode dictionaries."""
import torch


class TrackingRewardPercent:
    """Derive percentages from reduced rewards; no extra GPU/per-step work."""

    def __init__(self, reward, control_dt):
        from rl_infra.config.reward import tracking_names
        dt = control_dt if reward.scale_by_dt else 1.0
        self.scales = {
            name: 100.0 / (reward.terms[name].weight * dt)
            for name in tracking_names(reward)
        }
        self.prefix = f'Reward/{reward.kind}/'

    def __call__(self, metrics):
        return {
            f'RewardPercent/{name}': metrics[self.prefix+name] * scale
            for name, scale in self.scales.items() if self.prefix+name in metrics
        }


def compact_metrics(metrics):
    """Keep one primary view per signal; do not alter training-side reductions."""
    redundant = {
        'Episode/length_steps', 'Episode/full_reference_periods',
        'Episode/at_least_one_period_fraction', 'Episode/foot_rms_m',
        'Termination/normal_timeout_episode_fraction', 'Reference/wrap_count',
        'Tracking/worst_foot_error_mean_m', 'Sampling/max_bin_probability',
        'Control/raw_action_abs_mean', 'Control/torque_abs_nm',
        'Curriculum/foot_position_sigma_m',
    }
    def keep(name):
        if name in redundant:
            return False
        if name.startswith('Termination/') and name.endswith('_count'):
            return False
        if name.startswith(('Sampling/failures_bin_', 'Sampling/failure_ema_bin_')):
            return False
        if name.startswith('Tracking/') and name.endswith('_within_2cm_fraction'):
            return name == 'Tracking/all_feet_within_2cm_fraction'
        return True
    return {name:value for name,value in metrics.items() if keep(name)}


class ScalarFilter:
    """Suppress duplicate legacy rolling/time-axis episode curves during runner.log."""
    def __init__(self, writer):
        self.writer = writer

    def add_scalar(self, tag, *args, **kwargs):
        if tag in {'Train/mean_reward','Train/mean_episode_length',
                   'Train/mean_reward/time','Train/mean_episode_length/time'}:
            return
        return self.writer.add_scalar(tag,*args,**kwargs)

    def __getattr__(self, name):
        return getattr(self.writer,name)


class RolloutMetrics:
    def __init__(self):
        self.values = {}
        self.latest = {}
        self.vectors = {}

    def add(self, name, values, mode='mean'):
        if not values.numel():
            return
        values = values.detach().float()
        if mode not in ('mean', 'rms', 'sum', 'max'):
            raise ValueError(f'Unknown metric reduction: {mode}')
        total = (values.square().sum() if mode == 'rms' else
                 values.max() if mode == 'max' else values.sum())
        if name not in self.values:
            self.values[name] = [total,values.numel(),mode]
        else:
            entry = self.values[name]
            if entry[2] != mode:
                raise ValueError(f'Metric reduction changed: {name}')
            if mode == 'max':
                entry[0] = torch.maximum(entry[0], total)
            else:
                entry[0] += total
            entry[1] += values.numel()

    def set(self,name,value):
        self.latest[name] = value.detach().clone() if isinstance(value,torch.Tensor) else value

    def set_vector(self,prefix,values):
        """Store one diagnostic vector and expand its names only when drained."""
        if not isinstance(values,torch.Tensor) or values.ndim != 1:
            raise ValueError('Metric vectors must be one-dimensional tensors')
        self.vectors[prefix] = values.detach().clone()

    def drain(self):
        result = {}
        for name,(total,count,mode) in self.values.items():
            value = total if mode in ('sum', 'max') else total/count
            result[name] = float(value.sqrt() if mode == 'rms' else value)
        result.update({name:float(value) for name,value in self.latest.items()})
        for prefix,values in self.vectors.items():
            result.update({f'{prefix}{i}':value for i,value in enumerate(values.tolist())})
        self.values.clear()
        self.latest.clear()
        self.vectors.clear()
        return result
