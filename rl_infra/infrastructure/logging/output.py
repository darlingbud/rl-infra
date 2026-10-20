"""Metric filtering and scalar output selection, independent of simulator."""
from rl_infra.infrastructure.logging import groups as metric_groups

def compact_metrics(metrics):
    """Keep one primary view per signal; do not alter training-side reductions."""
    redundant = {
        'Episode/length_steps', 'Episode/full_reference_periods',
        'Episode/at_least_one_period_fraction', 'Episode/foot_rms_m',
        'Termination/normal_timeout_episode_fraction', 'Reference/wrap_count',
        'Tracking/worst_foot_error_mean_m', 'Sampling/max_bin_probability',
        'Control/raw_action_abs_mean', 'Control/torque_abs_nm',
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
    """Suppress duplicate legacy rolling/time-axis episode curves during runner.log.

    Also drops 标签组不在配置选择内的标量：基础 runner 自己也会写 loss_dict 与原生标量
    （`Loss/`、`PPO/`、`Perf/`…），只有包住 writer 才能对它们一并做组过滤。
    """
    def __init__(self, writer, groups=(metric_groups.ALL,)):
        self.writer = writer
        self.groups = tuple(groups)

    def add_scalar(self, tag, *args, **kwargs):
        if tag in {'Train/mean_reward','Train/mean_episode_length',
                   'Train/mean_reward/time','Train/mean_episode_length/time'}:
            return
        if not metric_groups.keeps(tag,self.groups):
            return
        return self.writer.add_scalar(tag,*args,**kwargs)

    def __getattr__(self, name):
        return getattr(self.writer,name)
