"""Rollout reductions with explicit sample weighting; no stale episode dictionaries."""
import torch


PUBLIC_METRIC_DICTIONARY = {
    'Reward/total_per_step': {
        'unit': 'reward points / control step',
        'sample': 'valid real transitions, including terminal transitions',
        'denominator': 'number of valid real transitions',
        'reduction': 'arithmetic mean',
        'missing': 'never when at least one real transition was sampled',
    },
    'Reward/{kind}/{term}': {
        'unit': 'weighted reward points / control step',
        'sample': 'valid real transitions, including terminal transitions',
        'denominator': 'number of valid real transitions',
        'reduction': 'arithmetic mean',
        'missing': 'term not configured or no measurement supplied',
    },
    'RewardPercent/{term}': {
        'unit': 'percent of the configured maximum positive tracking-term reward',
        'sample': 'same transition population as Reward/{kind}/{term}',
        'denominator': 'configured term weight multiplied by control_dt iff scale_by_dt',
        'reduction': 'derived from the reduced weighted reward term',
        'missing': 'term not configured or no measurement supplied',
    },
    'Tracking/physical_tracking_v1/{metric}': {
        'unit': 'encoded in metric name (mm, deg, rad/s, or m/s)',
        'sample': 'valid real transitions, including terminal transitions',
        'denominator': 'number of valid real transitions',
        'reduction': 'arithmetic mean of per-transition metric values',
        'missing': 'tracking measurement unavailable; never filled with zero',
    },
    'Termination/{reason}_episode_fraction': {
        'unit': 'fraction of ended episodes',
        'sample': 'episodes ending during the logging interval',
        'denominator': 'number of ended episodes in the interval',
        'reduction': 'arithmetic mean of the reason mask over ended episodes',
        'missing': 'no ended episodes or reason unavailable',
    },
    'Termination/failure_episode_fraction': {
        'unit': 'fraction of ended episodes',
        'sample': 'episodes ending during the logging interval',
        'denominator': 'number of ended episodes in the interval',
        'reduction': 'arithmetic mean of terminated over ended',
        'missing': 'no ended episodes',
    },
    'Termination/truncation_episode_fraction': {
        'unit': 'fraction of ended episodes',
        'sample': 'episodes ending during the logging interval',
        'denominator': 'number of ended episodes in the interval',
        'reduction': 'arithmetic mean of truncated over ended',
        'missing': 'no ended episodes',
    },
    'Episode/completed_count': {
        'unit': 'episodes',
        'sample': 'episodes ending during the logging interval',
        'denominator': 'none',
        'reduction': 'sum',
        'missing': 'reported as zero when no episode ends',
    },
    'Episode/return_mean': {
        'unit': 'reward points / episode',
        'sample': 'episodes ending during the logging interval',
        'denominator': 'number of ended episodes',
        'reduction': 'arithmetic mean of per-episode summed reward',
        'missing': 'no ended episodes',
    },
    'Episode/length_mean_steps': {
        'unit': 'control steps / episode',
        'sample': 'episodes ending during the logging interval',
        'denominator': 'number of ended episodes',
        'reduction': 'arithmetic mean of per-episode transition count',
        'missing': 'no ended episodes',
    },
    'Episode/duration_mean_s': {
        'unit': 'seconds / episode',
        'sample': 'episodes ending during the logging interval',
        'denominator': 'number of ended episodes',
        'reduction': 'arithmetic mean of per-episode length multiplied by control_dt',
        'missing': 'no ended episodes',
    },
    'Sampling/episode_similarity': {
        'unit': 'unitless score in [0, 1]',
        'sample': 'RSI-scored completed reference segments/episodes',
        'denominator': 'number of RSI scores in the logging interval',
        'reduction': 'arithmetic mean',
        'missing': 'RSI is disabled or no segment/episode was scored',
    },
    'Sampling/probability_bin_{index}': {
        'unit': 'probability',
        'sample': 'adaptive RSI sampler state at logging time',
        'denominator': 'sum of the current sampler probability vector (= 1)',
        'reduction': 'latest sampler snapshot, not an interval average',
        'missing': 'adaptive RSI is disabled',
    },
    'Sampling/temperature': {
        'unit': 'sampler score-temperature parameter',
        'sample': 'adaptive RSI sampler state at logging time',
        'denominator': 'not applicable',
        'reduction': 'latest sampler value',
        'missing': 'adaptive RSI is disabled',
    },
    'Sampling/normalized_entropy': {
        'unit': 'unitless fraction in [0, 1]',
        'sample': 'adaptive RSI probability vector at logging time',
        'denominator': 'log(max(2, number of bins))',
        'reduction': 'Shannon entropy divided by the denominator',
        'missing': 'adaptive RSI is disabled',
    },
    'Train/real_vector_steps': {
        'unit': 'vector steps',
        'sample': 'cumulative real environment steps',
        'denominator': 'none',
        'reduction': 'monotonic cumulative counter',
        'missing': 'never',
    },
    'Train/real_transitions': {
        'unit': 'environment transitions',
        'sample': 'cumulative real environment transitions',
        'denominator': 'none',
        'reduction': 'real_vector_steps multiplied by configured num_envs',
        'missing': 'never',
    },
}

# These spellings existed in the pre-shared public output. They are normalized
# on write; historical event files are not rewritten.
PUBLIC_METRIC_ALIASES = {
    'Reward/mean': 'Reward/total_per_step',
    'Episode/return': 'Episode/return_mean',
    'Episode/length_mean': 'Episode/length_mean_steps',
    'Episode/length_steps': 'Episode/length_mean_steps',
    'Episode/duration_s': 'Episode/duration_mean_s',
}


def canonicalize_public_metrics(metrics):
    """Normalize legacy public tags and emit exactly one canonical spelling."""
    result = {}
    for name, value in metrics.items():
        canonical = PUBLIC_METRIC_ALIASES.get(name, name)
        if canonical not in result or name == canonical:
            result[canonical] = value
    return result


def record_public_task_transition(
    metrics, *, reward, reward_kind, reward_terms, tracking_errors,
    failure_reasons, terminated, truncated, ended, episode_returns,
    episode_lengths, control_dt, rsi_scores=None, rsi_ended=None,
):
    """Aggregate one public real-transition batch at the shared metric seam.

    Per-transition task values use all real transitions, with the terminal
    transition retained. Episode and termination summaries use ended episodes
    only, so an interval without completed episodes has no episode means.
    """
    reward = reward.detach().reshape(-1)
    ended = ended.bool().reshape(-1)
    terminated = terminated.bool().reshape(-1)
    truncated = truncated.bool().reshape(-1)
    if not (reward.numel() == ended.numel() == terminated.numel() == truncated.numel()):
        raise ValueError('Public task metric transition batches must have matching sizes')

    metrics.add('Reward/total_per_step', reward)
    for name, values in reward_terms.items():
        metrics.add(f'Reward/{reward_kind}/{name}', values.detach().reshape(-1))
    for name, values in tracking_errors.items():
        metrics.add(f'Tracking/physical_tracking_v1/{name}', values.detach().reshape(-1))

    done_count = int(ended.sum())
    metrics.add('Episode/completed_count', ended, mode='sum')
    if done_count:
        for name, mask in failure_reasons.items():
            metrics.add(f'Termination/{name}_episode_fraction',
                        mask.bool().reshape(-1)[ended])
        metrics.add('Termination/failure_episode_fraction', terminated[ended])
        metrics.add('Termination/truncation_episode_fraction', truncated[ended])
        metrics.add('Episode/return_mean', episode_returns.detach().reshape(-1)[ended])
        lengths = episode_lengths.detach().reshape(-1)[ended].float()
        metrics.add('Episode/length_mean_steps', lengths)
        metrics.add('Episode/duration_mean_s', lengths * float(control_dt))

    if rsi_scores is not None:
        if rsi_ended is None:
            rsi_ended = ended
        rsi_ended = rsi_ended.bool().reshape(-1)
        metrics.add('Sampling/episode_similarity',
                    rsi_scores.detach().reshape(-1)[rsi_ended])


def record_public_sampler_metrics(metrics, sampler):
    """Snapshot shared adaptive-RSI diagnostics, if an adaptive sampler exists."""
    if sampler is None:
        return
    probabilities = sampler.probabilities()
    entropy = -(probabilities * probabilities.log()).sum()
    entropy = entropy / torch.log(torch.tensor(
        max(2, len(probabilities)), device=probabilities.device,
        dtype=probabilities.dtype))
    metrics.set('Sampling/temperature', sampler.temperature)
    metrics.set('Sampling/normalized_entropy', entropy)
    metrics.set_vector('Sampling/probability_bin_', probabilities)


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
