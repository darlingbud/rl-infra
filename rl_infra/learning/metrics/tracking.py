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
    'Randomization/mass_scale_mean': {
        'unit': 'dimensionless ratio to nominal link mass',
        'sample': 'real transitions × canonical dynamic links',
        'denominator': 'number of measured link-mass ratios',
        'reduction': 'arithmetic mean of simulator-read-back mass ratios',
        'missing': 'mass/inertia randomization disabled or readback unavailable',
    },
    'Randomization/inertia_scale_mean': {
        'unit': 'dimensionless ratio to nominal inertia components',
        'sample': 'real transitions × canonical dynamic-link inertia components',
        'denominator': 'number of measured inertia ratios',
        'reduction': 'arithmetic mean of simulator-read-back inertia ratios',
        'missing': 'mass/inertia randomization disabled or readback unavailable',
    },
    'Randomization/center_of_mass_offset_{axis}_m_mean': {
        'unit': 'metres, base-local signed axis offset from nominal',
        'sample': 'real transitions × environments',
        'denominator': 'number of measured base CoM offsets',
        'reduction': 'arithmetic mean of simulator-read-back offsets',
        'missing': 'CoM randomization disabled or readback unavailable',
    },
    'Randomization/{stiffness_scale|damping_scale}_mean': {
        'unit': 'dimensionless ratio to nominal actuator gain',
        'sample': 'real transitions × policy-order joints',
        'denominator': 'number of measured gain ratios',
        'reduction': 'arithmetic mean of simulator-read-back gain ratios',
        'missing': 'PD gain randomization disabled or readback unavailable',
    },
    'Randomization/{static_friction|dynamic_friction}_mean': {
        'unit': 'dimensionless friction coefficient',
        'sample': 'real transitions × randomized robot collision shapes',
        'denominator': 'number of measured shape coefficients',
        'reduction': 'arithmetic mean of applied/read-back coefficients',
        'missing': 'material randomization disabled or measurement unavailable',
    },
    'Randomization/restitution_mean': {
        'unit': 'dimensionless coefficient',
        'sample': 'real transitions × randomized robot collision shapes',
        'denominator': 'number of measured shape coefficients',
        'reduction': 'arithmetic mean of applied/read-back coefficients',
        'missing': 'material randomization disabled or measurement unavailable',
    },
    'Randomization/sliding_friction_mean': {
        'unit': 'dimensionless MuJoCo sliding-friction coefficient after explicit mapping',
        'sample': 'real transitions × randomized robot collision geoms',
        'denominator': 'number of measured MuJoCo sliding coefficients',
        'reduction': 'arithmetic mean of the actual Warp model values',
        'missing': 'material randomization disabled or selected backend has no sliding-friction field',
    },
    'Randomization/actor_noise_std_{field}_mean': {
        'unit': 'unit encoded by field suffix (rad/s, unit-g, rad, or rad/s)',
        'sample': 'real transitions × environments',
        'denominator': 'number of measured actor-only noise standard deviations',
        'reduction': 'arithmetic mean of configured and applied Gaussian standard deviations',
        'missing': 'actor observation noise disabled or measurement unavailable',
    },
    'Randomization/velocity_impulse_m_s_mean': {
        'unit': 'metres per second',
        'sample': 'real transitions × environments',
        'denominator': 'number of measured applied planar velocity impulses',
        'reduction': 'arithmetic mean of applied impulse magnitudes, including zero-event steps',
        'missing': 'velocity impulse disabled or measurement unavailable',
    },
    'Randomization/{velocity|foot_force|base_torque}_event_wait_s_mean': {
        'unit': 'seconds until the next scheduled event',
        'sample': 'real transitions × environments',
        'denominator': 'number of measured scheduler countdowns',
        'reduction': 'arithmetic mean of the live episode-local scheduler countdown',
        'missing': 'corresponding disturbance disabled or scheduler measurement unavailable',
    },
    'Randomization/{foot_force|base_torque}_remaining_steps_mean': {
        'unit': 'control steps remaining in the active pulse',
        'sample': 'real transitions × environments',
        'denominator': 'number of measured pulse countdowns',
        'reduction': 'arithmetic mean; zero means no active pulse',
        'missing': 'corresponding disturbance disabled or scheduler measurement unavailable',
    },
    'Randomization/foot_force_magnitude_n_mean': {
        'unit': 'newtons',
        'sample': 'real transitions × environments × configured foot targets',
        'denominator': 'number of measured applied foot-force vectors',
        'reduction': 'arithmetic mean of applied force magnitudes, including inactive targets',
        'missing': 'foot-force pulse disabled or measurement unavailable',
    },
    'Randomization/base_torque_magnitude_nm_mean': {
        'unit': 'newton metres',
        'sample': 'real transitions × environments',
        'denominator': 'number of measured applied base-torque vectors',
        'reduction': 'arithmetic mean of applied torque magnitudes, including zero-event steps',
        'missing': 'base-torque pulse disabled or measurement unavailable',
    },
    'Randomization/{parameter}_mean': {
        'unit': 'specified by the field suffix',
        'sample': 'actual applied/read-back randomization values on real transitions',
        'denominator': 'valid real environment-parameter observations in the logging interval',
        'reduction': 'arithmetic mean; fields not measured by the selected backend are omitted',
        'missing': 'randomization item disabled or the selected backend does not measure it',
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

_PUBLIC_RANDOMIZATION_FIELDS = {
    'mass_inertia': ('mass_scale', 'inertia_scale'),
    'center_of_mass': ('offset_m',),
    'pd_gains': ('stiffness_scale', 'damping_scale'),
    # Backends expose only the material fields they actually measure. Warp
    # supplies sliding_friction; Isaac supplies the three PhysX coefficients.
    'material': (
        'static_friction', 'dynamic_friction', 'restitution',
        'sliding_friction',
    ),
    'observation_noise': ('std',),
    'planar_velocity_impulse': (
        'velocity_impulse_m_s', 'velocity_event_wait_s',
    ),
    'foot_force': (
        'foot_force_magnitude_n', 'foot_force_event_wait_s',
        'foot_force_remaining_steps',
    ),
    'base_torque': (
        'base_torque_magnitude_nm', 'base_torque_event_wait_s',
        'base_torque_remaining_steps',
    ),
}

_ACTOR_NOISE_METRIC_SUFFIXES = (
    'torso_ang_vel_rad_s',
    'torso_gravity_unit_g',
    'joint_pos_rad',
    'joint_vel_rad_s',
)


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


def project_public_randomization_metrics(items, measurement_sources):
    """Select and name measured randomization fields for public logging.

    Backends provide lazily evaluated, backend-specific measurements grouped by
    the shared randomization item names. This module owns which items are
    selected and the public projection; a backend may omit unavailable fields.
    """
    result = {}
    for item, fields in _PUBLIC_RANDOMIZATION_FIELDS.items():
        if item not in items:
            continue
        source = measurement_sources.get(item)
        if source is None:
            continue
        measurements = source() if callable(source) else source
        if measurements is None:
            continue

        if item == 'center_of_mass':
            offset = measurements.get('offset_m')
            if offset is not None:
                offset = torch.as_tensor(offset)
                if offset.ndim == 0 or offset.shape[-1] != 3:
                    raise ValueError(
                        'Base CoM offset measurement must end in three axes')
                for axis, index in zip(('x', 'y', 'z'), range(3), strict=True):
                    result[f'center_of_mass_offset_{axis}_m'] = (
                        offset[..., index].detach().clone())
            continue

        if item == 'observation_noise':
            noise_std = measurements.get('std')
            if noise_std is not None:
                noise_std = torch.as_tensor(noise_std)
                if (noise_std.ndim == 0
                        or noise_std.shape[-1] != len(_ACTOR_NOISE_METRIC_SUFFIXES)):
                    raise ValueError(
                        'Actor noise measurement must contain four ordered fields')
                for index, suffix in enumerate(_ACTOR_NOISE_METRIC_SUFFIXES):
                    result[f'actor_noise_std_{suffix}'] = (
                        noise_std[..., index].detach().clone())
            continue

        for name in fields:
            value = measurements.get(name)
            if value is not None:
                result[name] = torch.as_tensor(value).detach().clone()
    return result


def record_public_randomization_transition(metrics, values):
    """Record measured randomization values at the shared real-transition seam.

    ``values`` contains only measurements supplied by the backend. Each tensor
    may include environment, body, joint, shape, or vector dimensions; flattening
    makes the denominator the number of measured parameter values, not a
    fabricated zero for an unavailable capability.
    """
    for name, value in values.items():
        if value is None:
            continue
        samples = torch.as_tensor(value).detach().reshape(-1)
        if samples.numel():
            metrics.add(f'Randomization/{name}_mean', samples)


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
