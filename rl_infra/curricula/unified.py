"""Count-based joint DR progression; no evaluation rollouts or grouped scheduler."""
from collections import deque
import math


def course_errors(errors, foot_error_vector, names):
    """RMS across foot 3D distances (not across the 12 scalar coordinates).

    Termination keeps its maximum-foot error; only the course can select RMS.
    """
    values = dict(errors)
    if 'foot_position_rms_m' in names:
        values['foot_position_rms_m'] = foot_error_vector.square().sum(-1).mean(-1).sqrt()
    return {name: values[name] for name in names}



class GateAccumulator:
    """GPU counters, drained once per PPO iteration, before any environment reset."""
    def __init__(self, passing, device):
        import torch
        self.names = tuple(passing['error_gates'])
        self.thresholds = tuple(passing['error_gates'][n]['threshold'] for n in self.names)
        # per-step samples, each gate count, completed episodes, successful episodes
        self.counts = torch.zeros(len(self.names)+3, dtype=torch.int64, device=device)

    def add(self, errors, terminated, truncated):
        import torch
        if set(errors) != set(self.names):
            raise ValueError('Course gate error names differ from configuration')
        if terminated.ndim != 1 or truncated.shape != terminated.shape:
            raise ValueError('Expected one termination flag per environment')
        self.counts[0] += terminated.numel()
        for i, (name, threshold) in enumerate(zip(self.names, self.thresholds)):
            value = errors[name]
            if value.shape != terminated.shape:
                raise ValueError('Expected one scalar error per environment: '+name)
            self.counts[1+i] += (torch.isfinite(value) & (value >= 0) & (value <= threshold)).sum()
        done = terminated.bool() | truncated.bool()
        self.counts[-2] += done.sum()
        self.counts[-1] += (truncated.bool() & ~terminated.bool()).sum()

    def drain(self):
        # The only device-to-host synchronization: one tiny vector per iteration.
        counts = self.counts.tolist()
        self.counts.zero_()
        return {'samples': counts[0], 'within': dict(zip(self.names, counts[1:-2])),
                'episodes': counts[-2], 'successes': counts[-1]}


class UnifiedCurriculum:
    """A rolling window of raw counts at one shared DR level."""
    def __init__(self, config):
        self.config = config
        self.passing = config['passing']
        if config['scheduler']['strategy'] != 'unified':
            raise ValueError('Expected unified DR scheduler')
        if self.passing['reduction'] != 'within_threshold_fraction':
            raise ValueError('Expected threshold-fraction curriculum gates')
        if config['scheduler']['allow_demotion'] or not config['scheduler']['reset_window_on_upgrade']:
            raise ValueError('Unified course requires no demotion and a fresh window on upgrade')
        n, step, initial = config['num_levels'], config['step_size'], config['initial_level']
        if type(n) is not int or n <= 0 or not math.isfinite(step) or not math.isclose(n*step, 1.):
            raise ValueError('DR levels must cover strength 0 through 1')
        if type(initial) is not int or not 0 <= initial <= n:
            raise ValueError('Invalid initial DR level')
        window = self.passing['window_iterations']
        if type(window) is not int or window <= 0:
            raise ValueError('Window must contain a positive integer number of iterations')
        if not 0 <= self.passing['success_rate_min'] <= 1:
            raise ValueError('Invalid success-rate threshold')
        if not self.passing['error_gates']:
            raise ValueError('At least one error gate is required')
        for gate in self.passing['error_gates'].values():
            if not math.isfinite(gate['threshold']) or gate['threshold'] < 0 or not 0 <= gate['fraction_min'] <= 1:
                raise ValueError('Invalid error gate')
        self.level = initial
        self.window = deque(maxlen=window)

    @property
    def strength(self):
        return self.level*self.config['step_size']

    def _validate_counts(self, counts):
        if set(counts) != {'samples','within','episodes','successes'}:
            raise ValueError('Invalid curriculum counts')
        if set(counts['within']) != set(self.passing['error_gates']):
            raise ValueError('Curriculum gate names differ')
        values = [counts['samples'],counts['episodes'],counts['successes'],*counts['within'].values()]
        if any(type(v) is not int or v < 0 for v in values):
            raise ValueError('Curriculum counts must be nonnegative integers')
        if (counts['successes'] > counts['episodes'] or counts['episodes'] > counts['samples']
                or any(v > counts['samples'] for v in counts['within'].values())):
            raise ValueError('Curriculum numerator exceeds denominator')

    def metrics(self):
        samples = sum(v['samples'] for v in self.window)
        episodes = sum(v['episodes'] for v in self.window)
        return {'level': self.level, 'strength': self.strength,
                'window_iterations': len(self.window), 'samples': samples, 'episodes': episodes,
                'success_rate': sum(v['successes'] for v in self.window)/episodes if episodes else 0.,
                'fractions': {name: sum(v['within'][name] for v in self.window)/samples if samples else 0.
                              for name in self.passing['error_gates']}}

    def observe(self, counts):
        self._validate_counts(counts)
        self.window.append({**counts, 'within': dict(counts['within'])})
        measured = self.metrics()
        complete = len(self.window) == self.window.maxlen and all(v['samples'] > 0 for v in self.window)
        passes = (complete and measured['episodes'] > 0
                  and measured['success_rate'] >= self.passing['success_rate_min']
                  and all(measured['fractions'][name] >= gate['fraction_min']
                          for name,gate in self.passing['error_gates'].items()))
        upgraded = bool(self.config['enabled'] and passes and self.level < self.config['num_levels'])
        if upgraded:
            self.level += 1
            self.window.clear()
        return {'upgraded': upgraded, 'level': self.level, 'strength': self.strength,
                'evaluated_window': measured}

    def state_dict(self):
        return {'format': 'unified-dr-v1', 'level': self.level,
                'window': [{**v, 'within': dict(v['within'])} for v in self.window]}

    def load_state_dict(self, state):
        if set(state) != {'format','level','window'} or state['format'] != 'unified-dr-v1':
            raise ValueError('Unsupported DR curriculum state; grouped states are not accepted')
        if type(state['level']) is not int or not 0 <= state['level'] <= self.config['num_levels']:
            raise ValueError('Invalid restored DR level')
        if len(state['window']) > self.window.maxlen:
            raise ValueError('Restored curriculum window is too long')
        for counts in state['window']:
            self._validate_counts(counts)
        self.level = state['level']
        self.window.clear()
        self.window.extend({**v, 'within': dict(v['within'])} for v in state['window'])
