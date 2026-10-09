"""Temporary operator-run experiment: filter Actor dq only, preserving native feedback."""
import numpy as np
from rl_infra.cli import collect_real
from rl_infra.collection import sdk

ALPHA = 0.5


class FilteredObservation:
    def __init__(self, builder):
        self.builder = builder
        self.filtered = None

    def reset(self):
        self.filtered = None
        self.builder.reset()

    def build(self, frame, base_pos, base_quat, base_vel_body, omega_body,
              q, dq, raw, target, base_index, periodic):
        measured = np.asarray(dq, dtype=np.float32)
        if not np.isfinite(measured).all():
            raise ValueError('Non-finite joint velocity')
        self.filtered = (measured.copy() if self.filtered is None else
                         ALPHA*measured + (1-ALPHA)*self.filtered)
        return self.builder.build(frame, base_pos, base_quat, base_vel_body,
                                  omega_body, q, self.filtered, raw, target,
                                  base_index, periodic)


def main():
    original_load = sdk.load
    original_recorder = collect_real.Recorder

    def load(path):
        c, reference, policy, builder = original_load(path)
        if c['observation']['history_layout'] != 'term_major' or c['observation']['history_order'] != 'oldest_first':
            raise ValueError('Temporary recorder requires term_major, oldest_first history')
        return c, reference, policy, FilteredObservation(builder)

    class FilterRecorder(original_recorder):
        def __init__(self, directory, metadata):
            metadata = dict(metadata)
            metadata['actor_dq_filter'] = dict(kind='causal_ema', alpha=ALPHA,
                initialization='first measured sample; reset at RL start',
                scope='Actor joint_vel_rel only; native measured_dq and PD unchanged')
            spec = next(t for t in metadata['policy_interface']['observations']['actor']['history_terms']
                        if t['name'] == 'joint_vel_rel')
            self.dq_end = spec['offset'] + spec['flattened_length']
            self.dq_width = spec['length_per_frame']
            super().__init__(directory, metadata)

        def write(self, table, row):
            if table == 'control':
                row = dict(row)
                row['actor_filtered_dq'] = np.asarray(row['obs'])[self.dq_end-self.dq_width:self.dq_end].copy()
            return super().write(table, row)

    sdk.load = load
    collect_real.Recorder = FilterRecorder
    print('[TEMP experiment] Actor dq EMA alpha=0.5; first-sample initialization; raw dq retained', flush=True)
    collect_real.main()


if __name__ == '__main__':
    main()
