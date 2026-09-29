import importlib.util
from pathlib import Path

import numpy as np


def builder():
    path = Path(__file__).resolve().parents[2] / 'tools/diagnostics/external_mimic_sdk.py'
    spec = importlib.util.spec_from_file_location('external_mimic', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    q = np.repeat(np.arange(168)[:, None], 12, axis=1).astype(float)
    reference = dict(joint_pos=q, joint_vel=q+1000,
                     body_quat_w=np.tile([1., 0., 0., 0.], (168, 1, 1)))
    return module.Observation(reference, np.zeros(12))


def test_cycle_target_and_logger_wrap():
    b = builder()
    for step, frame in [(167, 167), (168, 0), (169, 1), (336, 0)]:
        assert b.index(step) == frame
        assert b.frame_index(step) == frame
        np.testing.assert_array_equal(b.reference_quaternion(step), [1, 0, 0, 0])
        np.testing.assert_array_equal(b.target_reference(step), np.full(12, frame))
        np.testing.assert_allclose(b.times(step, [1]), [frame*.02])


def test_future_clamps_but_current_wraps_and_previous_action_is_preserved():
    b = builder()
    def obs(step):
        return b.build(step=step, base_quat=[1,0,0,0], omega_body=np.zeros(3),
                       q=np.zeros(12), dq=np.zeros(12), raw=np.full(12, .7))[0]
    last = obs(167)
    assert last.shape == (165,)
    np.testing.assert_array_equal(last[69:].reshape(8,12), np.full((8,12),167))
    first = obs(168)
    np.testing.assert_array_equal(first[:12], np.zeros(12))
    np.testing.assert_array_equal(first[69:].reshape(8,12)[:,0], np.arange(1,9))
    np.testing.assert_allclose(first[57:69], .7)
