import numpy as np
import pytest

from rl_infra.policy.parity import check_parity, PARITY_ATOL, PARITY_RTOL


def test_small_float32_backend_difference_passes():
    # Observed turning-policy maximum difference was about 9.92e-5.
    expected = np.array([0.0, 0.1, -0.1], dtype=np.float32)
    actual = expected + np.float32(9.918213e-5)
    assert check_parity(actual, expected) < 1e-4
    assert PARITY_ATOL == PARITY_RTOL == 1e-4


def test_material_difference_still_fails():
    with pytest.raises(AssertionError):
        check_parity(np.array([0.001], dtype=np.float32), np.zeros(1, dtype=np.float32))


@pytest.mark.parametrize('actual,expected', [
    ([np.nan], [np.nan]), ([np.inf], [np.inf]), ([0.0], [np.nan]),
    ([[0.0]], [0.0]), ([], []),
])
def test_invalid_outputs_still_fail(actual, expected):
    with pytest.raises(ValueError):
        check_parity(actual, expected)
