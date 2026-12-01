"""Shared float32 ONNX/source consistency gate (not a physical safety limit)."""
import numpy as np

PARITY_RTOL = 1e-4
PARITY_ATOL = 1e-4


def check_parity(actual, expected):
    """Allow small backend roundoff, but reject shape errors and nonfinite data."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape or not actual.size:
        raise ValueError('Model parity shape mismatch or empty output')
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError('Nonfinite model parity output')
    np.testing.assert_allclose(actual, expected, rtol=PARITY_RTOL, atol=PARITY_ATOL,
                               equal_nan=False)
    return float(np.max(np.abs(actual - expected)))
