from deployment_export.export import motion_document
from deployment_export.package_helpers import motion_parameters
import pytest


def test_v1_parameters():
    parameters, bindings = motion_parameters(12)
    assert [p['default'] for p in parameters] == [0, 12, 0, 1]
    assert [p['type'] for p in parameters] == ['integer', 'integer', 'number', 'integer']
    assert parameters[0]['range']['maximum'] == 11
    assert motion_document('walk', '1', 'Walk', 12)['parameters'] == parameters
    assert len(bindings) == 4


@pytest.mark.parametrize('frames', [0, -1])
def test_invalid_frame_count(frames):
    with pytest.raises(ValueError, match='frame_count'):
        motion_parameters(frames)
