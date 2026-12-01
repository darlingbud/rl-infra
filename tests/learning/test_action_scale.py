from types import SimpleNamespace
from pathlib import Path
import numpy as np
import pytest
import torch
from rl_infra.learning.action.scale import resolve_scale
from rl_infra.learning.action.numpy import action_target as numpy_target
from rl_infra.learning.action.tensor import action_target as torch_target
from rl_infra.config.experiment import compose_experiment


def test_named_scale_joint_order_and_backend_parity():
    names = ['RR_calf_joint','FL_hip_joint','FR_thigh_joint']
    scale = resolve_scale({'hip_joint':.1,'thigh_joint':.2,'calf_joint':.25},names)
    assert scale == [.25,.1,.2]
    c = SimpleNamespace(scale=scale,squash='tanh',clip=None)
    raw = np.array([[100.,-100.,100.]],dtype=np.float32)
    ref = np.array([[.1,.2,.3]],dtype=np.float32)
    expected = ref+np.array([[.25,-.1,.2]])
    np.testing.assert_allclose(numpy_target(raw,ref,c,-10,10),expected)
    actual = torch_target(torch.from_numpy(raw),torch.from_numpy(ref),c,-10,10,scale=torch.tensor(scale))
    np.testing.assert_allclose(actual.numpy(),expected,atol=1e-7)
    assert resolve_scale(.5,names)==.5


def test_hydra_mapping():
    c=compose_experiment(Path(__file__).resolve().parents[2],[
        'action.scale={hip_joint:0.10,thigh_joint:0.20,calf_joint:0.25}']).config
    assert resolve_scale(c.action.scale,['FL_hip_joint'])==[.1]


@pytest.mark.parametrize('scale',[0,-1,float('nan'),True,{'hip_joint':.1},
    {'hip_joint':.1,'thigh_joint':.2,'calf_joint':float('inf')}])
def test_invalid_scale(scale):
    with pytest.raises(ValueError): resolve_scale(scale,[])
