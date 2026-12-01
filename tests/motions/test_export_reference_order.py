"""Deployment adapters use named trajectory columns just like native training."""
from pathlib import Path
import numpy as np
import pytest
from omegaconf import OmegaConf
from rl_infra.config.experiment import compose_experiment
from rl_infra.environment.motion.validation import inspect_motion
from rl_infra.validation.reference import select_trained_motion

ROOT=Path(__file__).resolve().parents[2]

def test_export_reference_adapts_named_source_columns_without_rewriting_hashes():
    c=compose_experiment(overrides=['experiment=mimic_control_transition',
        'motion.bundle=assets/motions/go2_stand_10s']).config
    OmegaConf.set_readonly(c,False)
    source=inspect_motion(ROOT/c.motion.bundle)
    original=source.arrays['joint_names'].tolist()
    names=list(c.robot.joint_names)
    assert original!=names
    metadata={'motion_hashes':source.hashes,'joint_names':names}
    adapted=select_trained_motion(c,metadata,ROOT)
    assert adapted.hashes==source.hashes
    assert adapted.arrays['joint_names'].tolist()==names
    order=[original.index(n) for n in names]
    for key in ('joint_pos','joint_vel'):
        np.testing.assert_array_equal(adapted.arrays[key],source.arrays[key][:,order])
    np.testing.assert_array_equal(inspect_motion(ROOT/c.motion.bundle).arrays['joint_names'],source.arrays['joint_names'])
    with pytest.raises(ValueError,match='exactly match'):
        select_trained_motion(c,dict(metadata,joint_names=names[:-1]+['missing']),ROOT)
