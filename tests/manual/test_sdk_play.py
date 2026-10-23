"""Local SDK playback contracts; no DDS, GUI or simulator is started."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
from rl_infra.validation.deployment.runtime import SDK_NAMES
from rl_infra.validation.evaluation.sdk import finite_positive, policy_step, handoff_target


class SdkPlayTests(unittest.TestCase):
    def test_current_builder_endpoint_and_previous_action_are_used(self):
        names = list(reversed(SDK_NAMES))
        config = dict(names=names, dt=.02, lower=[-1]*12, upper=[1]*12,
            action=dict(scale=.5, squash='none', clip=None, clip_target_to_limits=False))
        builder = Mock()
        builder.build.return_value = np.zeros((1,64),np.float32)
        builder.target_reference.return_value = np.full(12,2.)
        policy = Mock()
        policy.get_inputs.return_value = [SimpleNamespace(name='observation_history')]
        policy.run.return_value = [np.ones((1,12),np.float32)]
        previous = np.full(12,.3)
        state = (np.arange(12),np.arange(12)+20,np.array([1.,0,0,0]),np.zeros(3))
        obs,raw,target = policy_step(config,{},policy,builder,7,state,previous,ramp_s=0)
        np.testing.assert_array_equal(builder.build.call_args.kwargs['q'],np.arange(12)[::-1])
        np.testing.assert_array_equal(builder.build.call_args.kwargs['raw'],previous)
        builder.target_reference.assert_called_once_with(7)
        # No extra PD-target clipping beyond the saved training action formula.
        np.testing.assert_array_equal(target,np.full(12,2.5))
        self.assertEqual(obs.shape,(1,64))

    def test_residual_ramp_scales_after_tanh_and_preserves_raw_history(self):
        config = dict(names=SDK_NAMES, dt=.01, lower=[-10]*12, upper=[10]*12,
            action=dict(scale=.4, squash='tanh', clip=None, clip_target_to_limits=False))
        builder = Mock()
        builder.build.return_value = np.zeros((1,64),np.float32)
        builder.target_reference.return_value = np.full(12,1.)
        policy = Mock()
        policy.get_inputs.return_value = [SimpleNamespace(name='observation_history')]
        policy.run.return_value = [np.full((1,12),2.,np.float32)]
        state = (np.zeros(12),np.zeros(12),np.array([1.,0,0,0]),np.zeros(3))
        targets = []
        for step,alpha in [(0,0.),(25,.5),(50,1.),(100,1.)]:
            _,raw,target = policy_step(config,{},policy,builder,step,state,np.zeros(12))
            np.testing.assert_allclose(target,1.+alpha*.4*np.tanh(2.),rtol=1e-6)
            np.testing.assert_array_equal(raw,np.full(12,2.))
            targets.append(target)
        np.testing.assert_array_equal(targets[2],targets[3])
        # The shared configuration is not modified by the ramp.
        self.assertEqual(config['action']['scale'],.4)

    def test_invalid_duration_rejected(self):
        for value in ['0','-1','nan','inf']:
            with self.assertRaises(Exception):
                finite_positive(value)
        self.assertEqual(finite_positive('6.52'),6.52)

    def test_handoff_is_continuous_and_does_not_ramp_residual_twice(self):
        source = np.zeros(12)
        reference = np.ones(12)
        residual = np.full(12,.4)
        for alpha in [0.,.5,1.]:
            target = reference+alpha*residual
            q,kp,kd = handoff_target(source,reference,target,60.,5.,np.full(12,20.),np.ones(12),alpha)
            np.testing.assert_allclose(q,(1-alpha)*source+alpha*reference+alpha*residual)
            np.testing.assert_allclose(kp,60.*(1-alpha)+20.*alpha)
            np.testing.assert_allclose(kd,5.*(1-alpha)+alpha)
        np.testing.assert_array_equal(source,np.zeros(12))


if __name__ == '__main__':
    unittest.main()
