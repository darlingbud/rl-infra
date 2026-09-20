import unittest
import numpy as np

from sim2real.cli.sdk_validate import SDK_NAMES, STAND_PD, joint_maps, joint_target, align_reference_heading, run_parser


class SdkInterfaceTests(unittest.TestCase):
    def test_joint_order_roundtrip(self):
        names=[f'{leg}_{part}_joint' for part in ('hip','thigh','calf')
               for leg in ('FL','FR','RL','RR')]
        to_sdk,to_policy=joint_maps(names)
        values=np.arange(12)
        np.testing.assert_array_equal(values[to_sdk][to_policy],values)
        self.assertEqual(names[to_sdk[0]],'FR_hip_joint')

    def test_reject_duplicate_joint(self):
        with self.assertRaises(ValueError):
            joint_maps(SDK_NAMES[:-1]+[SDK_NAMES[0]])

    def test_residual_and_limits(self):
        c=dict(action=dict(scale=.5,squash='tanh',clip=None,clip_target_to_limits=True),lower=[-1]*12,upper=[1]*12)
        result=joint_target(np.full(12,.9),np.ones(12),c)
        np.testing.assert_array_equal(result,np.ones(12))
        np.testing.assert_allclose(joint_target(np.zeros(12),np.ones(12),c),.5*np.tanh(1))
        with self.assertRaises(ValueError):
            joint_target(np.zeros(12),np.full(12,np.nan),c)

    def test_heading_alignment_preserves_relative_rotation(self):
        from sim2real.artifacts.kinematics import quaternion_matrix
        initial=np.array([np.cos(.15),np.sin(.15),0,0])
        ref={'body_quat_w':np.tile(initial,(3,2,1))}
        measured=np.array([np.cos(.4),0,0,np.sin(.4)])
        align_reference_heading(ref,0,measured)
        np.testing.assert_allclose(quaternion_matrix(ref['body_quat_w'][0,0]),
                                   quaternion_matrix(measured)@quaternion_matrix(initial),atol=1e-7)

    def test_heading_alignment_rotates_the_whole_reference(self):
        """Heading alignment must not change body-frame reference quantities.

        Only rotating body_quat_w left reference_base_lin_vel_b/ang_vel_b turned
        by -yaw, so SDK and real runs starting at different headings fed the
        Actor different references, and body_lin_vel_w stopped matching the
        derivative of body_pos_w.
        """
        from sim2real.artifacts.kinematics import quaternion_matrix
        rng=np.random.default_rng(3)
        frames,bodies,base=4,3,1
        tilt=np.array([np.cos(.1),np.sin(.1),0.,0.])
        def yaw_quat(angle):
            return np.array([np.cos(angle/2),0.,0.,np.sin(angle/2)])
        def multiply(a,b):
            w1,x1,y1,z1=a; w2,x2,y2,z2=b
            return np.array([w1*w2-x1*x2-y1*y2-z1*z2,w1*x2+x1*w2+y1*z2-z1*y2,
                             w1*y2-x1*z2+y1*w2+z1*x2,w1*z2+x1*y2-y1*x2+z1*w2])
        headings=rng.uniform(-1.,1.,(frames,bodies))
        reference={
            'body_quat_w':np.stack([np.stack([multiply(yaw_quat(a),tilt) for a in row]) for row in headings]),
            'body_pos_w':rng.normal(size=(frames,bodies,3)),
            'body_lin_vel_w':rng.normal(size=(frames,bodies,3)),
            'body_ang_vel_w':rng.normal(size=(frames,bodies,3))}
        before={name:value.copy() for name,value in reference.items()}
        measured=multiply(yaw_quat(.9),tilt)
        align_reference_heading(reference,base,measured)
        start=quaternion_matrix(before['body_quat_w'][0,base])
        delta=np.arctan2(quaternion_matrix(measured)[1,0],quaternion_matrix(measured)[0,0]) \
              -np.arctan2(start[1,0],start[0,0])
        co,si=np.cos(delta),np.sin(delta)
        rotation=np.array([[co,-si,0.],[si,co,0.],[0.,0.,1.]])
        for frame in range(frames):
            for body in range(bodies):
                old=quaternion_matrix(before['body_quat_w'][frame,body])
                new=quaternion_matrix(reference['body_quat_w'][frame,body])
                np.testing.assert_allclose(new,rotation@old,atol=1e-7)
                np.testing.assert_allclose(new.T@np.array([0.,0.,-1.]),
                                           old.T@np.array([0.,0.,-1.]),atol=1e-7)
                for name in ('body_lin_vel_w','body_ang_vel_w'):
                    np.testing.assert_allclose(new.T@reference[name][frame,body],
                                               old.T@before[name][frame,body],atol=1e-7)
                np.testing.assert_allclose(reference['body_pos_w'][frame,body],
                                           rotation@before['body_pos_w'][frame,body],atol=1e-7)
        aligned={name:value.copy() for name,value in reference.items()}
        align_reference_heading(reference,base,measured)
        for name,value in aligned.items():
            np.testing.assert_allclose(reference[name],value,atol=1e-12)

    def test_run_arguments_use_physical_stand_gains(self):
        """Standing must use the controller PD, not the exported RL gains.

        The SDK previously sent c['kp']/c['kd'] (20/20/40 with kd 1/1/2) while
        lifting the robot to the reference first frame, so the run could start
        RL already off-balance while the physical entry point used 60/5.
        """
        args=run_parser(['unused.json','--simulator','unused-sim'])
        self.assertEqual(STAND_PD,(60.,5.))
        self.assertEqual((args.stand_kp,args.stand_kd),STAND_PD)
        self.assertEqual((args.duration,args.stand_time),(30.,8.))
        self.assertFalse(args.dry_run)
        for option in (['--stand-kp','0'],['--stand-kd','-1'],['--stand-kp','nan'],
                       ['--stand-time','0'],['--duration','-1']):
            with self.subTest(option=option), self.assertRaises(SystemExit):
                run_parser(['unused.json','--simulator','unused-sim',*option])


if __name__=='__main__':
    unittest.main()
