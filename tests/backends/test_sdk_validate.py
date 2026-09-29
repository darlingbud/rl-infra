import unittest
import numpy as np

from sim2real.cli.sdk_validate import (SDK_NAMES, STAND_JOINTS, STAND_PD, STAND_TOLERANCE_RAD,
                                       align_reference_heading, beat_wait_s, joint_maps, joint_target,
                                       off_stance_segments, parse_beat_phases, reference_beat_phase,
                                       run_parser, stance_deviation, warn_if_clip_off_stance)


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

    def test_one_shot_reference_holds_its_last_frame(self):
        """A one-shot runtime reference clamps instead of wrapping."""
        from types import SimpleNamespace
        from sim2real.backends.mujoco.observations import ActorObservation
        frames = 5
        r = dict(fps=np.array(25.),
                 joint_pos=np.arange(frames, dtype=float)[:, None]*np.ones((1, 4)),
                 joint_vel=np.zeros((frames, 4)),
                 body_names=np.array(['base']),
                 body_pos_w=np.zeros((frames, 1, 3)),
                 body_quat_w=np.tile([1., 0., 0., 0.], (frames, 1, 1)),
                 body_lin_vel_w=np.zeros((frames, 1, 3)),
                 body_ang_vel_w=np.zeros((frames, 1, 3)))
        c = SimpleNamespace(actor_terms=['reference_joint_pos'], actor_history_terms=[],
                            history_offsets=[0], future_reference_offsets=[],
                            reference_time_offset_steps=0)
        hold = frames/25.-1/25.
        one_shot = ActorObservation(c, r, ['joint'], control_dt=.02, horizon_s=100.,
                                    base_index=0, periodic=False, continuous=True)
        self.assertAlmostEqual(float(one_shot.times(999, [0])[0]), hold)
        np.testing.assert_allclose(one_shot.target_reference(999), r['joint_pos'][-1])
        closed = ActorObservation(c, r, ['joint'], control_dt=.02, horizon_s=100.,
                                  base_index=0, periodic=True, continuous=True)
        self.assertAlmostEqual(float(closed.times(999, [0])[0]), (999*.02) % (frames/25.))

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

    def test_viewing_loop_override_is_explicit(self):
        """A viewer may replay a closed recording continuously; the deviation is recorded.

        The policy contract stays the saved one, so the override must be visible in
        runtime.json rather than silently changing what was trained.
        """
        from sim2real.motions.loop import viewing_loop
        self.assertEqual(viewing_loop('manifest',0.2,None,None),('manifest',0.2,{}))
        mode,dwell,changes=viewing_loop('manifest',0.2,'repeat',0.0)
        self.assertEqual((mode,dwell),('repeat',0.0))
        self.assertEqual(changes['loop_mode'],{'training':'manifest','viewing':'repeat'})
        self.assertEqual(changes['loop_stationary_s'],{'training':0.2,'viewing':0.0})
        self.assertEqual(viewing_loop('repeat',0.0,'repeat',0.0)[2],{})
        self.assertEqual(viewing_loop('repeat',0.2,None,0.2)[2],{})
        for bad in (-0.1,float('nan')):
            with self.subTest(dwell=bad), self.assertRaises(ValueError):
                viewing_loop('manifest',0.2,None,bad)

    def test_run_arguments_use_physical_stand_gains(self):
        """Standing must use the controller PD, not the exported RL gains.

        The SDK previously sent c['kp']/c['kd'] (20/20/40 with kd 1/1/2) while
        lifting the robot to the reference first frame, so the run could start
        RL already off-balance while the physical entry point used 60/5.
        """
        args=run_parser(['unused.json','--simulator','unused-sim'])
        self.assertEqual(STAND_PD,(60.,5.))
        self.assertEqual((args.stand_kp,args.stand_kd),STAND_PD)
        self.assertEqual((args.duration,args.stand_time),(30.,2.))
        self.assertEqual(args.stand_hold,1.)
        self.assertFalse(args.dry_run)
        for option in (['--stand-kp','0'],['--stand-kd','-1'],['--stand-kp','nan'],
                       ['--stand-time','0'],['--duration','-1'],['--stand-hold','-0.5']):
            with self.subTest(option=option), self.assertRaises(SystemExit):
                run_parser(['unused.json','--simulator','unused-sim',*option])

    def test_stand_phase_defaults_to_the_canonical_stance(self):
        """Every clip starts standing: the stand phase no longer lifts to the clip's first frame.

        A clip recorded mid-gait used to be the stand-phase target, so the robot was asked to
        hold an unbalanced pose while standing. `--stand-pose clip` keeps that old behaviour for
        comparisons only.
        """
        args=run_parser(['unused.json','--simulator','unused-sim'])
        self.assertEqual(args.stand_pose,'standard')
        self.assertEqual(run_parser(['unused.json','--simulator','unused-sim',
                                     '--stand-pose','clip']).stand_pose,'clip')
        with self.assertRaises(SystemExit):
            run_parser(['unused.json','--simulator','unused-sim','--stand-pose','other'])
        self.assertEqual(len(STAND_JOINTS),len(SDK_NAMES))
        np.testing.assert_allclose(STAND_JOINTS,[0.,0.78,-1.43]*4)

    def test_canonical_stance_matches_the_robot_asset_keyframes(self):
        """The stance belongs to the versioned asset, so it cannot drift inside this file.

        The joint angles are identical in every keyframe; the base height follows the foot model
        (mesh feet 0.325828305, sphere feet 0.3442008054990361), which is why the local simulator
        cannot simply reuse the grounded number.
        """
        import re
        from pathlib import Path
        root=Path(__file__).resolve().parents[2]
        bases=[]
        for variant in ('mujoco','mujoco_grounded'):
            with self.subTest(variant=variant):
                model=root/'assets/robots/go2'/variant/'model'
                keyframes=[]
                for path in sorted(model.glob('*.xml')):
                    match=re.search(r'<key name="home" qpos="([^"]+)"',path.read_text())
                    if match: keyframes.append((path,match.group(1)))
                self.assertTrue(keyframes,f'{variant}: expected a home keyframe')
                for path,qpos in keyframes:
                    values=[float(value) for value in qpos.split()]
                    self.assertGreater(values[2],0.30,msg=f'{variant}/{path.name}: base too low')
                    self.assertLess(values[2],0.36,msg=f'{variant}/{path.name}: base too high')
                    np.testing.assert_allclose(values[7:],STAND_JOINTS,atol=1e-9,
                                               err_msg=f'{variant}/{path.name}: joint angles drifted')
                    bases.append(values[2])
        # The mesh-foot variant is the one the local simulator uses; keep its value pinned.
        self.assertIn(0.325828305,bases)

    def test_a_mid_motion_clip_start_is_reported_not_failed(self):
        """A clip that starts off-stance is reported; replay and the export stay untouched."""
        import contextlib, io
        self.assertEqual(stance_deviation(STAND_JOINTS,SDK_NAMES),0.)
        # dance_c5_pawcircle's recorded frame 0 lifts the front-right leg (0.326 rad on the calf).
        paw=[0.,0.887,-1.771]+[0.,0.785,-1.411]+[0.062,0.863,-1.483]+[0.061,0.814,-1.468]
        self.assertGreater(stance_deviation(paw,SDK_NAMES),STAND_TOLERANCE_RAD)
        stream=io.StringIO()
        with contextlib.redirect_stderr(stream), contextlib.redirect_stdout(stream):
            self.assertGreater(warn_if_clip_off_stance(paw,SDK_NAMES),STAND_TOLERANCE_RAD)
        self.assertIn('warning',stream.getvalue())
        stream=io.StringIO()
        with contextlib.redirect_stderr(stream), contextlib.redirect_stdout(stream):
            self.assertEqual(warn_if_clip_off_stance(STAND_JOINTS,SDK_NAMES),0.)
        self.assertEqual(stream.getvalue(),'')

    def test_stance_deviation_rejects_the_wrong_joint_count(self):
        with self.assertRaises(ValueError):
            stance_deviation(np.zeros(6),SDK_NAMES)


class SegmentSafetyTests(unittest.TestCase):
    """串播前的接缝前提：clip 首末帧必须落在标准站姿上（c5_pawcircle 那类会把机器人扑倒）。"""

    def _segment(self,joints,name):
        return (dict(names=SDK_NAMES,motion=name),dict(joint_pos=np.asarray(joints,float)),None,None)

    def test_off_stance_segments_flags_either_end(self):
        stance=np.tile([0.,0.78,-1.43],4)
        clean=self._segment(np.tile(stance,(3,1)),'dance_clean')
        head_bad=stance.copy(); head_bad[2]+=0.33
        lifted=self._segment(np.vstack([head_bad,np.tile(stance,(2,1))]),'dance_c5_pawcircle')
        tail_bad=stance.copy(); tail_bad[2]-=0.30
        crashed=self._segment(np.vstack([np.tile(stance,(2,1)),tail_bad]),'dance_e1_turn2step')
        offenders=off_stance_segments([clean,lifted,crashed])
        self.assertEqual([item['index'] for item in offenders],[1,2])
        self.assertAlmostEqual(offenders[0]['first'],0.33,places=6)
        self.assertAlmostEqual(offenders[1]['last'],0.30,places=6)
        self.assertEqual(off_stance_segments([clean]),[])

    def test_off_stance_segments_tolerates_rounding_noise(self):
        stance=np.tile([0.,0.78,-1.43],4)+1e-6
        self.assertEqual(off_stance_segments([self._segment(np.tile(stance,(2,1)),'dance_clean')]),[])

    def test_off_stance_segments_skips_shape_mismatch(self):
        self.assertEqual(off_stance_segments([self._segment(np.zeros((2,6)),'dance_broken')]),[])


class SegmentBeatAlignmentTests(unittest.TestCase):
    """相位对齐（--segment-beat）：首拍检测与网格等待都是纯函数，可离线逐位核对。"""

    def test_beat_phase_finds_the_first_activity_peak(self):
        # 12 个关节同相位、不同幅度 → 跨关节 std = |sin|·std(幅度) → 首个峰在 T/4。
        dt,period=0.02,0.8
        times=np.arange(100)*dt
        amplitudes=np.arange(1.,13.)
        reference=dict(joint_pos=np.sin(2*np.pi*times/period)[:,None]*amplitudes[None,:])
        self.assertAlmostEqual(reference_beat_phase(reference,dt),period/4,places=3)

    def test_beat_phase_is_zero_without_a_clear_beat(self):
        self.assertEqual(reference_beat_phase(dict(joint_pos=np.tile(np.arange(12.),(50,1))),0.02),0.)
        self.assertEqual(reference_beat_phase(dict(joint_pos=np.zeros((1,12))),0.02),0.)

    def test_beat_wait_lands_the_first_beat_on_the_grid(self):
        grid,anchor=0.495,0.12
        wait=beat_wait_s(1.0,0.14,grid,anchor)
        self.assertAlmostEqual(wait,0.465,places=6)
        # 等待结束后，该段首拍 (now+wait+phase) 必须落在 anchor+k*grid 上（第 3 个网格点）。
        self.assertAlmostEqual((1.0+wait+0.14-anchor)/grid,3.,places=6)
        self.assertEqual(beat_wait_s(1.0,0.14,0.,anchor),0.)      # 网格 0 = 关闭对齐
        self.assertEqual(beat_wait_s(anchor-0.14,0.14,grid,anchor),0.)  # 已在网格上则不等待

    def test_parse_beat_phases_overrides_and_measures(self):
        measured=lambda index: 0.1*index
        self.assertEqual(parse_beat_phases('0.5,auto',3,measured),[0.5,0.1,0.2])
        self.assertEqual(parse_beat_phases('',2,measured),[0.,0.1])
        with self.assertRaises(ValueError):
            parse_beat_phases('0.5,abc',2,measured)


if __name__=='__main__':
    unittest.main()
