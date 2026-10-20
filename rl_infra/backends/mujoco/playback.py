"""Pure kinematic reference preview: no mj_step, controller or policy."""
from pathlib import Path
from queue import SimpleQueue, Empty
import time

import numpy as np

from rl_infra.environment.robot.robot_asset import sha256
from rl_infra.backends.mujoco.model import inspect_model, load_model
from rl_infra.environment.motion.loop import apply_cycle_delta
from rl_infra.environment.motion.playback import ReferenceSampler
from rl_infra.environment.motion.validation import inspect_motion, require


class ReferencePlayer:
    def __init__(self, motion_path, asset_path, timestep, stationary_s=0.0, motion_config=None,
                 cycle_transform=False):
        import mujoco
        from rl_infra.environment.motion import generate as trajectory
        self.motion = inspect_motion(motion_path)
        generation = trajectory.from_config(motion_config) if motion_config is not None else None
        if generation is not None:
            self.motion = trajectory.generate(self.motion, **generation)
        asset = inspect_model(asset_path)
        m = self.motion.manifest
        self.display_asset_hash = sha256(Path(asset_path))
        require(m['robot_interface_id'] == asset['robot_interface_id'] and m['base_body_name'] == asset['base_body_name'],
                'playback.interface', 'robot/base mismatch')
        self.model, self.data, self.mapping = load_model(asset_path, timestep)
        self.sampler = ReferenceSampler(self.motion, self.mapping['joint_names'],stationary_s,
                                        cycle_transform=cycle_transform)
        limits = self.model.jnt_range[self.mapping['joint_ids']]
        require(np.all(self.sampler.joints >= limits[:,0]-1e-7) and np.all(self.sampler.joints <= limits[:,1]+1e-7),
                'playback.joint_limits', 'reference exceeds display model joint limits; no clipping performed')
        require(self.sampler.duration > 0, 'playback.duration', 'at least two distinct timestamps required')
        base = self.mapping['base_body_id']
        free = self.model.body_jntadr[base]
        require(free >= 0 and self.model.jnt_type[free] == mujoco.mjtJoint.mjJNT_FREE,
                'playback.base', 'base must carry a free joint')
        self.base_qpos = int(self.model.jnt_qposadr[free])
        self.compatibility = self.compare_reference()
        self.apply(0)

    def compare_reference(self):
        """Measure display-model FK differences; never replace stored reference arrays."""
        from rl_infra.environment.robot.kinematics import quaternion_matrix
        report = {'source_asset_manifest_sha256': self.motion.manifest['asset']['manifest_sha256'],
                  'display_asset_manifest_sha256': self.display_asset_hash,
                  'identity_matches': self.motion.manifest['asset']['manifest_sha256'] == self.display_asset_hash,
                  'display_state': 'configured model FK from reference base/joints', 'reference_body_errors': {}}
        if self.motion.manifest['profile'] != 'training':
            report['reference_body_check'] = 'not_available_in_source'
            return report
        arrays = self.motion.arrays
        names = arrays['body_names'].tolist()
        maximum_p, maximum_r = {}, {}
        for frame,t in enumerate(self.sampler.timestamps):
            self.apply(float(t))
            for column,name in enumerate(names):
                if name in self.mapping['keybody_names']:
                    i = self.mapping['keybody_names'].index(name)
                    parent = self.mapping['keybody_parent_ids'][i]
                    rotation = self.data.xmat[parent].reshape(3,3)
                    position = self.data.xpos[parent]+rotation@np.asarray(self.mapping['keybody_local_positions'][i])
                else:
                    import mujoco
                    body = mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,name)
                    if body < 0:
                        report['reference_body_errors'][name] = {'status': 'unmapped'}
                        continue
                    position,rotation = self.data.xpos[body],self.data.xmat[body].reshape(3,3)
                dp = float(np.linalg.norm(position-arrays['body_pos_w'][frame,column]))
                delta = rotation @ quaternion_matrix(arrays['body_quat_w'][frame,column]).T
                dr = float(np.arccos(np.clip((np.trace(delta)-1)/2,-1,1)))
                maximum_p[name] = max(maximum_p.get(name,0),dp)
                maximum_r[name] = max(maximum_r.get(name,0),dr)
        report['reference_body_errors'].update({name: {'max_position_error_m': maximum_p[name],
                                                       'max_orientation_error_rad': maximum_r[name]}
                                               for name in maximum_p})
        return report

    def apply(self, seconds, cycles=0):
        import mujoco
        position, quaternion, joints = self.sampler.sample(seconds)
        if self.sampler.cycle is not None and cycles:
            # 第 `cycles` 圈的累计位姿增量（每圈"接回上一圈终点"的刚体变换）。
            position, quaternion = apply_cycle_delta(position, quaternion, self.sampler.cycle, cycles)
        start = self.base_qpos
        self.data.qpos[start:start+3] = position
        self.data.qpos[start+3:start+7] = quaternion
        self.data.qpos[self.mapping['qpos_indices']] = joints
        self.data.qvel[:] = 0
        self.data.ctrl[:] = 0
        self.data.time = seconds
        mujoco.mj_forward(self.model, self.data)
        require(np.isfinite(self.data.xpos).all(), 'playback.state', 'non-finite FK result')

    def check(self):
        # Include authored frames and interpolated midpoints without a display.
        times = self.sampler.timestamps
        for t in np.sort(np.concatenate((times, (times[:-1]+times[1:])/2))):
            self.apply(float(t))
        self.apply(0)
        return {'motion_id': self.motion.manifest['motion_id'], 'frames': len(times),
                'duration_s': self.sampler.duration, 'samples_checked': 2*len(times)-1,
                'skipped_duplicate_endpoint': self.sampler.skipped_duplicate_endpoint,
                'stationary_frames':self.sampler.stationary_frames,
                'mode': 'kinematic', 'training_ready': False, 'model_compatibility': self.compatibility}

    def video(self, destination, clock, cycles=3):
        import math
        import subprocess
        import mujoco
        from PIL import Image, ImageDraw
        destination = Path(destination).resolve()
        if cycles < 1:
            raise ValueError('cycles must be positive')
        if destination.exists():
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True,exist_ok=True)
        width,height,fps = 960,720,50
        self.model.vis.global_.offwidth = max(width,self.model.vis.global_.offwidth)
        self.model.vis.global_.offheight = max(height,self.model.vis.global_.offheight)
        camera = mujoco.MjvCamera()
        camera.lookat[:] = self.sampler.positions.mean(axis=0)
        camera.distance, camera.azimuth, camera.elevation = 1.8, 140, -25
        frames = math.ceil(cycles*(clock.duration/clock.speed+clock.hold)*fps)
        command = ['ffmpeg','-nostdin','-v','error','-n','-f','rawvideo','-pix_fmt','rgb24',
                   '-s',f'{width}x{height}','-r',str(fps),'-i','pipe:0','-an',
                   '-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(destination)]
        with mujoco.Renderer(self.model,height=height,width=width) as renderer:
            process = subprocess.Popen(command,stdin=subprocess.PIPE)
            try:
                for _ in range(frames):
                    self.apply(clock.position, clock.cycles)
                    renderer.update_scene(self.data,camera=camera)
                    frame = Image.fromarray(renderer.render())
                    draw = ImageDraw.Draw(frame)
                    draw.rectangle((0,0,width,48),fill=(22,26,32))
                    draw.text((16,8),self.motion.manifest['motion_id']+' | Kinematic reference',fill='white')
                    draw.text((16,28),f'{clock.speed:g}x | t={clock.position:.2f}s | loop {clock.cycles+1}/{cycles} | '+('HOLD' if clock.holding else 'PLAY'),fill='white')
                    process.stdin.write(frame.tobytes())
                    clock.advance(1/fps)
            finally:
                process.stdin.close()
                code = process.wait()
            if code:
                raise RuntimeError(f'ffmpeg exited with {code}')
        return {'video':str(destination),'fps':fps,'frames':frames,'duration_s':frames/fps}

    def show(self, clock):
        import mujoco
        import mujoco.viewer
        import glfw
        keys = SimpleQueue()
        with mujoco.viewer.launch_passive(self.model, self.data, key_callback=keys.put) as viewer:
            viewer.cam.lookat[:] = self.data.xpos[self.mapping['base_body_id']]
            viewer.cam.distance = 2.5
            viewer.cam.azimuth = 135
            viewer.cam.elevation = -20
            previous = time.monotonic()
            while viewer.is_running():
                now = time.monotonic()
                clock.advance(now-previous)
                previous = now
                while True:
                    try:
                        key = keys.get_nowait()
                    except Empty:
                        break
                    if key == glfw.KEY_SPACE:
                        clock.paused = not clock.paused
                    elif key == glfw.KEY_UP:
                        clock.set_speed(min(4.0, clock.speed*1.25))
                    elif key == glfw.KEY_DOWN:
                        clock.set_speed(max(0.1, clock.speed/1.25))
                    elif key == glfw.KEY_R:
                        clock.restart()
                with viewer.lock():
                    self.apply(clock.position, clock.cycles)
                state = 'PAUSED' if clock.paused else ('HOLD' if clock.holding else 'PLAY')
                viewer.set_texts([(mujoco.mjtFontScale.mjFONTSCALE_150,
                                   mujoco.mjtGridPos.mjGRID_TOPLEFT,
                                   f'{state} | {clock.speed:.2f}x | {clock.position:.2f}/{clock.duration:.2f}s | loop {clock.cycles+1}',
                                   'Display-model FK (not stored body poses)\nSpace: pause  Up/Down: speed  R: restart')])
                viewer.sync()
                time.sleep(1/120)
