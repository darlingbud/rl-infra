"""Low-bandwidth visualization of a few live training environments."""
import numpy as np
import uuid


class RerunTrainingObserver:
    def __init__(self, env, url, count=1, every=5, recording_id=None):
        import rerun as rr
        if count <= 0 or count > env.num_envs or every <= 0:
            raise ValueError('Rerun env count/every must be positive and count must not exceed num_envs')
        self.rr, self.count, self.every = rr, count, every
        rr.init('rl_infra_live_training', recording_id=(
            uuid.uuid5(uuid.NAMESPACE_URL,recording_id) if recording_id else None))
        rr.connect(url)
        self.body_ids = {}
        for leg in ('FL','FR','RL','RR'):
            chain = ['base',f'{leg}_hip',f'{leg}_thigh',f'{leg}_calf',f'{leg}_foot']
            self.body_ids[leg] = [env.robot.body_names.index(name) for name in chain]
        self.foot_ids = env.foot_ids
        self.reference_foot_ids = env.reference_foot_ids
        self.contact_ids = [env.motion.arrays['contact_names'].tolist().index(name)
                            for name in env.project_config.task.foot_names]
        self.joint_names = env.motion.arrays['joint_names'].tolist()
        self.link_names = list(env.robot.body_names)
        # Compute the complete reference skeleton once from the exact adapted
        # training URDF. Runtime logging then only indexes cached positions.
        from rl_infra.environment.robot.kinematics import forward
        arrays = env.motion.arrays
        base_index = arrays['body_names'].tolist().index(env.asset['base_body_name'])
        poses = forward(env.cfg.robot_cfg.spawn.asset_path,env.asset['base_body_name'],
                        arrays['body_pos_w'][:,base_index],arrays['body_quat_w'][:,base_index],
                        self.joint_names,arrays['joint_pos'])
        self.reference_chains = {
            leg:np.stack([poses[name][0] for name in
                          ['base',f'{leg}_hip',f'{leg}_thigh',f'{leg}_calf',f'{leg}_foot']],axis=1)
            for leg in ('FL','FR','RL','RR')}

    def log(self, env):
        step = int(env.common_step_counter)
        if step % self.every:
            return
        rr = self.rr
        rr.set_time_sequence('training_step',step)
        origins = env.scene.env_origins[:self.count].detach().cpu().numpy()
        positions = env.robot.data.body_link_pos_w[:self.count].detach().cpu().numpy()-origins[:,None,:]
        orientations = env.robot.data.body_link_quat_w[:self.count].detach().cpu().numpy()
        frames = env.frames[:self.count].detach().cpu().numpy()
        reference = env.reference['body_pos_w'][env.frames[:self.count]][:,env.reference_foot_ids].detach().cpu().numpy()
        contacts = env.reference['contact_state'][env.frames[:self.count]][:,self.contact_ids].detach().cpu().numpy()
        raw = env.raw[:self.count].detach().cpu().numpy()
        terminated = env.reset_terminated[:self.count].detach().cpu().numpy()
        for index in range(self.count):
            offset = np.array([index*1.0,0.,0.],np.float32)
            root = f'env_{index}'
            # Geometry is loaded once by the local renderer under these paths.
            # PhysX link poses (not COM poses); Rerun quaternion order is xyzw.
            for body, name in enumerate(self.link_names):
                rr.log(f'{root}/model/{name}', rr.Transform3D(
                    translation=positions[index,body]+offset,
                    rotation=rr.Quaternion(xyzw=orientations[index,body,[1,2,3,0]]),
                    axis_length=0))
            strips = [positions[index,ids]+offset for ids in self.body_ids.values()]
            rr.log(f'{root}/robot',rr.LineStrips3D(strips,radii=.012,colors=[80,180,255]))
            reference_strips = [chain[frames[index]]+offset for chain in self.reference_chains.values()]
            rr.log(f'{root}/reference_robot',rr.LineStrips3D(
                reference_strips,radii=.006,colors=[255,40,180,150]))
            actual_feet = positions[index,self.foot_ids]+offset
            colors = np.where(contacts[index,:,None] == 1,
                              np.array([40,220,80]),np.array([255,150,30])).astype(np.uint8)
            rr.log(f'{root}/feet/actual',rr.Points3D(actual_feet,radii=.025,colors=colors,
                                                     labels=env.project_config.task.foot_names,show_labels=False))
            rr.log(f'{root}/feet/reference',rr.Points3D(reference[index]+offset,radii=.018,
                                                        colors=[255,40,180],labels=env.project_config.task.foot_names,
                                                        show_labels=False))
            rr.log(f'{root}/reference_frame',rr.Scalar(int(frames[index])))
            rr.log(f'{root}/terminated',rr.Scalar(int(terminated[index])))
            errors = np.linalg.norm(actual_feet-(reference[index]+offset),axis=-1)
            for joint,value in zip(self.joint_names,raw[index]):
                rr.log(f'{root}/raw_action/{joint}',rr.Scalar(float(value)))
            for foot,value in zip(env.project_config.task.foot_names,errors):
                rr.log(f'{root}/foot_error/{foot}',rr.Scalar(float(value)))
