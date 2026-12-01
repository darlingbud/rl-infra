"""Robot standard order independent of physics, motion serialization and policy."""
GO2_JOINT_NAMES = tuple(f'{leg}_{joint}_joint' for leg in ('FL','FR','RL','RR')
                        for joint in ('hip','thigh','calf'))

GO2_KEYPOINT_POSITIONS = {f'{leg}_foot': (0.,0.,-.213) for leg in ('FL','FR','RL','RR')}
