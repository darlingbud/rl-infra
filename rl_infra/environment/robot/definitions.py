"""Robot standard order independent of physics, motion serialization and policy."""
GO2_JOINT_NAMES = tuple(f'{leg}_{joint}_joint' for leg in ('FL','FR','RL','RR')
                        for joint in ('hip','thigh','calf'))
