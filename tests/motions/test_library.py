"""多轨迹库：联合帧空间、逐轨迹身份/哈希、跨轨迹一致性校验。

测试只用入库的资产（`git ls-files`），保证在干净 checkout 上也能跑。
"""
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import torch

from rl_infra.config.runtime import ConfigurationError, compose_experiment
from rl_infra.motions.library import MotionLibrary
from rl_infra.motions.validation import inspect_motion

ROOT = Path(__file__).resolve().parents[2]
A = ROOT/'assets/motions/side_step_keyframe'
B = ROOT/'assets/motions/side_step_keyframe/wbto_kuabu_trial'
OTHER_INTERFACE = ROOT/'assets/motions/kaihe0915'
DANCE = [ROOT/'assets/motions/dance'/name for name in ('dance_a1_bounce', 'dance_b1_trot', 'dance_c2_wave')]


def motion_config():
    return NS(loop_mode='manifest', loop_stationary_s=0.0, extend_mode='none',
              extend_duration_s=0.0, extend_harmonics=12, extend_keep_travel=True)


def inspected(paths):
    return [(Path(path).name, inspect_motion(path)) for path in paths]


class MotionLibraryTests(unittest.TestCase):
    def library(self, paths):
        return MotionLibrary.from_motions(inspected(paths), motion_config())

    def test_joint_frame_space_matches_clip_lengths(self):
        library = self.library([A, B])
        counts = [clip.frame_count for clip in library.clips]
        self.assertEqual(library.layout(), counts)
        self.assertEqual(library.frame_count, sum(counts))
        self.assertEqual(library.clip_starts.tolist(), [0, counts[0]])

    def test_locate_switches_clip_exactly_at_the_boundary(self):
        library = self.library([A, B])
        first, second = (int(count) for count in library.frame_counts)
        frames = torch.tensor([0, first-1, first, first+1, library.frame_count-1])
        clip_ids, local = library.locate(frames)
        self.assertEqual(clip_ids.tolist(), [0, 0, 1, 1, 1])
        self.assertEqual(local.tolist(), [0, first-1, 0, 1, second-1])

    def test_dance_family_forms_one_library(self):
        library = self.library(DANCE)
        self.assertEqual(len(library.clips), len(DANCE))
        self.assertEqual(library.frame_count, sum(clip.frame_count for clip in library.clips))
        self.assertEqual(len(set(library.identities)), len(DANCE))

    def test_single_clip_keeps_the_legacy_contract_shape(self):
        # 单条轨迹时契约哈希保持旧的扁平形状（键=文件名），旧检查点的契约因此不变；
        # 库级 arrays/manifest 视图也就是那条轨迹的，调用方无需改。
        library = self.library([A])
        self.assertEqual(sorted(library.hashes), ['motion.npz', 'motion_manifest.json'])
        self.assertEqual(library.manifest['motion_id'], inspect_motion(A).manifest['motion_id'])
        self.assertEqual(len(library.arrays['timestamps']), library.clips[0].frame_count)

    def test_multi_clip_hashes_are_keyed_by_clip_identity(self):
        library = self.library([A, B])
        self.assertEqual(list(library.hashes), library.identities)
        self.assertEqual(len(library.hashes), 2)
        self.assertEqual(len(set(library.identities)), 2)
        for payload in library.hashes.values():
            self.assertIn('motion.npz', payload)

    def test_metadata_tracks_each_clip(self):
        library = self.library([A, B])
        metadata = library.metadata('cpu')
        self.assertEqual(metadata['frame_counts'].tolist(), library.layout())
        self.assertEqual(metadata['clip_starts'].tolist(), library.clip_starts.tolist())
        # 每条轨迹保留自己的循环语义：闭合与否取自各自 manifest，不搞"库级统一"。
        self.assertEqual(metadata['periodic'].tolist(),
                         [clip.periodic for clip in library.clips])
        for index, clip in enumerate(library.clips):
            self.assertAlmostEqual(float(metadata['period_s'][index]), clip.period_s, places=5)

    def test_rejects_clips_that_disagree_on_the_interface(self):
        # 不同关节顺序的轨迹必须在建库时就报错，而不是等到训练里参考采样错位。
        with self.assertRaisesRegex(ValueError, 'disagree on joint_names'):
            self.library([A, OTHER_INTERFACE])

    def test_empty_library_is_rejected(self):
        with self.assertRaises(ValueError):
            MotionLibrary([])


class MotionBundlesConfigTests(unittest.TestCase):
    def test_clip_order_is_bundle_then_bundles(self):
        experiment = compose_experiment(ROOT, [
            'motion.bundle=assets/motions/one',
            'motion.bundles=[assets/motions/two,assets/motions/three]'])
        clips = [Path(path).name for path in experiment.paths()['motion.clips']]
        self.assertEqual(clips, ['one', 'two', 'three'])

    def test_single_bundle_keeps_one_clip(self):
        experiment = compose_experiment(ROOT, ['motion.bundle=assets/motions/one'])
        self.assertEqual([Path(path).name for path in experiment.paths()['motion.clips']], ['one'])

    def test_duplicate_directories_are_rejected(self):
        for overrides in (['motion.bundles=[assets/motions/one,assets/motions/one]'],
                          ['motion.bundle=assets/motions/one',
                           'motion.bundles=[assets/motions/one]']):
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(ConfigurationError, 'duplicate trajectory directories'):
                    compose_experiment(ROOT, overrides)

    def test_empty_entry_is_rejected(self):
        with self.assertRaisesRegex(ConfigurationError, 'non-empty'):
            compose_experiment(ROOT, ['motion.bundles=[""]'])

    def test_chain_defaults_to_none(self):
        experiment = compose_experiment(ROOT, ['motion.bundle=assets/motions/one'])
        self.assertEqual(experiment.config.motion.chain, 'none')

    def test_chain_accepts_sequential_with_per_clip_loops(self):
        experiment = compose_experiment(ROOT, ['motion.bundle=assets/motions/one',
                                              'motion.loop_mode=manifest',
                                              'motion.chain=sequential'])
        self.assertEqual(experiment.config.motion.chain, 'sequential')

    def test_chain_rejects_incoherent_configurations(self):
        # 未知取值；接续 + 末帧即结束（语义冲突）；接续 + 仍要求闭合轨迹（永远到不了末尾）；
        # 接续 + AMP（逐 env 参考坐标系会让判别器靠帧偏移分辨策略/专家）。
        for overrides in (['motion.chain=bogus'],
                          ['motion.chain=sequential', 'motion.loop_mode=manifest',
                           'task.terminate_at_motion_end=true'],
                          ['motion.chain=sequential'],
                          ['experiment=amp', 'motion.chain=sequential', 'motion.loop_mode=manifest']):
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(ConfigurationError, 'motion.chain|task.terminate|motion.loop_mode'):
                    compose_experiment(ROOT, overrides)


if __name__ == '__main__':
    unittest.main()
