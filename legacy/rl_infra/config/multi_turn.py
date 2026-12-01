"""Isolated configuration contract for the original OhMyAMP training implementation."""

from dataclasses import dataclass, field
from typing import Any, Dict
import hashlib
import json
import math
from pathlib import Path

from omegaconf import MISSING

from rl_infra.config.schema import Train, Machine, Collection
from rl_infra.config.experiment import ComposedExperiment, ConfigurationError, check


@dataclass
class MultiTurnExperiment:
    schema_version: str = MISSING
    name: str = MISSING
    runtime: str = MISSING
    runtime_versions: Dict[str, str] = field(default_factory=dict)
    # Manager/PPO dictionaries follow upstream configuration names and reject unknown constructor fields.
    robot: Dict[str, Any] = field(default_factory=dict)
    task: Dict[str, Any] = field(default_factory=dict)
    sim: Dict[str, Any] = field(default_factory=dict)
    motion: Dict[str, Any] = field(default_factory=dict)
    observation: Dict[str, Any] = field(default_factory=dict)
    reward: Dict[str, Any] = field(default_factory=dict)
    randomization: Dict[str, Any] = field(default_factory=dict)
    network: Dict[str, Any] = field(default_factory=dict)
    amp: Dict[str, Any] = field(default_factory=dict)
    algorithm: Dict[str, Any] = field(default_factory=dict)
    train: Train = field(default_factory=Train)
    machine: Machine = field(default_factory=Machine)
    collection: Collection = field(default_factory=Collection)


def validate(c):
    check(c.runtime == 'ohmyamp', 'runtime', 'unsupported runtime')
    check(
        bool(c.name.strip()) and all(x not in c.name for x in ('/', '\\')),
        'name',
        'expected directory name',
    )
    check(
        not c.collection.enabled,
        'collection.enabled',
        'native collection is unavailable for the OhMyAMP backend',
    )
    for path, value in [
        ('sim.dt', c.sim.dt),
        ('task.episode_length_s', c.task.episode_length_s),
        ('algorithm.learning_rate', c.algorithm.learning_rate),
    ]:
        check(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value > 0,
            path,
            'expected positive finite number',
        )
    for path, value in [
        ('sim.decimation', c.sim.decimation),
        ('train.num_envs', c.train.num_envs),
        ('train.steps_per_env', c.train.steps_per_env),
        ('train.iterations', c.train.iterations),
        ('train.save_interval', c.train.save_interval),
        ('train.keep_last_checkpoints', c.train.keep_last_checkpoints),
        ('algorithm.num_mini_batches', c.algorithm.num_mini_batches),
        ('algorithm.num_learning_epochs', c.algorithm.num_learning_epochs),
        ('algorithm.disc_epochs', c.algorithm.disc_epochs),
        ('algorithm.disc_batch_size', c.algorithm.disc_batch_size),
        ('algorithm.disc_replay_capacity', c.algorithm.disc_replay_capacity),
        ('amp.num_disc_obs_steps', c.amp.num_disc_obs_steps),
    ]:
        check(type(value) is int and value > 0, path, 'expected positive integer')
    check(
        type(c.amp.action_delay_steps) is int and c.amp.action_delay_steps >= 0,
        'amp.action_delay_steps',
        'expected nonnegative integer',
    )
    check(
        c.train.iteration_mode in ('total', 'additional'),
        'train.iteration_mode',
        'unsupported mode',
    )
    check(
        c.train.resume_mode in ('none', 'full'),
        'train.resume_mode',
        'use none or full for source checkpoints',
    )
    check(
        (c.train.checkpoint is None) == (c.train.resume_mode == 'none'),
        'train.checkpoint',
        'required only for full resume',
    )
    check(
        not any(c.train[key] for key in c.train if key.startswith('finetune_')),
        'train.finetune',
        'native finetune flags do not apply to source checkpoints',
    )
    samples = c.train.num_envs * c.train.steps_per_env
    check(
        samples % c.algorithm.num_mini_batches == 0,
        'algorithm.num_mini_batches',
        'must evenly partition rollout',
    )
    weights = list(c.motion.sampling_weights)
    check(
        bool(weights)
        and all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in weights),
        'motion.sampling_weights',
        'expected positive finite weights',
    )
    command = c.task.command
    check(
        type(command.curriculum) is bool
        and 0 < command.curriculum_start_frac <= 1
        and type(command.curriculum_resets) is int
        and command.curriculum_resets > 0,
        'task.command.curriculum',
        'invalid reset-count curriculum',
    )
    check(
        0 <= command.success_still_frac <= 1
        and command.success_hold_steps > 0
        and command.settle_steps > 0,
        'task.command',
        'invalid success window',
    )
    check(
        c.algorithm.class_name == 'rl_infra.learning.algorithm.multi_turn:AMPPPO',
        'algorithm.class_name',
        'use the isolated source AMP algorithm',
    )


class MultiTurnComposedExperiment(ComposedExperiment):
    def paths(self):
        from rl_infra.config.experiment import project_path
        paths=super().paths()
        paths['sim.robot.models.isaaclab.asset_manifest']=str(project_path(self.root,self.config.robot.asset_manifest))
        return paths

    def resources(self, strict=False):
        import numpy as np
        from rl_infra.environment.robot.robot_asset import resolve_asset, contained

        issues = []
        paths = self.paths()
        try:
            asset_path = Path(paths['sim.robot.models.isaaclab.asset_manifest'])
            asset = resolve_asset(asset_path)
            bundle = Path(paths['motion.bundle'])
            manifest = json.loads((bundle / 'motion_manifest.json').read_text())
            check(
                manifest['format'] == 'ohmyamp-raw-state-v1',
                'motion.format',
                'expected baked original raw states',
            )
            check(
                hashlib.sha256((bundle / 'motion.npz').read_bytes()).hexdigest()
                == manifest['sha256'],
                'motion.sha256',
                'checksum mismatch',
            )
            check(
                hashlib.sha256(
                    contained(asset_path.parent, asset['entrypoint']).read_bytes()
                ).hexdigest()
                == manifest['urdf_sha256'],
                'sim.robot.models.isaaclab.asset_manifest',
                'reference FK requires the original URDF',
            )
            check(
                math.isclose(
                    manifest['fps'] * self.config.sim.dt * self.config.sim.decimation,
                    1.0,
                    rel_tol=1e-9,
                ),
                'sim.dt',
                'source demos require one reference frame per control step',
            )
            weights = self.config.motion.sampling_weights
            check(
                len(weights) == len(manifest['clips']),
                'motion.sampling_weights',
                'one weight per clip required',
            )
            with np.load(bundle / 'motion.npz', allow_pickle=False) as data:
                check(
                    set(data['joint_names'].tolist()) == set(asset['joints']),
                    'motion.joint_names',
                    'asset mismatch',
                )
                for i, count in enumerate(manifest['frames']):
                    raw = data[f'clip_{i}']
                    check(
                        raw.shape == (count, 49)
                        and count >= 2
                        and raw.dtype == np.float32
                        and bool(np.isfinite(raw).all()),
                        f'motion.clip_{i}',
                        'invalid raw state array',
                    )
            if paths['train.checkpoint']:
                check(Path(paths['train.checkpoint']).is_file(), 'train.checkpoint', 'file missing')
        except (OSError, ValueError, KeyError, TypeError) as exc:
            issues.append(str(exc))
        if strict and issues:
            raise ConfigurationError('; '.join(issues))
        return {
            'issues': issues,
            'training_ready': False,
            'note': 'Original AMP resources verified; GPU rollout and long-run convergence require separate validation.',
        }
