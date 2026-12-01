import os
import pytest
from types import SimpleNamespace
from rl_infra.config.experiment import compose_experiment


@pytest.mark.skipif(os.environ.get("TRACKING_GPU_TESTS") != "1", reason="bounded CUDA Warp integration")
def test_public_warp_run_records_scalars(tmp_path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from rl_infra.learning.preflight import preflight
    from rl_infra.learning.runtime.go2.mujoco_warp_runner import train
    e = compose_experiment(overrides=[
        'experiment=supermimic_go2_ballet_odometry', 'train.num_envs=2',
        'train.steps_per_env=8', 'train.iterations=1',
        'algorithm.model.warmup_steps=2', 'algorithm.model.world_window=2',
        'algorithm.model.world_batch=2', 'algorithm.model.world_batches=1',
        'algorithm.model.imagination_horizon=2', 'algorithm.model.imagination_batch=2',
        'algorithm.model.world_only_updates=0', 'algorithm.model.replay_steps=32',
        'algorithm.odometry.sequence_length=2',
        'machine.runs_dir='+str(tmp_path)])
    train(e, SimpleNamespace(run_name='logging'), preflight(e))
    directory = tmp_path/e.config.name/'logging'/'tensorboard'
    events = EventAccumulator(str(directory)).Reload()
    assert {'Reward/total_per_step', 'Perf/transitions_per_s', 'Episode/completed_count'} <= set(events.Tags()['scalars'])
    assert 'Tracking/physical_tracking_v1/mean_root_position_error_mm' in events.Tags()['scalars']
    completed = events.Scalars('Episode/completed_count')[-1].value
    if completed:
        assert {
            'Termination/failure_episode_fraction',
            'Episode/return_mean',
            'Episode/length_mean_steps',
            'Episode/duration_mean_s',
        } <= set(events.Tags()['scalars'])
    assert {'Reward/total_per_step', 'Reward/zest/joint_position',
            'RewardPercent/joint_position'} <= set(events.Tags()['scalars'])

    assert {'Loss/actor', 'Loss/value', 'WorldModel/loss', 'Odometry/velocity_loss', 'Odometry/velocity_rmse', 'Odometry/schedule_target_predicted_fraction'} <= set(events.Tags()['scalars'])
