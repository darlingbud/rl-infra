"""Run a reproducible Mimic task-interface integration check on project assets.

Robot observations in this check are synthesized from reference trajectories.
This validates the public task/episode/reporting seams, not a physics backend.
"""

import argparse
import importlib.util
import json
import math
import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from ray.rllib.utils.metrics.metrics_logger import MetricsLogger
from ray.tune.utils import flatten_dict
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter

from rl_infra.metrics.task_diagnostics import (
    aggregate_task_metric_batch,
    log_metric_sums,
    tensorboard_scalar_metrics,
)
from rl_infra.motion import MotionLibrary
from rl_infra.task import (
    MimicEpisode,
    MimicTask,
    MimicTaskConfig,
    MimicTaskInputs,
    ReferenceState,
    RobotState,
)

PROJECT = Path(__file__).resolve().parents[1]
TASK_CONFIG_PATH = PROJECT / "configs/task/mimic.yaml"
ROBOT_URDF_PATH = PROJECT / "assets/robots/go2/isaaclab/urdf/go2_description.urdf"
MOTION_PATHS = (
    PROJECT / "assets/motions/go2/dstudio_squat_depths/motion.npz",
    PROJECT / "assets/motions/go2/dstudio_ballet_steps/motion.npz",
)


def _model_names() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Read policy joints and links from the checked-in Go2 URDF model."""
    root = ET.parse(ROBOT_URDF_PATH).getroot()
    joints = tuple(
        joint.attrib["name"]
        for joint in root.findall("joint")
        if joint.attrib.get("type") != "fixed"
    )
    links = tuple(link.attrib["name"] for link in root.findall("link"))
    return joints, links


def _reference_batch(
    motions: MotionLibrary,
    trajectory_indices: torch.Tensor,
    frame_indices: torch.Tensor,
    device: torch.device,
) -> tuple[ReferenceState, list[int]]:
    """Gather physical reference fields from named project NPZ assets."""
    trajectory_ids = trajectory_indices.detach().cpu().tolist()
    frames = frame_indices.detach().cpu().tolist()
    states = [
        motions[trajectory_id].reference_at(frame)
        for trajectory_id, frame in zip(trajectory_ids, frames, strict=True)
    ]
    root_indices = [state.root_body_index for state in states]

    def tensor(field: str) -> torch.Tensor:
        return torch.as_tensor(
            np.stack([getattr(state, field) for state in states]),
            dtype=torch.float32,
            device=device,
        )

    cache = {}
    original_tensor = tensor

    def tensor(field: str) -> torch.Tensor:
        if field not in cache:
            cache[field] = original_tensor(field)
        return cache[field]

    return (
        ReferenceState(
            base_pos_w=torch.stack(
                [
                    tensor("body_pos_w")[row, root_index]
                    for row, root_index in enumerate(root_indices)
                ]
            ),
            base_quat_w=torch.stack(
                [
                    tensor("body_quat_w")[row, root_index]
                    for row, root_index in enumerate(root_indices)
                ]
            ),
            base_lin_vel_w=torch.stack(
                [
                    tensor("body_lin_vel_w")[row, root_index]
                    for row, root_index in enumerate(root_indices)
                ]
            ),
            base_ang_vel_w=torch.stack(
                [
                    tensor("body_ang_vel_w")[row, root_index]
                    for row, root_index in enumerate(root_indices)
                ]
            ),
            joint_pos=tensor("joint_pos"),
            joint_vel=tensor("joint_vel"),
            keybody_pos_w=torch.stack(
                [
                    torch.cat(
                        (
                            tensor("body_pos_w")[row, :root_index],
                            tensor("body_pos_w")[row, root_index + 1 :],
                        ),
                        dim=0,
                    )
                    for row, root_index in enumerate(root_indices)
                ]
            ),
        ),
        root_indices,
    )


def _synthetic_robot_state(
    reference: ReferenceState,
    *,
    fail_rows: tuple[int, ...],
) -> RobotState:
    """Create explicitly synthetic interface data; this is not robot telemetry."""
    batch_size = reference.joint_pos.shape[0]
    keybody_count = reference.keybody_pos_w.shape[1]
    contact = torch.zeros(
        (batch_size, 1, 3),
        dtype=reference.joint_pos.dtype,
        device=reference.joint_pos.device,
    )
    if fail_rows:
        contact[list(fail_rows), 0, 2] = 2.0
    return RobotState(
        base_pos_w=reference.base_pos_w.clone(),
        base_quat_w=reference.base_quat_w.clone(),
        base_lin_vel_w=reference.base_lin_vel_w.clone(),
        base_ang_vel_w=reference.base_ang_vel_w.clone(),
        joint_pos=reference.joint_pos.clone()
        + torch.nn.functional.pad(
            torch.full(
                (batch_size, 1),
                0.03,
                dtype=reference.joint_pos.dtype,
                device=reference.joint_pos.device,
            ),
            (0, reference.joint_pos.shape[-1] - 1),
        ),
        joint_vel=reference.joint_vel.clone(),
        keybody_pos_w=reference.keybody_pos_w.clone(),
        keybody_lin_vel_w=torch.zeros(
            (batch_size, keybody_count, 3),
            dtype=reference.joint_pos.dtype,
            device=reference.joint_pos.device,
        ),
        foot_contact_force_w=torch.zeros(
            (batch_size, keybody_count, 3),
            dtype=reference.joint_pos.dtype,
            device=reference.joint_pos.device,
        ),
        base_contact_force_w=contact,
    )


def _metric_details(
    result: dict[str, object], name: str, source: str = "synthetic"
) -> dict[str, float]:
    """Extract one additive RLlib metric record from a reduced result."""
    value = result["mimic_task_metrics"][source]
    for part in name.split("/"):
        value = value[part]
    return {key: float(item) for key, item in value.items()}


def run_validation() -> dict[str, object]:
    """Execute assertions across config, assets, episode, task and RLlib metrics."""
    config = OmegaConf.load(TASK_CONFIG_PATH)
    config.motion.paths = [str(path) for path in MOTION_PATHS]
    configured_max_episode_seconds = float(config.task.max_episode_seconds)
    # Keep a short, deterministic task-interface run; the checked-in default is 10s.
    config.task.max_episode_seconds = 0.06

    joint_names, model_links = _model_names()
    with np.load(MOTION_PATHS[0], allow_pickle=False) as archive:
        model_body_names = tuple(str(name) for name in archive["body_names"])
        asset_joint_names = tuple(str(name) for name in archive["joint_names"])
    assert set(model_body_names) <= set(model_links)
    assert set(joint_names) == set(asset_joint_names)
    motions = MotionLibrary.from_paths(
        config.motion.paths,
        joint_names,
        model_body_names,
        root_body_name="base",
    )
    task_config = MimicTaskConfig.from_mapping(config.baseline)
    task = MimicTask(task_config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sampling = config.motion.sampling
    runner = MimicEpisode(
        motions,
        mode=sampling.mode,
        bin_frames=int(sampling.bin_frames),
        ema_alpha=float(sampling.ema_alpha),
        base_temperature=float(sampling.base_temperature),
        uniform_mix=float(sampling.uniform_mix),
        future_frames=2,
        max_episode_seconds=float(config.task.max_episode_seconds),
        num_slots=2,
        seed=20261201,
        device=device,
    )

    reset = runner.reset([0, 1])
    start_trajectories = reset.trajectory_index.clone()
    start_frames = reset.start_frame.clone()
    start_buckets = reset.bucket_index.clone()
    # Ensure each episode can execute the full three-step time budget.
    for slot in (0, 1):
        for _ in range(100):
            trajectory_id = int(start_trajectories[slot].item())
            remaining = (
                motions[trajectory_id].frame_count - 1 - int(start_frames[slot].item())
            )
            if remaining >= runner.max_episode_steps:
                break
            replacement = runner.reset([slot])
            start_trajectories[slot] = replacement.trajectory_index[0]
            start_frames[slot] = replacement.start_frame[0]
            start_buckets[slot] = replacement.bucket_index[0]
        else:
            raise AssertionError("could not sample enough remaining frames")

    transition_values: dict[str, list[torch.Tensor]] = {}
    task_similarities: dict[int, list[float]] = {0: [], 1: []}
    ending_durations = []
    end_reason_records = []
    observed_shape: dict[str, dict[str, object]] = {}
    first_ended_difficulty = None

    for step in (1, 2, 3):
        slots = [0, 1] if step == 1 else [1]
        selected = torch.tensor(slots, dtype=torch.long, device=device)
        frames = start_frames[selected] + step
        reference, _ = _reference_batch(
            motions, start_trajectories[selected], frames, device
        )
        fail_rows = (slots.index(0),) if step == 1 else ()
        robot = _synthetic_robot_state(reference, fail_rows=fail_rows)
        action_shape = tuple(robot.joint_pos.shape)
        zeros = torch.zeros(action_shape, dtype=torch.float32, device=device)
        task_inputs = MimicTaskInputs(
            raw_action=zeros,
            previous_raw_action=zeros,
            joint_acceleration=zeros,
            nominal_pd_demand=zeros,
            rated_effort=torch.full_like(zeros, 100.0),
            joint_position_lower=torch.full((zeros.shape[-1],), -10.0, device=device),
            joint_position_upper=torch.full((zeros.shape[-1],), 10.0, device=device),
        )
        result = task.evaluate(robot, reference, task_inputs)
        if step == 1:
            assert result.failures["base_contact"].tolist() == [True, False]
            assert result.terminated.tolist() == [True, False]
            assert result.contributions["survival"][0].item() == 0.0
            observed_shape = {
                name: {
                    "shape": list(value.shape),
                    "dtype": str(value.dtype),
                    "device": str(value.device),
                }
                for name, value in {
                    "reference.joint_pos": reference.joint_pos,
                    "reference.keybody_pos_w": reference.keybody_pos_w,
                    "robot.joint_pos": robot.joint_pos,
                    "robot.base_contact_force_w": robot.base_contact_force_w,
                    "task.reward": result.reward,
                    "task.tracking_similarity": result.tracking_similarity,
                    "task.failure.base_contact": result.failures["base_contact"],
                    "task.diagnostic.tracking_total": result.diagnostics[
                        "tracking/total/completion"
                    ],
                }.items()
            }

        runner_outcome = runner.advance(
            slots,
            actions=torch.full(
                action_shape, float(step), dtype=torch.float32, device=device
            ),
            rewards=result.reward,
            tracking_similarities=result.tracking_similarity,
            failure_reasons=result.failures,
            robot_observations=[
                {
                    "source": "synthetic_reference_playback",
                    "slot": slot,
                    "step": step,
                }
                for slot in slots
            ],
        )
        for row, slot in enumerate(slots):
            final = runner_outcome.final_robot_observations[row]
            if runner_outcome.done[row].item():
                assert final == {
                    "source": "synthetic_reference_playback",
                    "slot": slot,
                    "step": step,
                }
            else:
                assert final is None
        torch.testing.assert_close(
            runner_outcome.reference.joint_pos, reference.joint_pos
        )
        for row, slot in enumerate(slots):
            task_similarities[slot].append(
                float(result.tracking_similarity[row].item())
            )
        for name, value in result.diagnostics.items():
            transition_values.setdefault(name, []).append(value)
        transition_values.setdefault("reward/total", []).append(result.reward)
        for row, slot in enumerate(slots):
            if runner_outcome.done[row].item():
                ending_durations.append(float(runner.memory.steps[slot].item()) / 50)
                end_reason_records.append(
                    {
                        **{
                            name: bool(mask[row].item())
                            for name, mask in runner_outcome.failure_reasons.items()
                        },
                        "timeout": bool(runner_outcome.truncated[row].item()),
                        "completed": bool(runner_outcome.completed[row].item()),
                    }
                )

        if step == 1:
            assert runner_outcome.terminated.tolist() == [True, False]
            assert runner_outcome.final_robot_observations[0]["source"] == (
                "synthetic_reference_playback"
            )
            before_reset = runner.memory
            first_ended_difficulty = runner.sampler.difficulties.clone()
            runner.reset([0])
            after_reset = runner.memory
            assert after_reset.steps.tolist() == [0, 1]
            assert after_reset.previous_reward[0].item() == 0.0
            assert after_reset.reward_sum[0].item() == 0.0
            assert torch.count_nonzero(after_reset.previous_action[0]).item() == 0
            assert after_reset.steps[1].item() == before_reset.steps[1].item()
            torch.testing.assert_close(
                after_reset.previous_action[1], before_reset.previous_action[1]
            )
            torch.testing.assert_close(
                after_reset.reward_sum[1], before_reset.reward_sum[1]
            )
        elif step == 3:
            assert runner_outcome.terminated.tolist() == [False]
            assert runner_outcome.truncated.tolist() == [True]
            assert runner_outcome.should_bootstrap.tolist() == [True]
            assert runner_outcome.final_robot_observations[0]["source"] == (
                "synthetic_reference_playback"
            )

    assert first_ended_difficulty is not None
    available_steps = min(
        motions[int(start_trajectories[1].item())].frame_count
        - 1
        - int(start_frames[1].item()),
        runner.max_episode_steps,
    )
    assert available_steps == 3
    full_duration_score = sum(task_similarities[1]) / available_steps
    bucket = int(start_buckets[1].item())
    expected_difficulty = (1 - float(sampling.ema_alpha)) * first_ended_difficulty[
        bucket
    ].item() + float(sampling.ema_alpha) * (1 - full_duration_score)
    torch.testing.assert_close(
        runner.sampler.difficulties[bucket],
        torch.tensor(expected_difficulty, dtype=torch.float64, device=device),
        rtol=1e-5,
        atol=1e-10,
    )

    # Probe the exact final reference frame with a timeout on the same step.
    overlap_runner = MimicEpisode(
        motions,
        mode=sampling.mode,
        bin_frames=int(sampling.bin_frames),
        ema_alpha=float(sampling.ema_alpha),
        base_temperature=float(sampling.base_temperature),
        uniform_mix=float(sampling.uniform_mix),
        future_frames=3,
        max_episode_seconds=0.02,
        num_slots=8192,
        seed=71,
        device=device,
    )
    overlap_reset = overlap_runner.reset(range(overlap_runner.num_slots))
    frame_counts = torch.tensor(
        [motion.frame_count for motion in motions], dtype=torch.long, device=device
    )
    last_start = frame_counts[overlap_reset.trajectory_index] - 2
    candidates = (overlap_reset.start_frame == last_start).nonzero().flatten()
    assert candidates.numel() > 0, "could not sample a final-frame start"
    overlap_slot = int(candidates[0].item())
    overlap_trajectory = int(overlap_reset.trajectory_index[overlap_slot].item())
    last_index = motions[overlap_trajectory].frame_count - 1
    overlap_outcome = overlap_runner.advance(
        [overlap_slot],
        robot_observations=[
            {
                "source": "synthetic_reference_playback",
                "slot": overlap_slot,
                "step": 1,
            }
        ],
    )
    assert overlap_outcome.terminated.tolist() == [True]
    assert overlap_outcome.truncated.tolist() == [True]
    assert overlap_outcome.completed.tolist() == [True]
    assert overlap_outcome.should_bootstrap.tolist() == [False]
    assert overlap_outcome.frame_index.tolist() == [last_index]
    assert overlap_outcome.future_reference.frame_index.tolist() == [
        [last_index, last_index, last_index]
    ]
    assert overlap_outcome.final_robot_observations[0]["source"] == (
        "synthetic_reference_playback"
    )

    transition_metrics = {
        name: torch.cat(values) for name, values in transition_values.items()
    }
    # One explicit padded row proves the terminal transitions are kept and padding
    # is excluded by the batch reduction mask.
    transition_metrics = {
        name: torch.cat((value, torch.tensor([999.0], device=device)))
        for name, value in transition_metrics.items()
    }
    valid_transitions = torch.tensor(
        [True, True, True, True, False], dtype=torch.bool, device=device
    )
    end_reason_masks = {
        name: torch.tensor(
            [record[name] for record in end_reason_records], device=device
        )
        for name in end_reason_records[0]
    }
    totals = aggregate_task_metric_batch(
        transition_metrics,
        valid_transitions,
        episode_durations_s=torch.tensor(ending_durations, device=device),
        ended_episodes=torch.tensor([True, True], device=device),
        end_reasons=end_reason_masks,
        sampling_categories={
            "trajectory": (start_trajectories, len(motions)),
            "bucket": (start_buckets, runner.sampler.bucket_count),
        },
    )
    logger = MetricsLogger()
    log_metric_sums(logger, totals, source="synthetic")
    nested_metrics = logger.reduce(compile=True)
    flattened_metrics = flatten_dict({"env_runners": nested_metrics}, delimiter="/")
    tensorboard_metrics = tensorboard_scalar_metrics(
        flattened_metrics, ["env_runners/mimic_task_metrics/synthetic/*"]
    )
    for name in transition_values:
        assert f"env_runners/mimic_task_metrics/synthetic/{name}" in tensorboard_metrics
    completion = _metric_details(nested_metrics, "tracking/total/completion")
    assert completion["count"] == 4.0
    expected_completion = float(
        torch.cat(transition_values["tracking/total/completion"]).sum().item() / 4
    )
    assert math.isclose(
        completion["sum"],
        sum(
            float(values.sum().item())
            for values in transition_values["tracking/total/completion"]
        ),
        rel_tol=1e-6,
    )
    assert (
        tensorboard_metrics[
            "env_runners/mimic_task_metrics/synthetic/tracking/total/completion"
        ]
        == expected_completion
    )

    with tempfile.TemporaryDirectory(prefix="mimic-integration-") as log_dir:
        writer = SummaryWriter(log_dir=log_dir)
        try:
            for name, value in tensorboard_metrics.items():
                writer.add_scalar(name, value, global_step=1)
            writer.flush()
        finally:
            writer.close()
        events = EventAccumulator(log_dir)
        events.Reload()
        event = events.Scalars(
            "env_runners/mimic_task_metrics/synthetic/tracking/total/completion"
        )
        assert len(event) == 1
        assert event[0].value == expected_completion

    shape_report = dict(observed_shape)
    shape_report["diagnostic.batch_sum"] = {
        "shape": list(totals.sums["tracking/total/completion"].shape),
        "dtype": str(totals.sums["tracking/total/completion"].dtype),
        "device": str(totals.sums["tracking/total/completion"].device),
    }
    shape_report["diagnostic.batch_count"] = {
        "shape": list(totals.counts["tracking/total/completion"].shape),
        "dtype": str(totals.counts["tracking/total/completion"].dtype),
        "device": str(totals.counts["tracking/total/completion"].device),
    }

    return {
        "task_interface_validation": "passed",
        "robot_state_source": "synthetic_reference_playback",
        "real_backend_validation": "not_accepted",
        "real_backend_blocker": (
            "No MimicEnv or backend state/action adapter is implemented; "
            "reference-derived values do not constitute robot observations."
        ),
        "project_assets": {
            "urdf": str(ROBOT_URDF_PATH.relative_to(PROJECT)),
            "motion_npz": [
                {
                    "path": str(path.relative_to(PROJECT)),
                    "frames": motions[index].frame_count,
                    "joints": len(motions[index].joint_names),
                    "bodies": len(motions[index].body_names),
                    "joint_names": list(motions[index].joint_names),
                    "body_names": list(motions[index].body_names),
                }
                for index, path in enumerate(MOTION_PATHS)
            ],
            "model_joint_count": len(joint_names),
            "model_link_count": len(model_links),
            "root_body_name": "base",
        },
        "configuration": {
            "task_config": str(TASK_CONFIG_PATH.relative_to(PROJECT)),
            "motion_path_count": len(config.motion.paths),
            "sampling": OmegaConf.to_container(config.motion.sampling),
            "checked_in_max_episode_seconds": configured_max_episode_seconds,
            "validation_override_max_episode_seconds": float(
                config.task.max_episode_seconds
            ),
        },
        "device": str(device),
        "shapes_dtypes_devices": shape_report,
        "counts": {
            "task_transitions_including_terminal": 4,
            "padded_rows_excluded": 1,
            "ended_episodes": 2,
            "final_frame_timeout_overlap": 1,
            "sampled_starts": 2,
            "overlap_candidate_slots": int(candidates.numel()),
        },
        "episode_feedback": {
            "full_duration_steps": available_steps,
            "full_duration_score": full_duration_score,
            "bucket_index": bucket,
            "bucket_difficulty_after": float(
                runner.sampler.difficulties[bucket].item()
            ),
            "early_failure_executed_steps": len(task_similarities[0]),
            "early_failure_similarity_sum": sum(task_similarities[0]),
            "overlap_trajectory_index": overlap_trajectory,
            "overlap_final_frame_index": last_index,
            "overlap_terminated": True,
            "overlap_truncated": True,
            "overlap_should_bootstrap": False,
        },
        "rllib_metrics": {
            "synthetic": {
                "tracking_completion": completion,
                "failure_free": _metric_details(nested_metrics, "task/failure_free"),
                "episode_duration_seconds": _metric_details(
                    nested_metrics, "episode/duration_seconds"
                ),
                "sampling_fractions": {
                    name: value
                    for name, value in tensorboard_metrics.items()
                    if "/sampling/" in name and value > 0
                },
            },
            "tensorboard_scalar_count": len(tensorboard_metrics),
            "tensorboard_event_count": len(event),
        },
        "checks": {
            "full_duration_rsi_feedback": True,
            "final_frame_timeout_overlap": True,
            "slot_local_reset": True,
            "task_failure_and_reward": True,
            "rllib_metrics_logger_and_tensorboard": True,
            "terminal_transition_included_padding_excluded": True,
        },
        "isaaclab": {
            "packages": {
                name: (
                    importlib.util.find_spec(name).origin
                    if importlib.util.find_spec(name)
                    else None
                )
                for name in ("isaaclab", "isaacsim", "omni")
            },
            "isaaclab_path": os.environ.get("ISAACLAB_PATH"),
            "isaac_sim_path": os.environ.get("ISAAC_SIM_PATH"),
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_count": torch.cuda.device_count(),
            "mimic_environment": "not_found",
            "real_short_interaction": "not_run",
            "reason": "No project MimicEnv/backend integration exists.",
        },
        "data_movement": {
            "asset_load": "NPZ arrays loaded on CPU; episode copies reference tensors to selected device.",
            "synthetic_state": "Reference-derived tensors cloned/adjusted on selected device.",
            "diagnostic_reduce": "Per-transition values reduced as device tensors.",
            "host_reporting": "Sums/counts packed then copied to CPU together for RLlib scalar logging.",
            "caveat": (
                "Public episode calls default to full synchronous range, uniqueness, "
                "active-slot and numeric-value validation so invalid inputs raise "
                "recoverable ValueError/IndexError. Explicit validate_inputs=False is "
                "a trusted-input fast path that skips those numeric/slot predicates "
                "while retaining metadata checks. The legacy Python-Sequence "
                "final-observation path and public ReferenceMotion.read range checks "
                "may synchronize; episode queries use documented trusted batch "
                "interfaces. Tensor final observations are cloned as snapshots. "
                "No zero-copy claim is made."
            ),
        },
    }


def main() -> None:
    """Run the standalone check and emit a machine-readable validation report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="emit JSON only")
    args = parser.parse_args()
    report = run_validation()
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print("# Mimic Task Interface Integration")
        print()
        print("```json")
        print(json.dumps(report, indent=2, sort_keys=True))
        print("```")


if __name__ == "__main__":
    main()
