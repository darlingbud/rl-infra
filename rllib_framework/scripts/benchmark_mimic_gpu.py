"""Compare current Mimic GPU paths with a pinned committed baseline."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

from rl_infra.motion import MotionLibrary
from rl_infra.motion.trajectory import Trajectory
from rl_infra.task import (
    MimicEpisode,
    MimicTask,
    MimicTaskConfig,
    MimicTaskInputs,
    ReferenceState,
    ResetPerturbation,
    RobotState,
)

PROJECT = Path(__file__).resolve().parents[1]
REPOSITORY = PROJECT.parent


def _committed_module(
    name: str, path: str, ref: str, replacements=()
) -> types.ModuleType:
    source = subprocess.check_output(
        ["git", "show", f"{ref}:{path}"], cwd=REPOSITORY, text=True
    )
    for old, new in replacements:
        if old not in source:
            raise RuntimeError(f"Could not patch committed source import in {path}")
        source = source.replace(old, new)
    module = types.ModuleType(name)
    module.__file__ = f"{ref}:{path}"
    sys.modules[name] = module
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module


def _load_baseline_implementations(ref: str):
    old_reference = _committed_module(
        "benchmark_head_reference",
        "rllib_framework/src/rl_infra/motion/reference.py",
        ref,
    )
    old_episode = _committed_module(
        "benchmark_head_episode",
        "rllib_framework/src/rl_infra/task/mimic_episode.py",
        ref,
        (
            (
                "from rl_infra.motion.reference import ReferenceMotion, ReferenceStateBatch",
                "from benchmark_head_reference import ReferenceMotion, ReferenceStateBatch",
            ),
        ),
    )
    old_task = _committed_module(
        "benchmark_head_task",
        "rllib_framework/src/rl_infra/task/mimic.py",
        ref,
    )
    return old_reference.ReferenceMotion, old_episode.MimicEpisode, old_task.MimicTask


def _motion_library(frame_count: int) -> MotionLibrary:
    joints = 2
    bodies = 1
    joint_values = np.zeros((frame_count, joints), dtype=np.float32)
    body_pos = np.zeros((frame_count, bodies, 3), dtype=np.float32)
    body_quat = np.zeros((frame_count, bodies, 4), dtype=np.float32)
    body_quat[..., 0] = 1.0
    zeros = np.zeros_like(body_pos)
    trajectory = Trajectory(
        path=Path("synthetic-mimic-benchmark"),
        joint_names=("joint-0", "joint-1"),
        body_names=("root",),
        root_body_name="root",
        joint_pos=joint_values,
        joint_vel=joint_values.copy(),
        body_pos_w=body_pos,
        body_quat_w=body_quat,
        body_lin_vel_w=zeros.copy(),
        body_ang_vel_w=zeros.copy(),
        timestamps=np.arange(frame_count, dtype=np.float64) / 50.0,
        contact_names=None,
        contact_state=None,
    )
    return MotionLibrary([trajectory])


def _measure(function, *, warmup: int, repetitions: int, device: torch.device):
    for _ in range(warmup):
        function()
    torch.cuda.synchronize(device)
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    wall_start = time.perf_counter()
    for _ in range(repetitions):
        function()
    end.record()
    torch.cuda.synchronize(device)
    wall_seconds = time.perf_counter() - wall_start
    return {
        "cuda_event_ms_per_call": start.elapsed_time(end) / repetitions,
        "wall_ms_per_call": wall_seconds * 1000 / repetitions,
    }


def _max_task_difference(old_task, new_task, batch: int, device: torch.device):
    config = MimicTaskConfig.baseline()
    old = old_task(config)
    new = MimicTask(config)
    rng = torch.Generator(device=device).manual_seed(7)

    def rand(*shape):
        return torch.randn(*shape, generator=rng, device=device)

    base_pos = rand(batch, 3)
    base_quat = rand(batch, 4)
    base_quat = base_quat / base_quat.norm(dim=-1, keepdim=True)
    joint_pos = rand(batch, 2)
    keybody_pos = rand(batch, 1, 3)
    robot = RobotState(
        base_pos_w=base_pos,
        base_quat_w=base_quat,
        base_lin_vel_w=rand(batch, 3),
        joint_pos=joint_pos,
        keybody_pos_w=keybody_pos,
        base_contact_force_w=rand(batch, 1, 3),
        base_ang_vel_w=rand(batch, 3),
        joint_vel=rand(batch, 2),
    )
    reference = ReferenceState(
        base_pos_w=rand(batch, 3),
        base_quat_w=base_quat.clone(),
        joint_pos=rand(batch, 2),
        keybody_pos_w=rand(batch, 1, 3),
        base_lin_vel_w=rand(batch, 3),
        base_ang_vel_w=rand(batch, 3),
        joint_vel=rand(batch, 2),
    )
    inputs = MimicTaskInputs(
        raw_action=rand(batch, 2),
        previous_raw_action=rand(batch, 2),
        joint_acceleration=rand(batch, 2),
        nominal_pd_demand=rand(batch, 2),
        rated_effort=torch.ones(2, device=device),
        joint_position_lower=torch.full((2,), -1.0, device=device),
        joint_position_upper=torch.full((2,), 1.0, device=device),
    )
    old_result = old.evaluate(robot, reference, inputs)
    new_result = new.evaluate(robot, reference, inputs)
    differences = []
    for field in ("reward", "tracking_similarity"):
        differences.append(
            (getattr(old_result, field) - getattr(new_result, field)).abs().max()
        )
    for field in (
        "tracking_terms",
        "raw_terms",
        "contributions",
        "failures",
        "diagnostics",
    ):
        old_values = getattr(old_result, field)
        new_values = getattr(new_result, field)
        if old_values.keys() != new_values.keys():
            raise AssertionError(f"MimicTask {field} keys changed")
        for name in old_values:
            if old_values[name].dtype == torch.bool:
                if not torch.equal(old_values[name], new_values[name]):
                    raise AssertionError(f"MimicTask {field}/{name} changed")
            else:
                differences.append((old_values[name] - new_values[name]).abs().max())
    return max(float(value.item()) for value in differences)


def _episode_max_difference(old_episode, new_episode, motions, batch, device):
    old = old_episode(
        motions,
        num_slots=batch,
        device=device,
        future_frames=4,
        max_episode_seconds=1_000_000,
        seed=29,
    )
    new = new_episode(
        motions,
        num_slots=batch,
        device=device,
        future_frames=4,
        max_episode_seconds=1_000_000,
        seed=29,
    )
    slots = torch.arange(batch, device=device)
    old_reset = old.reset(slots)
    new_reset = new.reset(slots)
    differences = []

    def compare_records(left, right):
        for field, left_value in vars(left).items():
            right_value = getattr(right, field)
            if isinstance(left_value, torch.Tensor):
                if left_value.dtype == torch.bool:
                    if not torch.equal(left_value, right_value):
                        raise AssertionError(f"Episode field {field} changed")
                else:
                    differences.append((left_value - right_value).abs().max())

    for field in ("trajectory_index", "start_frame", "bucket_index"):
        compare_records(
            types.SimpleNamespace(**{field: getattr(old_reset, field)}),
            types.SimpleNamespace(**{field: getattr(new_reset, field)}),
        )
    for field in ("reference", "future_reference", "initial_robot_state"):
        compare_records(getattr(old_reset, field), getattr(new_reset, field))

    failure = torch.zeros(batch, dtype=torch.bool, device=device)
    failure[::7] = True
    old_outcome = old.advance(slots, failure_reasons={"probe": failure})
    new_outcome = new.advance(slots, failure_reasons={"probe": failure})
    for field in (
        "trajectory_index",
        "start_frame",
        "frame_index",
        "reference",
        "future_reference",
        "terminated",
        "truncated",
        "completed",
        "final_reference",
    ):
        compare_records(
            types.SimpleNamespace(**{field: getattr(old_outcome, field)}),
            types.SimpleNamespace(**{field: getattr(new_outcome, field)}),
        )
    if not torch.equal(
        old_outcome.failure_reasons["probe"], new_outcome.failure_reasons["probe"]
    ):
        raise AssertionError("Episode failure masks changed")
    return max(float(value.item()) for value in differences)


def run(args):
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; this benchmark requires CUDA events.")
    device = torch.device("cuda")
    baseline_ref = subprocess.check_output(
        ["git", "rev-parse", "--verify", f"{args.baseline_ref}^{{commit}}"],
        cwd=REPOSITORY,
        text=True,
    ).strip()
    old_reference, old_episode, old_task = _load_baseline_implementations(baseline_ref)
    motions = _motion_library(args.frames)
    results = {
        "baseline_ref": baseline_ref,
        "validation_modes": {
            "baseline": "committed implementation at baseline_ref",
            "optimized_default": "public default validate_inputs=True (full synchronous validation)",
            "optimized_trusted": "explicit validate_inputs=False (trusted input; skips numeric/slot predicates)",
        },
        "device": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "frames": args.frames,
        "warmup": args.warmup,
        "repetitions": args.repetitions,
        "batch_sizes": args.batch_sizes,
        "reset_ratios": args.reset_ratios,
        "measurements": [],
    }

    for batch in args.batch_sizes:
        trajectories = torch.zeros(batch, dtype=torch.long, device=device)
        frames = torch.arange(batch, dtype=torch.long, device=device) % (
            args.frames - 1
        )
        old_reader = old_reference(motions, device=device)
        new_reader = __import__(
            "rl_infra.motion.reference", fromlist=["ReferenceMotion"]
        ).ReferenceMotion(motions, device=device)
        baseline_read_time = _measure(
            lambda: old_reader.read(trajectories, frames),
            warmup=args.warmup,
            repetitions=args.repetitions,
            device=device,
        )
        new_read_time = _measure(
            lambda: new_reader.read(trajectories, frames),
            warmup=args.warmup,
            repetitions=args.repetitions,
            device=device,
        )
        trusted_read_time = _measure(
            lambda: new_reader.read_trusted(trajectories, frames),
            warmup=args.warmup,
            repetitions=args.repetitions,
            device=device,
        )
        old_read = old_reader.read(trajectories, frames)
        new_read = new_reader.read(trajectories, frames)
        torch.testing.assert_close(old_read.joint_pos, new_read.joint_pos)
        results["measurements"].append(
            {
                "operation": "reference_read",
                "batch": batch,
                "baseline": baseline_read_time,
                "optimized_default": new_read_time,
                "optimized_trusted": trusted_read_time,
            }
        )

        for ratio in args.reset_ratios:
            selected_count = max(1, round(batch * ratio))
            selected = torch.arange(selected_count, device=device)
            perturbation = ResetPerturbation(
                enabled=True,
                root_position_half_m=(0.02, 0.02, 0.01),
                root_rotation_half_rad=(0.01, 0.01, 0.01),
                root_linear_velocity_half_m_s=(0.1, 0.1, 0.1),
                root_angular_velocity_half_rad_s=(0.1, 0.1, 0.1),
                joint_position_half_rad=0.02,
            )
            old_runner = old_episode(
                motions,
                num_slots=batch,
                device=device,
                reset_perturbation=perturbation,
                future_frames=4,
                max_episode_seconds=1_000_000,
                seed=19,
            )
            new_runner = MimicEpisode(
                motions,
                num_slots=batch,
                device=device,
                reset_perturbation=perturbation,
                future_frames=4,
                max_episode_seconds=1_000_000,
                seed=19,
            )
            baseline = _measure(
                lambda: old_runner.reset(selected),
                warmup=args.warmup,
                repetitions=args.repetitions,
                device=device,
            )
            optimized = _measure(
                lambda: new_runner.reset(selected),
                warmup=args.warmup,
                repetitions=args.repetitions,
                device=device,
            )
            trusted_runner = MimicEpisode(
                motions,
                num_slots=batch,
                device=device,
                reset_perturbation=perturbation,
                future_frames=4,
                max_episode_seconds=1_000_000,
                seed=19,
                validate_inputs=False,
            )
            trusted = _measure(
                lambda: trusted_runner.reset(selected),
                warmup=args.warmup,
                repetitions=args.repetitions,
                device=device,
            )
            results["measurements"].append(
                {
                    "operation": "reset_with_perturbation",
                    "batch": batch,
                    "selected": selected_count,
                    "reset_ratio": ratio,
                    "baseline": baseline,
                    "optimized_default": optimized,
                    "optimized_trusted": trusted,
                }
            )

        old_runner = old_episode(
            motions,
            num_slots=batch,
            device=device,
            future_frames=4,
            max_episode_seconds=1_000_000,
            seed=23,
        )
        new_runner = MimicEpisode(
            motions,
            num_slots=batch,
            device=device,
            future_frames=4,
            max_episode_seconds=1_000_000,
            seed=23,
        )
        old_runner.reset(torch.arange(batch, device=device))
        new_runner.reset(torch.arange(batch, device=device))
        baseline = _measure(
            lambda: old_runner.advance(torch.arange(batch, device=device)),
            warmup=args.warmup,
            repetitions=args.repetitions,
            device=device,
        )
        optimized = _measure(
            lambda: new_runner.advance(torch.arange(batch, device=device)),
            warmup=args.warmup,
            repetitions=args.repetitions,
            device=device,
        )
        trusted_runner = MimicEpisode(
            motions,
            num_slots=batch,
            device=device,
            future_frames=4,
            max_episode_seconds=1_000_000,
            seed=23,
            validate_inputs=False,
        )
        trusted_runner.reset(torch.arange(batch, device=device))
        trusted = _measure(
            lambda: trusted_runner.advance(torch.arange(batch, device=device)),
            warmup=args.warmup,
            repetitions=args.repetitions,
            device=device,
        )
        results["measurements"].append(
            {
                "operation": "advance",
                "batch": batch,
                "reset_ratio": 0.0,
                "baseline": baseline,
                "optimized_default": optimized,
                "optimized_trusted": trusted,
            }
        )
        results["measurements"].append(
            {
                "operation": "mimic_task_max_abs_difference",
                "batch": batch,
                "max_abs_difference": _max_task_difference(
                    old_task, MimicTask, batch, device
                ),
            }
        )
        results["measurements"].append(
            {
                "operation": "mimic_episode_max_abs_difference",
                "batch": batch,
                "max_abs_difference": _episode_max_difference(
                    old_episode, MimicEpisode, motions, batch, device
                ),
            }
        )

    output = Path(args.output)
    if not output.is_absolute():
        output = PROJECT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n")
    markdown_path = output.with_suffix(".md")
    lines = [
        "# Mimic GPU Benchmark",
        "",
        f"- Baseline commit: `{baseline_ref}`",
        f"- Device: {results['device']}",
        f"- PyTorch: {results['torch']}",
        f"- Workload: {args.frames} frames; warmup {args.warmup}; "
        f"{args.repetitions} repetitions",
        "- Fair comparison: baseline vs optimized public default uses full validation; "
        "trusted timings are reported separately and are not counted as default-path speedups.",
        "",
        "| Operation | Batch | Selected / ratio | Baseline ms | Default ms | Trusted ms |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for measurement in results["measurements"]:
        if "baseline" not in measurement:
            continue
        selected = measurement.get("selected", measurement.get("reset_ratio", "—"))
        lines.append(
            f"| {measurement['operation']} | {measurement['batch']} | {selected} | "
            f"{measurement['baseline']['cuda_event_ms_per_call']:.4f} | "
            f"{measurement['optimized_default']['cuda_event_ms_per_call']:.4f} | "
            f"{measurement['optimized_trusted']['cuda_event_ms_per_call']:.4f} |"
        )
    lines.extend(["", f"Full measurement data: `{output.name}`.", ""])
    markdown_path.write_text("\n".join(lines))
    print(json.dumps(results, indent=2))
    print(f"\nWrote {output} and {markdown_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=2_000_000)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[128, 512, 1024])
    parser.add_argument(
        "--reset-ratios", type=float, nargs="+", default=[0.01, 0.1, 1.0]
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument(
        "--baseline-ref",
        default="32013dd",
        help="commit used by git show for the baseline implementation",
    )
    parser.add_argument(
        "--output",
        default="docs/gpu-benchmark-results.json",
        help="JSON result path; a sibling .md report is also written",
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
