"""Identify per-joint zero offsets from static standing recordings; read-only, never commands the robot."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from rl_infra.collection.calibration import (DEFAULT_MAX_DRIFT_RAD, DEFAULT_SETTLE_S,
                                             OFFSET_THRESHOLD_RAD, SCATTER_THRESHOLD_RAD,
                                             holdings, load_segment, reference_stance, report,
                                             stable_window)


def render(payload: dict) -> str:
    separated = payload["joints"] and "zero_rad" in payload["joints"][0]
    head = ["  %-18s %10s %10s %10s" % ("joint", "ref", "reported", "offset")]
    if separated:
        head.append(" %10s %10s" % ("droop", "zero"))
    head.append(" %10s  %s" % ("scatter", "verdict"))
    lines = [f"reference stance: {payload['reference']['source']}",
             f"segments: {len(payload['segments_used'])} used, {payload['segments_rejected']} rejected",
             f"offset meaning: {payload['offset_meaning']}", "",
             "".join(head)]
    for joint in payload["joints"]:
        reported = joint["reference_rad"] + joint["offset_rad"]
        row = ["  %-18s %10.4f %10.4f %+10.4f" % (
            joint["name"], joint["reference_rad"], reported, joint["offset_rad"])]
        if separated:
            row.append(" %10.4f %10.4f" % (joint["droop_rad"], joint["zero_rad"]))
        verdict = []
        if joint["needs_compensation"]:
            verdict.append("补偿")
        if not joint["repeatable"]:
            verdict.append("重复性差")
        row.append(" %10.4f  %s" % (joint["scatter_rad"], ", ".join(verdict) if verdict else "ok"))
        lines.append("".join(row))
    flagged = [joint for joint in payload["joints"] if joint["needs_compensation"]]
    basis = "zero" if separated else "offset"
    lines += ["",
              f"显著偏移(|{basis}|>{OFFSET_THRESHOLD_RAD} rad): {len(flagged)}/{len(payload['joints'])} 个关节"
              + (" -> " + ", ".join(joint["name"] for joint in flagged) if flagged else ""),
              f"符号模式: {payload['pattern']['verdict']}",
              "应用方式: q_policy = q_reported - offset, target_sdk = target_policy + offset"]
    if separated:
        lines.append("注意: zero 已扣掉按声明增益算出的 PD 下垂，可用于各种姿势；offset 只对同类姿势成立。")
    else:
        lines.append("注意: 未提供 --holding-kp，offset = 零位 + PD 下垂，不要直接套到别的姿势。")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("segments", type=Path, nargs="+",
                        help="static standing recordings (.npz), one per repetition, e.g. ten of them")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--motion", type=Path,
                        help="training package whose stationary frames define the reference stance")
    source.add_argument("--reference-joints", type=float, nargs="+",
                        help="reference stance as joint angles in the recording's own joint order")
    parser.add_argument("--joint-names", nargs="+",
                        help="column order for recordings that do not carry joint_names")
    parser.add_argument("--holding-kp", type=float, nargs="+",
                        help="Kp actually active during the hold: one value or one per joint "
                             "(needed to separate the PD droop from the zero; the values come from "
                             "the deployment configuration, not from this tool)")
    parser.add_argument("--settle", type=float, default=DEFAULT_SETTLE_S,
                        help=f"seconds discarded at the start of each recording (default {DEFAULT_SETTLE_S})")
    parser.add_argument("--max-drift", type=float, default=DEFAULT_MAX_DRIFT_RAD,
                        help=f"largest joint travel allowed inside a recording (default {DEFAULT_MAX_DRIFT_RAD} rad)")
    parser.add_argument("--output", type=Path, help="output directory (default outputs/calibration/<stamp>)")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args(argv)

    root = args.project_root.resolve()
    if args.motion is not None:
        reference = reference_stance(root / args.motion if not args.motion.is_absolute() else args.motion)
    else:
        values = np.asarray(args.reference_joints, dtype=np.float64)
        if args.joint_names is None:
            raise SystemExit("--reference-joints requires --joint-names (the reference is per joint)")
        if values.size != len(args.joint_names):
            raise SystemExit(f"--reference-joints has {values.size} values for {len(args.joint_names)} names")
        reference = {"names": list(args.joint_names), "joints_rad": values,
                     "source": "explicit --reference-joints"}
    gains = holdings(args.holding_kp, len(reference["names"]))

    segments, windows = [], []
    for path in args.segments:
        segment = load_segment(path if path.is_absolute() else root / path)
        if args.joint_names is not None and segment["names"] is None:
            segment["names"] = list(args.joint_names)
        window = stable_window(segment, args.settle, args.max_drift)
        if not window["steady"]:
            print(f"[skip] {Path(segment['path']).name}: 窗口内最大位移 {window['drift_rad']:.4f} rad "
                  f"> {args.max_drift}，这一段不算静止")
        segments.append(segment)
        windows.append(window)
    if gains is not None and any(segment["torques"] is None for segment in segments):
        print("[warn] 有的录制没有 joint_torques/tau_est，无法扣下垂；请对缺少力矩的段改用记录力矩的入口")

    output = args.output or root / "outputs/calibration" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = output if output.is_absolute() else root / output
    if output.exists():
        raise FileExistsError(f"输出目录已存在，换一个或先删除: {output}")

    payload = report(segments, windows, reference,
                     {"settle_s": args.settle, "max_drift_rad": args.max_drift,
                      "offset_threshold_rad": OFFSET_THRESHOLD_RAD,
                      "scatter_threshold_rad": SCATTER_THRESHOLD_RAD}, gains)
    payload["segments"] = [{"path": segment["path"], "sha256": segment["sha256"],
                            "time_source": segment["time_source"],
                            "torque_source": segment["torque_source"]} for segment in segments]
    print(render(payload))
    output.mkdir(parents=True)
    (output / "joint_zero_offsets.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    (output / "hardware_calibration.json").write_text(
        json.dumps({"schema_version": "1.0", "created_at": payload["created_at"],
                    "tool": payload["tool"], "source_report": "joint_zero_offsets.json",
                    **payload["hardware_calibration"]}, indent=2, ensure_ascii=False) + "\n")
    print(f"\nwritten: {output}/joint_zero_offsets.json, {output}/hardware_calibration.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
