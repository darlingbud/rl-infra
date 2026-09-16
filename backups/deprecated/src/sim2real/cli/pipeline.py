"""Run a reproducible multi-stage training and Sim2Real delivery pipeline."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import glob
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from sim2real.config.runtime import locate_project


TOKEN = re.compile(r"\{([^{}]+)\}")


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _lookup(name: str, context: dict[str, Any]) -> Any:
    value: Any = context
    for part in name.split("."):
        if not isinstance(value, dict) or part not in value:
            raise ValueError(f"unknown pipeline placeholder: {{{name}}}")
        value = value[part]
    return value


def _expand(value: Any, context: dict[str, Any]) -> str:
    text = str(value)
    return TOKEN.sub(lambda match: str(_lookup(match.group(1), context)), text)


def _checkpoint_key(path: str) -> tuple[int, str]:
    match = re.search(r"model_(\d+)\.pt$", path)
    return (int(match.group(1)) if match else -1, path)


def _capture(root: Path, rules: dict[str, Any], context: dict[str, Any]) -> dict[str, str]:
    outputs: dict[str, str] = {}
    for name, rule in rules.items():
        expanded = _expand(rule, context)
        candidate = Path(expanded)
        pattern = str(candidate if candidate.is_absolute() else root / candidate)
        if any(character in pattern for character in "*?["):
            matches = glob.glob(pattern)
            if not matches:
                raise FileNotFoundError(f"stage output not found: {expanded}")
            selected = max(matches, key=_checkpoint_key if name == "checkpoint" else lambda p: p)
        else:
            selected = pattern
            if not Path(selected).exists():
                raise FileNotFoundError(f"stage output not found: {expanded}")
        outputs[name] = str(Path(selected).resolve())
    return outputs


def _load(root: Path, name: str, overrides: list[str]):
    path = root / "configs" / "pipeline" / f"{name}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"pipeline config not found: {path}")
    with initialize_config_dir(version_base="1.3", config_dir=str(root / "configs")):
        config = compose(config_name=f"pipeline/{name}", overrides=overrides)
    payload = OmegaConf.to_container(config, resolve=True)
    if payload.get("schema_version") != "1.0" or not payload.get("stages"):
        raise ValueError("pipeline requires schema_version=1.0 and nonempty stages")
    identifiers = [stage.get("id") for stage in payload["stages"]]
    if any(not value or not re.fullmatch(r"[a-zA-Z0-9_-]+", value) for value in identifiers):
        raise ValueError("stage ids must use letters, numbers, underscore or hyphen")
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("duplicate pipeline stage id")
    seen: set[str] = set()
    for stage in payload["stages"]:
        missing = set(stage.get("needs", [])) - seen
        if missing:
            raise ValueError(f"stage {stage['id']} has forward/unknown dependencies: {sorted(missing)}")
        if stage.get("kind") not in ("command", "manual_gate"):
            raise ValueError(f"stage {stage['id']} has unsupported kind")
        seen.add(stage["id"])
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pipeline", help="Config name under configs/pipeline")
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--run-name")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--from-stage")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--mark-complete", metavar="STAGE")
    parser.add_argument("--evidence", type=Path, help="Required evidence file for a manual stage")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    root = locate_project(args.project_root)
    config = _load(root, args.pipeline, args.overrides)
    run_name = args.run_name or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+", run_name):
        parser.error("run-name contains unsafe characters")
    directory = root / "runs" / "pipelines" / config["name"] / run_name
    state_path = directory / "pipeline_state.json"
    if args.resume or args.mark_complete:
        if not state_path.is_file():
            parser.error(f"pipeline state does not exist: {state_path}")
        state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        if directory.exists() and not args.dry_run:
            parser.error(f"pipeline run already exists: {directory}")
        state = {"schema_version": "1.0", "pipeline": config["name"], "run_name": run_name,
                 "status": "pending", "stages": {}}
        if not args.dry_run:
            directory.mkdir(parents=True)
            (directory / "artifacts").mkdir()
            (directory / "resolved_pipeline.yaml").write_text(OmegaConf.to_yaml(config), encoding="utf-8")
            _atomic_json(state_path, state)

    if args.mark_complete:
        stage = next((item for item in config["stages"] if item["id"] == args.mark_complete), None)
        if stage is None or stage["kind"] != "manual_gate":
            parser.error("--mark-complete requires a manual_gate stage")
        if args.evidence is None or not args.evidence.is_file():
            parser.error("--evidence must name an existing review/result file")
        state["stages"][stage["id"]] = {"status": "completed", "evidence": str(args.evidence.resolve())}
        state["status"] = "running"
        _atomic_json(state_path, state)

    context: dict[str, Any] = {"python": sys.executable, "root": str(root),
        "pipeline_run": run_name, "artifacts": str((directory / "artifacts").resolve()),
        "shared": config.get("shared", {}), "stage": {}}
    for key, value in state.get("stages", {}).items():
        context["stage"][key] = value.get("outputs", {})

    start = args.from_stage is None
    plan = []
    planned_complete = {key for key, value in state.get("stages", {}).items()
                        if value.get("status") == "completed"}
    for stage in config["stages"]:
        identifier = stage["id"]
        if identifier == args.from_stage:
            start = True
        if not start or state["stages"].get(identifier, {}).get("status") == "completed":
            continue
        unmet = [need for need in stage.get("needs", [])
                 if need not in planned_complete]
        if unmet:
            raise RuntimeError(f"stage {identifier} has incomplete dependencies: {unmet}")
        if stage["kind"] == "manual_gate":
            if args.dry_run:
                plan.append({"id": identifier, "kind": "manual_gate", "message": stage["message"]})
                planned_complete.add(identifier)
                continue
            state["stages"][identifier] = {"status": "waiting_for_manual_review", "message": stage["message"]}
            state["status"] = "waiting_for_manual_review"
            _atomic_json(state_path, state)
            print(json.dumps({"status": state["status"], "stage": identifier,
                              "message": stage["message"], "state": str(state_path)}, ensure_ascii=False, indent=2))
            return 3
        command = [_expand(token, context) for token in stage["command"]]
        plan.append({"id": identifier, "kind": "command", "command": command})
        if args.dry_run:
            outputs = {name: _expand(rule, context) for name, rule in stage.get("capture", {}).items()}
            context["stage"][identifier] = outputs
            planned_complete.add(identifier)
            continue
        log = directory / f"{identifier}.log"
        state["stages"][identifier] = {"status": "running", "command": command, "log": str(log)}
        state["status"] = "running"
        _atomic_json(state_path, state)
        with log.open("w", encoding="utf-8") as stream:
            result = subprocess.run(command, cwd=root, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            state["stages"][identifier]["status"] = "failed"
            state["stages"][identifier]["returncode"] = result.returncode
            state["status"] = "failed"
            _atomic_json(state_path, state)
            return result.returncode
        outputs = _capture(root, stage.get("capture", {}), context)
        state["stages"][identifier].update(status="completed", outputs=outputs)
        context["stage"][identifier] = outputs
        planned_complete.add(identifier)
        _atomic_json(state_path, state)
    if args.dry_run:
        print(json.dumps({"pipeline": config["name"], "run_name": run_name, "plan": plan}, ensure_ascii=False, indent=2))
        return 0
    state["status"] = "completed"
    _atomic_json(state_path, state)
    print(json.dumps({"status": "completed", "state": str(state_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
