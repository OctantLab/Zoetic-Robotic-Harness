"""Verify comparison cells against effective settings stored by the two launchers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sqlite3

from zoetic.protocol import PairwiseLockViolation
from zoetic.storage import WORKSPACE_ROOT


def layout_digest(task, seed, layout):
    if not isinstance(task, str) or not task.isidentifier() or seed not in (0, 1, 2) or not isinstance(layout, int) or layout < 0:
        raise PairwiseLockViolation("Invalid layout identifier")
    directory = WORKSPACE_ROOT / "ora-runtime/robodojo-runtime/assets/Assets/Eval_Layout/RoboDojo/arx_x5"
    data = (directory / str(seed) / f"{task}_{layout}.json").read_bytes()
    if not isinstance(json.loads(data), dict):
        raise PairwiseLockViolation("Layout file must be a RoboDojo scene object")
    return hashlib.sha256(data).hexdigest()


def layout_digests(configs):
    cells = {(c.task, c.eval_seed, c.layout_id) for c in configs}
    return {cell: layout_digest(*cell) for cell in cells}


def _read_a(path):
    config = json.loads((path / "config.json").read_text())
    request = json.loads((path / "request.json").read_text())
    source = config["harness_commit"]
    if source.get("dirty") is not False or config["model_backends"] != "disabled":
        raise PairwiseLockViolation("Route A needs a recorded clean revision and disabled external perception")
    if config["todos_run_memory_hindsight"] or request["task_time_limit"]["rule"] != "none":
        raise PairwiseLockViolation("Three-arm baseline requires no experience or simulation tick limit")
    info = "sensor_only"
    if config["privileged_scene_info"]:
        info = "full_feasibility" if config["scene_truth_todos"] else "spatial_open"
    conditions = dict(mode=request["mode"], model=config["policy_model"], effort=request["effort"],
                      speed=request["speed"], robot=config["robot"], physics=config["physics_device"],
                      clean=config["clean_prompts"], info=info, guidance=config.get("spatial_guidance", "off"),
                      depth=config["depth_camera"], memory=config["single_run_memory_hindsight"],
                      table=config["table_plane_source"], rounds=request["max_model_calls"],
                      model_budget=config["policy_time_limit_s"])
    return ("a_" + config["skill_mode"], config, conditions, source["commit"], config["layout_sha256"])


def _read_b(path):
    db = sqlite3.connect((path / "run.db").as_uri() + "?mode=ro", uri=True)
    try:
        meta = {k: json.loads(v) for k,v in db.execute(
            "SELECT key,value_json FROM metadata WHERE key IN ('config','git_commit','layout_sha256','run_id','source_clean')")}
    finally:
        db.close()
    if meta.get("run_id") != path.name or meta.get("source_clean") is not True:
        raise PairwiseLockViolation("Route B needs a bound run ID and a recorded clean revision")
    c = meta["config"]
    if c["policy_kind"] != "codex_cli" or c["run_all_rounds"] or c["task_time_limit_ticks"] is not None or c["experience_cards_dir"]:
        raise PairwiseLockViolation("Route B differs from the native CLI baseline budget or experience setting")
    conditions = dict(mode=c["mode"], model=c["model"], effort="high", speed=c["speed"], robot=c["robot"],
                      physics=c["physics_device"], clean=c["clean_mode"], info=c["info_mode"],
                      guidance=c["spatial_guidance"], depth=c["depth_enabled"], memory=c["single_run_memory"],
                      table=c["table_plane_mode"], rounds=c["max_rounds"], model_budget=c["policy_time_limit_s"])
    return ("b_atomic", c, conditions, meta["git_commit"], meta["layout_sha256"])


def verify_recorded_suite(manifest):
    """Each declared cell (task/seed/layout/replicate) must have the three real run directories."""
    try:
        expected_rows = manifest["cells"]
        runs = manifest["runs"]
        expected = {tuple(row[key] for key in ("task", "eval_seed", "layout_id", "replicate")) for row in expected_rows}
    except (KeyError, TypeError) as exc:
        raise PairwiseLockViolation("route_skill requires cells and runs with replicate identifiers") from exc
    if not expected or len(expected) != len(expected_rows):
        raise PairwiseLockViolation("Empty or duplicate planned cells")
    observed = {cell: {} for cell in expected}
    commits, seen = {}, set()
    for row in runs:
        path = Path(row["run_dir"]).resolve(strict=True)
        if path in seen or not path.is_dir():
            raise PairwiseLockViolation(f"Repeated or invalid run directory {path}")
        seen.add(path)
        try:
            arm, cfg, settings, commit, digest = _read_b(path) if (path / "run.db").is_file() else _read_a(path)
            cell = (cfg["task"], cfg["eval_seed"], cfg["layout_id"], row["replicate"])
        except (KeyError, TypeError, sqlite3.Error) as exc:
            raise PairwiseLockViolation(f"Missing or invalid effective configuration for {path.name}: {exc}") from exc
        if settings["mode"] != "formal" or not path.name.startswith("formal-"):
            raise PairwiseLockViolation(f"{path.name} is not a formal run")
        if cell not in observed or arm != row["arm"] or arm in observed[cell]:
            raise PairwiseLockViolation(f"Unplanned cell, incorrect arm or duplicate in {path.name}")
        if digest != layout_digest(*cell[:3]):
            raise PairwiseLockViolation(f"{path.name} layout differs from the on-disk asset")
        route = arm.split("_")[0]
        if not re.fullmatch(r"[a-f0-9]{40}", commit or "") or commits.setdefault(route, commit) != commit:
            raise PairwiseLockViolation(f"Inconsistent source revision for route {route}")
        observed[cell][arm] = settings
    for cell, arms in observed.items():
        if set(arms) != {"a_atomic", "a_legacy_composite", "b_atomic"}:
            raise PairwiseLockViolation(f"Incomplete three-arm comparison for {cell}")
        for arm, settings in arms.items():
            diffs = [k for k in settings if settings[k] != arms["a_atomic"][k]]
            if diffs:
                raise PairwiseLockViolation(f"Cell {cell} arm {arm} differs on {diffs}")
    return {"verified": True, "scope": "recorded configuration and layout, not physical success",
            "vary_axis": "route_skill", "cells": len(expected), "total_runs": len(seen), "commits": commits}
