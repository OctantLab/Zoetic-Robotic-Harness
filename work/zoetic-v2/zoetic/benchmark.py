"""Verify comparison cells against effective settings and clean completion stored by the two launchers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sqlite3

from zoetic.protocol import PairwiseLockViolation
from zoetic.storage import WORKSPACE_ROOT

_VALID_ROUTE_B_STOP_REASONS = frozenset({
    "model_declared_finished",
    "max_rounds_reached",
    "policy_time_limit",
    "task_tick_budget",
})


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


def _json_file(path):
    if not path.is_file():
        raise PairwiseLockViolation(f"Missing archive evidence: {path}")
    return json.loads(path.read_bytes())


def _read_a(path: Path):
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    request = json.loads((path / "request.json").read_text(encoding="utf-8"))
    source = config["harness_commit"]
    if source.get("dirty") is not False or config["model_backends"] != "disabled":
        raise PairwiseLockViolation("ZRH v0.6.1 needs a recorded clean revision and disabled external perception")
    if config["todos_run_memory_hindsight"] or request["task_time_limit"]["rule"] != "none":
        raise PairwiseLockViolation("Three-arm baseline requires no experience or simulation tick limit")

    # Enforce strict equivalence on all ZRH v0.6.1 auxiliary switches absent from ZRH v2.0.1.
    for bool_flag in ("protocol_notes", "tell_policy_time", "reach_map_tool", "thin_object_tools", "grasp_journal", "waive_admission", "run_all_rounds"):
        if bool(config.get(bool_flag, False)) or bool(request.get(bool_flag, False)):
            raise PairwiseLockViolation(f"ZRH v0.6.1 confounder enabled: {bool_flag}")
    if (path / "admission-waiver.json").exists():
        raise PairwiseLockViolation("ZRH v0.6.1 confounder enabled: waive_admission (admission-waiver.json present)")
    if config.get("policy_time_counts", "model") != "model" or request.get("policy_time_counts", "model") != "model":
        raise PairwiseLockViolation("ZRH v0.6.1 confounder: policy_time_counts must be 'model'")
    if config.get("self_check_report", True) is not True:
        raise PairwiseLockViolation("ZRH v0.6.1 confounder: self_check_report must be enabled")

    # Enforce clean run completion (reject crashed, admission-waived, or incomplete 0-round formal runs).
    report_path = path / "trial-report.json"
    if not report_path.is_file():
        raise PairwiseLockViolation(f"ZRH v0.6.1 run {path.name} missing trial-report.json (incomplete or crashed)")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if (
        report.get("passed") is not True
        or report.get("harness_checks_passed", report.get("passed")) is not True
        or bool(report.get("error"))
        or report.get("termination") == "run_error"
        or bool(report.get("admission_waived"))
        or type(report.get("model_calls")) is not int or report["model_calls"] < 1
        or not isinstance(report.get("offline_evaluation"), dict)
        or bool(report["offline_evaluation"].get("after_run_error"))
    ):
        raise PairwiseLockViolation(f"ZRH v0.6.1 run {path.name} did not complete cleanly")

    attempts = _json_file(path / "model-attempts.json")
    calls = _json_file(path / "token-usage.json")
    status = _json_file(path / "trial-status.json")
    n = report["model_calls"]
    if (type(n) is not int or status.get("state") != "round_done" or status.get("round") != n - 1
            or status.get("model_calls") != n or report.get("model_calls_started") != n):
        raise PairwiseLockViolation(f"ZRH v0.6.1 {path.name} last round status disagrees with trial-report")
    allowed = {"policy_declaration", "model_stopped", "model_call_budget", "new_call_time_budget",
               "budget_after_inflight_call", "native_action_budget_exhausted"}
    if (report.get("termination") not in allowed or attempts.get("termination") != report["termination"]
            or attempts.get("run_error") is not False or attempts.get("round_without_reply") is not None
            or attempts.get("rounds_started") != list(range(n))
            or attempts.get("model_calls_returned") != n or attempts.get("model_calls_started") != n
            or not isinstance(calls, list) or len(calls) != n):
        raise PairwiseLockViolation(f"ZRH v0.6.1 {path.name} round records or termination disagree")
    proof = _json_file(path / "qualification-binding.json")
    held = proof.get("fingerprint") or {}
    used = report.get("fingerprint") or {}
    if (proof.get("passed") is not True or proof.get("model") != config["policy_model"]
            or proof.get("robot_design") != config["robot"] or report.get("harness_commit") != source
            or not used or any(held.get(key) != digest for key, digest in used.items())):
        raise PairwiseLockViolation(f"ZRH v0.6.1 {path.name} qualification or version binding differs")

    info = "sensor_only"
    if config["privileged_scene_info"]:
        info = "full_feasibility" if config["scene_truth_todos"] else "spatial_open"
    conditions = dict(
        mode=request["mode"], model=config["policy_model"], effort=request["effort"],
        speed=request["speed"], robot=config["robot"], physics=config["physics_device"],
        clean=config["clean_prompts"], skills_lib=bool(config.get("include_skills_lib", False)), info=info, guidance=config.get("spatial_guidance") or "off",
        depth=config["depth_camera"], memory=config["single_run_memory_hindsight"],
        table=config["table_plane_source"], rounds=request["max_model_calls"],
        model_budget=config["policy_time_limit_s"],
    )
    return ("a_" + config["skill_mode"], config, conditions, source["commit"], config["layout_sha256"])


def _read_b(path: Path):
    db = sqlite3.connect((path / "run.db").as_uri() + "?mode=ro", uri=True)
    try:
        meta = {
            k: json.loads(v)
            for k, v in db.execute(
                "SELECT key, value_json FROM metadata WHERE key IN "
                "('config','git_commit','layout_sha256','run_id','source_clean','qualification','run_outcome','eval_readout','policy_error')"
            )
        }
        has_rounds_tbl = bool(
            db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='rounds'").fetchone()
        )
        round_rows = int(db.execute("SELECT COUNT(*) FROM rounds").fetchone()[0]) if has_rounds_tbl else None
    finally:
        db.close()

    if meta.get("run_id") != path.name or meta.get("source_clean") is not True:
        raise PairwiseLockViolation("ZRH v2.0.1 needs a bound run ID and a recorded clean revision")
    c = meta["config"]
    if c["policy_kind"] not in ("codex_cli", "agy_cli") or c["run_all_rounds"] or c["task_time_limit_ticks"] is not None or c["experience_cards_dir"]:
        raise PairwiseLockViolation("ZRH v2.0.1 differs from the native CLI baseline budget or experience setting")
    qual = meta.get("qualification")
    if not isinstance(qual, dict) or not qual.get("run_id"):
        raise PairwiseLockViolation(f"ZRH v2.0.1 run {path.name} missing verified qualification receipt")

    outcome = meta.get("run_outcome")
    if (
        not isinstance(outcome, dict)
        or outcome.get("stop_reason") not in _VALID_ROUTE_B_STOP_REASONS
        or type(outcome.get("rounds_executed")) is not int or outcome["rounds_executed"] < 1
        or meta.get("policy_error") is not None
        or not isinstance(meta.get("eval_readout"), dict)
    ):
        raise PairwiseLockViolation(f"ZRH v2.0.1 run {path.name} did not complete cleanly")
    if round_rows != outcome["rounds_executed"]:
        raise PairwiseLockViolation(
            f"ZRH v2.0.1 {path.name} did not complete cleanly: run_outcome declares "
            f"{outcome['rounds_executed']} rounds, rounds table contains {round_rows}"
        )
    summary = _json_file(path / "summary.json")
    state = _json_file(path / "runtime/state.json")
    if (state.get("state") != "finished" or state.get("run_id") != path.name
            or summary.get("run_id") != path.name or summary.get("rounds_executed") != round_rows
            or summary.get("stop_reason") != outcome["stop_reason"] or state.get("stop_reason") != outcome["stop_reason"]
            or summary.get("eval_readout") != meta["eval_readout"]):
        raise PairwiseLockViolation(f"ZRH v2.0.1 {path.name} summary or final state disagrees with run.db")
    qid = qual["run_id"]
    if (not isinstance(qid, str) or not re.fullmatch(r"qualification-[A-Za-z0-9_-]+", qid)
            or not re.fullmatch(r"[0-9a-f]{64}", qual.get("sha256") or "")):
        raise PairwiseLockViolation(f"ZRH v2.0.1 {path.name} missing qualification ID or SHA-256")
    recorded = Path(qual.get("path") or "")
    name = "qualification-proof.json"
    candidates = [path.parent / qid / name, *path.parent.parent.glob(f"*/{qid}/{name}")]
    if recorded.name == name and recorded.parent.name == qid:
        candidates.append(recorded if recorded.is_absolute() else path / recorded)
    for candidate in candidates:
        if candidate.is_file() and hashlib.sha256(raw := candidate.read_bytes()).hexdigest() == qual["sha256"]:
            proof = json.loads(raw)
            break
    else:
        raise PairwiseLockViolation(f"ZRH v2.0.1 {path.name} cannot locate SHA-256-matching proof {qid}")
    fp = proof.get("fingerprint") or {}
    core = {key: value for key, value in fp.items() if key not in ("configuration", "fingerprint_sha256")}
    core_sha = hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()
    qualified = fp.get("configuration") or {}
    if (fp.get("fingerprint_sha256") != core_sha
            or any(c[k] and not qualified.get(k) for k in ("depth_enabled", "single_run_memory"))
            or qualified.get("experience_cards") is not None
            or proof.get("passed") is not True or proof.get("run_id") != qid or fp.get("dirty") is not False
            or fp.get("git_commit") != meta["git_commit"]
            or any(fp.get(k) != c[k] for k in ("robot", "model", "policy_kind"))):
        raise PairwiseLockViolation(f"ZRH v2.0.1 {path.name} qualification ID or version binding differs")

    conditions = dict(
        mode=c["mode"], model=c["model"], effort="high", speed=c["speed"], robot=c["robot"],
        physics=c["physics_device"], clean=c["clean_mode"], skills_lib=c.get("include_skills_lib", True),
        info=c["info_mode"], guidance=c["spatial_guidance"], depth=c["depth_enabled"], memory=c["single_run_memory"],
        table=c["table_plane_mode"], rounds=c["max_rounds"], model_budget=c["policy_time_limit_s"],
    )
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
        except (KeyError, TypeError, sqlite3.Error, json.JSONDecodeError) as exc:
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
    return {
        "verified": True,
        "scope": "recorded configuration, layout, and clean run completion (not physical task success)",
        "vary_axis": "route_skill",
        "cells": len(expected),
        "total_runs": len(seen),
        "commits": commits,
    }
