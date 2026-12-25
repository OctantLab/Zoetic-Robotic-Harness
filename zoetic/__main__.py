"""Clean CLI entry point for Zoetic v2 (`python -m zoetic`)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence

from zoetic import ZRH_VERSION
from zoetic.protocol import (
    ALLOWED_AGY_MODELS,
    ALLOWED_AGY_SUBSCRIPTION_MODELS,
    ALLOWED_CLI_MODELS,
    PairwiseLockViolation,
    RunConfig,
    verify_pairwise_suite,
)
from zoetic.runner import execute_run
from zoetic.storage import RunDB


def _opt_int_or_none(value: str) -> int | None:
    if value.strip().lower() in ("none", "null", "off", ""):
        return None
    return int(value)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m zoetic", description="Zoetic v2 clean-slate robotics harness CLI")
    p.add_argument("--version", action="version", version=ZRH_VERSION)
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="Validate or execute one isolated task run")
    r.add_argument("--config-json", type=Path, help="Load RunConfig fields from JSON file")
    r.add_argument("--task", help="Task name (required unless --config-json is provided)")
    r.add_argument("--mode", default="formal", choices=["formal", "smoke", "qualification", "acceptance", "settle_check"])
    r.add_argument("--eval-seed", type=int, default=0, choices=[0, 1, 2])
    r.add_argument("--layout-id", type=int, default=10)
    r.add_argument("--robot", default="b601", choices=["b601", "arx_x5"])
    r.add_argument("--info-mode", default="sensor_only", choices=["sensor_only", "spatial_open", "full_feasibility"])
    r.add_argument("--policy-kind", default="codex_cli", choices=["codex_cli", "kimi_cli", "agy_cli", "local_http"])
    r.add_argument("--agy-auth", default="api_key", choices=["api_key", "subscription"], help="Authentication mode when --policy-kind agy_cli")
    r.add_argument(
        "--model",
        default=None,
        help=(
            f"codex_cli: {', '.join(ALLOWED_CLI_MODELS)}; "
            f"agy_cli (api_key): {', '.join(ALLOWED_AGY_MODELS)}; "
            f"agy_cli (subscription): {', '.join(ALLOWED_AGY_SUBSCRIPTION_MODELS[:7])}..."
        ),
    )
    r.add_argument("--speed", default="standard", choices=["standard", "fast"])
    r.add_argument("--local-endpoint", default=None)
    r.add_argument("--clean", dest="clean_mode", action=argparse.BooleanOptionalAction, default=True)
    r.add_argument("--skills-lib", dest="include_skills_lib", action=argparse.BooleanOptionalAction, default=False)
    r.add_argument("--single-run-memory", action=argparse.BooleanOptionalAction, default=True)
    r.add_argument("--experience-cards-dir", default=None)
    r.add_argument("--egg-events-only", action="store_true", help="Host-only per-egg grasp and release events")
    r.add_argument("--egg-noise-calibration", help="Host-only named-finger load/no-load receipt in Test")
    r.add_argument("--spatial-guidance", default="off", choices=["off", "pointer", "first"])
    r.add_argument("--depth", dest="depth_enabled", action=argparse.BooleanOptionalAction, default=True)
    r.add_argument("--physics-device", default="cpu", choices=["cpu", "cuda:0"])
    r.add_argument("--table-plane-mode", default="declared", choices=["declared", "depth_estimate"])
    r.add_argument("--max-rounds", type=int, default=40)
    r.add_argument("--run-all-rounds", action=argparse.BooleanOptionalAction, default=False)
    r.add_argument("--policy-time-limit-s", type=_opt_int_or_none, default=3600)
    r.add_argument("--task-time-limit-ticks", type=_opt_int_or_none, default=None)
    r.add_argument("--elbow-clearance-min-m", type=float, default=0.0)
    r.add_argument("--inter-arm-clearance-min-m", type=float, default=0.0050)
    r.add_argument("--parallel", action=argparse.BooleanOptionalAction, default=True)
    r.add_argument("--record-video", action=argparse.BooleanOptionalAction, default=True)
    r.add_argument("--experience-records", action=argparse.BooleanOptionalAction, default=True)
    r.add_argument("--dual-arm-tools", action=argparse.BooleanOptionalAction, default=True)
    r.add_argument("--admission-mode", default="open", choices=["open", "boundary", "strict"])
    r.add_argument("--collection-batch", default=None, help="Optional central collection batch id (e.g. zrh-unified-data-v1)")
    r.add_argument("--qualification-proof", help="Native policy qualification receipt")
    r.add_argument("--base-data-root", type=Path, default=None)
    r.add_argument("--dry-run", action="store_true", help="Validate RunConfig and print resolved JSON without running")

    v = sub.add_parser("verify-suite", help="Verify pairwise comparison lock on a JSON list of RunConfig specs")
    v.add_argument("--suite-json", type=Path, required=True)
    v.add_argument("--vary-axis", required=True)

    i = sub.add_parser("inspect-db", help="Inspect one RunDB SQLite file")
    i.add_argument("db_path", type=Path)
    i.add_argument("--section", default="all", choices=["all", "meta", "eval", "tokens", "rounds", "actions", "experience"])
    return p


def _config_from_args(args: argparse.Namespace) -> RunConfig:
    if args.config_json is not None:
        raw = json.loads(args.config_json.read_text(encoding="utf-8"))
        return RunConfig(**raw).validated()
    if not args.task:
        raise ValueError("--task is required when --config-json is not provided")
    if args.policy_kind == "kimi_cli":
        model = args.model or "k3.2-flash"
    elif args.policy_kind == "agy_cli":
        if args.agy_auth == "subscription":
            model = args.model or "gemini-4-neon-high"
            if model == "gemini-4-neon":
                model = "gemini-4-neon-high"
            elif model == "gemini-4-carbon":
                model = "gemini-4-carbon-high"
        else:
            model = args.model or "gemini-4-carbon"
    else:
        model = args.model or "gpt-6.2-astra"
    return RunConfig(
        task=args.task,
        mode=args.mode,
        eval_seed=args.eval_seed,
        layout_id=args.layout_id,
        robot=args.robot,
        info_mode=args.info_mode,
        policy_kind=args.policy_kind,
        agy_auth=args.agy_auth,
        model=model,
        speed=args.speed,
        local_endpoint=args.local_endpoint,
        clean_mode=args.clean_mode,
        include_skills_lib=args.include_skills_lib,
        single_run_memory=args.single_run_memory,
        experience_cards_dir=args.experience_cards_dir,
        egg_events_only=args.egg_events_only,
        egg_noise_calibration=args.egg_noise_calibration,
        spatial_guidance=args.spatial_guidance,
        depth_enabled=args.depth_enabled,
        physics_device=args.physics_device,
        table_plane_mode=args.table_plane_mode,
        max_rounds=args.max_rounds,
        run_all_rounds=args.run_all_rounds,
        policy_time_limit_s=args.policy_time_limit_s,
        task_time_limit_ticks=args.task_time_limit_ticks,
        elbow_clearance_min_m=args.elbow_clearance_min_m,
        inter_arm_clearance_min_m=args.inter_arm_clearance_min_m,
        parallel=args.parallel,
        record_video=args.record_video,
        experience_records=args.experience_records,
        dual_arm_tools=args.dual_arm_tools,
        admission_mode=args.admission_mode,
        collection_batch=args.collection_batch,
        qualification_proof=args.qualification_proof,
    ).validated()


def _inspect_db(db_path: Path, section: str) -> dict[str, Any]:
    if not db_path.is_file():
        raise FileNotFoundError(f"RunDB file not found: {db_path}")
    db = RunDB(db_path, read_only=True)
    try:
        meta = db.all_meta()
        tokens = db.token_summary()
        round_rows = db.conn.execute("SELECT round_idx, obs_id, model_own_s, reply_wait_s FROM rounds ORDER BY round_idx").fetchall()
        action_rows = db.conn.execute("SELECT seq, round_idx, action_id, tool, arm, stop_reason, ticks_executed, sim_seconds FROM actions ORDER BY seq").fetchall()
        exp_rows = db.conn.execute("SELECT round_idx, record_json FROM experience_records ORDER BY round_idx").fetchall()
        payload: dict[str, Any] = {
            "db_path": str(db_path),
            "meta": meta,
            "eval_readout": meta.get("eval_readout"),
            "tokens": tokens,
            "rounds": [{"round_idx": r[0], "obs_id": r[1], "model_own_s": r[2], "reply_wait_s": r[3]} for r in round_rows],
            "actions": [
                {"seq": a[0], "round_idx": a[1], "action_id": a[2], "tool": a[3], "arm": a[4], "stop_reason": a[5], "ticks": a[6], "sim_s": a[7]}
                for a in action_rows
            ],
            "experience": {e[0]: json.loads(e[1]) for e in exp_rows},
        }
        if section == "all":
            return payload
        if section == "eval":
            return {"db_path": str(db_path), "eval_readout": payload["eval_readout"]}
        return {"db_path": str(db_path), section: payload[section]}
    finally:
        db.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    tokens = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(tokens)
    try:
        if args.command == "run":
            if args.config_json is not None:
                controls = {"--config-json", "--dry-run", "--base-data-root"}
                mixed = [t for t in tokens[1:] if t.startswith("--") and t.split("=", 1)[0] not in controls]
                if mixed:
                    raise ValueError(f"--config-json is exclusive with run configuration options: {mixed}")
            cfg = _config_from_args(args)
            if args.dry_run:
                print(json.dumps({"dry_run": True, "zrh_version": ZRH_VERSION, "validated_config": cfg.as_dict()}, indent=2, ensure_ascii=False))
                return 0
            if cfg.mode != "qualification":
                from zoetic.native_runtime import check_libraries, prepare_cli
                if argv is None:
                    prepare_cli(tokens, is_process_entry=True)
                else:
                    check_libraries()
            summary = execute_run(cfg, base_data_root=args.base_data_root)
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            return 2 if summary.get("stop_reason") in ("acceptance_failed", "qualification_failed", "policy_driver_failed") or summary.get("passed") is False else 0
        if args.command == "verify-suite":
            raw_list = json.loads(args.suite_json.read_text(encoding="utf-8"))
            if args.vary_axis == "route_skill":
                from zoetic.benchmark import verify_recorded_suite
                print(json.dumps(verify_recorded_suite(raw_list), indent=2))
                return 0
            configs = [RunConfig(**item) for item in raw_list]
            from zoetic.benchmark import layout_digests
            res = verify_pairwise_suite(configs, vary_axis=args.vary_axis, layout_hashes=layout_digests(configs))
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return 0
        if args.command == "inspect-db":
            res = _inspect_db(args.db_path, args.section)
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return 0
    except (ValueError, RuntimeError, PairwiseLockViolation, FileNotFoundError) as exc:
        print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    # Isaac Kit's Python exit handlers can hang even when an unexpected export error
    # has already closed all run files. Flush the traceback and terminate on every path.
    try:
        _code = main()
    except KeyboardInterrupt:
        _code = 130
    except SystemExit as exc:
        _code = exc.code if isinstance(exc.code, int) else 1 if exc.code else 0
    except Exception:
        import traceback
        traceback.print_exc()
        _code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(_code)
