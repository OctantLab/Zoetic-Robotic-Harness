"""M01 run lifecycle, pairwise queue scheduler, M03 round coordinator, and M13 experience extractor."""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any, Callable, Mapping
import uuid

from zoetic import ZRH_VERSION
from zoetic.request_context import hold_path, quota_blocked
from zoetic.protocol import (
    PairwiseLockViolation,
    RobotBackend,
    RunConfig,
    SimInspector,
    verify_pairwise_suite,
)
from zoetic import network_timing
from zoetic.storage import (
    DATA_MOUNT,
    IPC_ROOT,
    RunDB,
    WORKSPACE_ROOT,
    allocate_run_dir,
    verify_test_storage,
    write_json_atomic,
)
from zoetic import viewer
from zoetic.agent_host import PolicyDriverError
from zoetic.prompts import build_round_inputs

REQUIRED_RECEIPT_FIELDS = (
    "action_id",
    "tool",
    "arm",
    "stop_reason",
    "planned_path_kind",
    "ticks_executed",
    "sim_seconds",
    "physics_step_start",
    "physics_step_end",
    "measurement_source",
)

_VEC_RE = re.compile(
    r"(?:[\[\(]\s*[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?:\s*,\s*[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?){1,6}\s*[\]\)])"
)
_AXIS_NUM_RE = re.compile(
    r"\b(?:x|y|z|qx|qy|qz|qw|pos_x|pos_y|pos_z|px|py|pz)\s*[:=]\s*[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?\s*(?:m|mm|cm|rad)?",
    re.IGNORECASE,
)


def _current_git_commit() -> str | None:
    for repo in (Path(__file__).resolve().parent.parent, WORKSPACE_ROOT):
        if (repo / ".git").exists():
            try:
                out = subprocess.check_output(
                    ["git", "-C", str(repo), "rev-parse", "HEAD"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                ).strip()
                if out:
                    return out
            except Exception:
                continue
    return None


def _collect_experience_cards_manifest(cards_dir: str | None) -> dict[str, Any] | None:
    if not cards_dir:
        return None
    root = Path(cards_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"experience_cards_dir does not exist: {root}")
    import hashlib

    files: list[dict[str, Any]] = []
    for p in sorted(root.rglob("*")):
        if p.is_file():
            raw = p.read_bytes()
            files.append({
                "path": str(p.relative_to(root)),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(raw),
            })
    return {"dir": str(root.resolve()), "file_count": len(files), "files": files}


class _GPULease:
    """Per-run or global GPU flock + VRAM floor guard (skipped for injected test backends)."""

    def __init__(self, config: RunConfig, run_id: str, *, skip: bool) -> None:
        self.config = config
        self.run_id = run_id
        self.skip = skip
        self._fd: int | None = None
        self.info: dict[str, Any] = {"skipped": skip}

    def __enter__(self) -> dict[str, Any]:
        if self.skip:
            self.info = {"skipped": True, "reason": "injected_backend_factory"}
            return self.info
        IPC_ROOT.mkdir(parents=True, exist_ok=True, mode=0o700)
        lock_name = f"gpu-{self.run_id}.lock" if self.config.parallel else "gpu-global.lock"
        lock_path = IPC_ROOT / lock_name
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            flags = fcntl.LOCK_EX | (fcntl.LOCK_NB if self.config.parallel else 0)
            fcntl.flock(fd, flags)
            min_free_mib = int(os.environ.get("ZOETIC_MIN_GPU_FREE_MIB", "1024"))
            raw = subprocess.check_output(
                ["nvidia-smi", "--id=0", "--query-gpu=memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
                text=True,
                timeout=10,
            ).strip()
            total_mib, used_mib, free_mib = [int(x.strip()) for x in raw.splitlines()[0].split(",")]
            if free_mib < min_free_mib:
                raise RuntimeError(f"Insufficient GPU VRAM: {free_mib} MiB < {min_free_mib} MiB")
            self._fd = fd
            self.info = {
                "skipped": False,
                "lock_path": str(lock_path),
                "parallel": self.config.parallel,
                "memory_mib": {"total": total_mib, "used": used_mib, "free": free_mib, "floor": min_free_mib},
            }
            return self.info
        except BaseException:
            os.close(fd)
            raise

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._fd is not None:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = None


def _signal_state(run_dir: Path, state: str, run_id: str, **extra: Any) -> None:
    payload = {"state": state, "run_id": run_id, "pid": os.getpid(), "unix_s": round(time.time(), 3), **extra}
    write_json_atomic(run_dir / "runtime/state.json", payload)
    ready_file = os.environ.get("ZOETIC_READY_FILE")
    if ready_file:
        write_json_atomic(Path(ready_file), payload)


def _strip_3d_coordinates(value: Any) -> str:
    if value is None:
        return ""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = _VEC_RE.sub("<坐标已省略>", text)
    text = _AXIS_NUM_RE.sub("<坐标值已省略>", text)
    return text.strip()


def _extract_receipt(result: Any) -> dict[str, Any] | None:
    if not isinstance(result, dict):
        return None
    if "action_id" in result and "stop_reason" in result:
        return result
    for key in ("receipt", "action_receipt"):
        sub = result.get(key)
        if isinstance(sub, dict) and "action_id" in sub and "stop_reason" in sub:
            return sub
    return None


def _summarize_execution(tool_calls: list[dict[str, Any]], tool_results: list[dict[str, Any]]) -> tuple[str, str, str]:
    if not tool_calls:
        return "无运动策略", "无工具调用", "未执行动作"
    strategies: list[str] = []
    methods: list[str] = []
    outcomes: list[str] = []
    for tc, tr in zip(tool_calls, tool_results):
        name = str(tc.get("name") or tr.get("tool") or "unknown")
        args = tc.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                args = {}
        arm = args.get("arm") if isinstance(args, dict) else None
        methods.append(f"{name}(arm={arm})" if arm else name)
        receipt = _extract_receipt(tr.get("result") if "result" in tr else tr)
        if receipt:
            strategies.append(str(receipt.get("planned_path_kind") or name))
            outcomes.append(
                f"{name}:{receipt.get('stop_reason')}(ticks={receipt.get('ticks_executed')},sim_s={receipt.get('sim_seconds')})"
            )
        elif tr.get("ok") is False:
            outcomes.append(f"{name}:failed({tr.get('error') or (tr.get('result') or {}).get('error') or 'error'})")
        elif tr.get("error"):
            outcomes.append(f"{name}:error({tr.get('error')})")
        elif isinstance(tr.get("result"), dict) and isinstance(tr["result"].get("action_receipts"), list):
            rcpts = tr["result"]["action_receipts"]
            if rcpts:
                stops = ",".join(str(r.get("stop_reason") or "ok") for r in rcpts[:6])
                suffix = ",..." if len(rcpts) > 6 else ""
                outcomes.append(f"{name}:ok({len(rcpts)} actions: {stops}{suffix})")
            else:
                outcomes.append(f"{name}:ok")
        else:
            outcomes.append(f"{name}:ok")
    return (
        ", ".join(dict.fromkeys(strategies)) or "感知或查询",
        ", ".join(methods),
        "; ".join(outcomes),
    )


def _build_experience_record(
    config: RunConfig,
    turn: int,
    instruction: str,
    report: dict[str, Any],
    tool_calls: list[dict[str, Any]],
    tool_results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build 8-item coordinate-free experience record for M13 dataset construction."""
    strategy, method, outcome = _summarize_execution(tool_calls, tool_results)
    situation = _strip_3d_coordinates(report.get("observation"))
    task_goal = _strip_3d_coordinates(report.get("target") or instruction)
    subtask = _strip_3d_coordinates(report.get("next_action") or method)
    target_state = _strip_3d_coordinates(report.get("target_state"))
    constraints = _strip_3d_coordinates(
        report.get("constraints")
        or report.get("uncertainty")
        or f"robot={config.robot}, info_mode={config.info_mode}, depth_enabled={config.depth_enabled}"
    )
    motion_strategy = _strip_3d_coordinates(report.get("judgement") or strategy)
    execution_method = _strip_3d_coordinates(method)
    observed_outcome = _strip_3d_coordinates(
        f"{outcome}; self_report={report.get('previous_result')}" if report.get("previous_result") else outcome
    )
    return {
        "round_idx": turn,
        "task": config.task,
        "robot": config.robot,
        "info_mode": config.info_mode,
        "situation": situation or "不知道",
        "task_goal": task_goal or "不知道",
        "subtask": subtask or "空缺",
        "target_state": target_state or "不知道",
        "constraints": constraints or "不知道",
        "motion_strategy": motion_strategy or "不知道",
        "execution_method": execution_method or "空缺",
        "observed_outcome": observed_outcome or "不知道",
    }


def _tool_schema_props(defs: list[dict[str, Any]], name: str) -> set[str]:
    for d in defs:
        fn = d.get("function") if isinstance(d.get("function"), dict) else d
        if fn.get("name") == name:
            params = fn.get("parameters") or {}
            props = params.get("properties") or {}
            return set(props.keys())
    return set()


def _verify_receipt_fields(receipt: dict[str, Any] | None, label: str) -> dict[str, Any]:
    if not receipt:
        return {"ok": False, "label": label, "missing_fields": list(REQUIRED_RECEIPT_FIELDS)}
    missing = [k for k in REQUIRED_RECEIPT_FIELDS if k not in receipt or receipt[k] is None]
    return {"ok": not missing, "label": label, "missing_fields": missing, "action_id": receipt.get("action_id")}


def _run_acceptance(tools: Any, backend: RobotBackend, db: RunDB, *, inspect_public: bool = False) -> dict[str, Any]:
    """Host-driven model-free acceptance suite using only public sensor/kinematic tools."""
    defs = tools.definitions()
    checks: dict[str, Any] = {}

    obs = tools.ensure_fresh_observation()
    checks["observation"] = {"ok": bool(obs and (obs.get("obs_id") or obs.get("images") or obs.get("cameras"))), "obs_id": (obs or {}).get("obs_id")}

    state_res = tools.invoke("robot_state", {}, round_idx=0)
    proprio = backend.read_proprio() or {}
    ee_map = state_res.get("end_effectors") or proprio.get("end_effectors") or {}
    arm = "left" if "left" in ee_map else (next(iter(ee_map), "left"))
    arm_state = ee_map.get(arm) or {}
    pose = list(arm_state.get("pose_xyz_xyzw") or [0.0, 0.25, 0.90, 0.0, 1.0, 0.0, 0.0])
    xyz = [float(pose[0]), float(pose[1]), float(pose[2])]
    checks["robot_state"] = {"ok": isinstance(state_res, dict) and not state_res.get("error"), "arm": arm, "pose_xyz_xyzw": pose}

    kin_props = _tool_schema_props(defs, "kinematics_check")
    kin_args: dict[str, Any] = {}
    if not kin_props or "arm" in kin_props:
        kin_args["arm"] = arm
    if "pose_xyz_xyzw" in kin_props:
        kin_args["pose_xyz_xyzw"] = pose
    elif "target_pose_xyz_xyzw" in kin_props:
        kin_args["target_pose_xyz_xyzw"] = pose
    elif "xyz" in kin_props:
        kin_args["xyz"] = xyz
    else:
        kin_args["position_m"] = xyz
    if "orientation_xyzw" in kin_props:
        kin_args["orientation_xyzw"] = pose[3:7]
    kin_res = tools.invoke("kinematics_check", kin_args, round_idx=0)
    checks["kinematics_check"] = {"ok": isinstance(kin_res, dict) and not kin_res.get("error"), "result": kin_res}

    proj_props = _tool_schema_props(defs, "project_camera")
    cam_name = "top"
    if isinstance(obs, dict):
        cams = obs.get("cameras") or obs.get("images")
        if isinstance(cams, dict) and cams:
            cam_name = next(iter(cams))
    proj_args: dict[str, Any] = {}
    if not proj_props or "camera" in proj_props:
        proj_args["camera"] = cam_name
    elif "camera_id" in proj_props:
        proj_args["camera_id"] = cam_name
    if "points_world" in proj_props:
        proj_args["points_world"] = [xyz]
    elif "point_world" in proj_props:
        proj_args["point_world"] = xyz
    elif "xyz" in proj_props:
        proj_args["xyz"] = xyz
    else:
        proj_args["position_m"] = xyz
    proj_res = tools.invoke("project_camera", proj_args, round_idx=0)
    checks["project_camera"] = {"ok": isinstance(proj_res, dict) and not proj_res.get("error"), "result": proj_res}

    move_props = _tool_schema_props(defs, "move_line")
    target_xyz = [xyz[0], xyz[1], xyz[2] + 0.01]
    target_pose = target_xyz + pose[3:7]
    move_args: dict[str, Any] = {}
    if not move_props or "arm" in move_props:
        move_args["arm"] = arm
    if "pose_xyz_xyzw" in move_props:
        move_args["pose_xyz_xyzw"] = target_pose
    elif "target_pose_xyz_xyzw" in move_props:
        move_args["target_pose_xyz_xyzw"] = target_pose
    elif "target_xyz" in move_props:
        move_args["target_xyz"] = target_xyz
    elif "xyz" in move_props:
        move_args["xyz"] = target_xyz
    else:
        move_args["position_m"] = target_xyz
    if "orientation_xyzw" in move_props:
        move_args["orientation_xyzw"] = pose[3:7]
    move_res = tools.invoke("move_line", move_args, round_idx=0)
    move_rcpt = _extract_receipt(move_res)
    checks["move_line"] = {
        **_verify_receipt_fields(move_rcpt, "move_line"),
        "stop_reason": (move_rcpt or {}).get("stop_reason"),
    }

    grip_props = _tool_schema_props(defs, "gripper")
    grip_checks = {}
    for label, width in (("open", 0.06), ("close", 0.01)):
        if "targets_width_m" in grip_props:
            g_args: dict[str, Any] = {"targets_width_m": {arm: width}}
        elif "targets" in grip_props:
            g_args = {"targets": {arm: width}}
        else:
            g_args = {"arm": arm, "width_m": width}
        g_res = tools.invoke("gripper", g_args, round_idx=0)
        g_rcpt = _extract_receipt(g_res)
        grip_checks[label] = {
            **_verify_receipt_fields(g_rcpt, f"gripper_{label}"),
            "stop_reason": (g_rcpt or {}).get("stop_reason"),
        }
    checks["gripper"] = {
        "ok": grip_checks["open"]["ok"] and grip_checks["close"]["ok"],
        **grip_checks,
    }
    if inspect_public:
        from zoetic.scene_info import check_public_contract
        checks["public_contract"] = check_public_contract(tools, obs)
        from zoetic.task_physics import startup_contact_fixture
        config = db.get_meta("config")
        if startup_contact_fixture(config["task"], config["eval_seed"], config["layout_id"], config["robot"], config["physics_device"]):
            checks["task_contact_recording"] = db.get_meta("task_contact_precheck") or {
                "ok": False, "reason": "required startup contact receipt unavailable"
            }
    all_ok = all(bool(v.get("ok")) for v in checks.values())
    report = {"passed": all_ok, "checks": checks}
    db.set_meta("acceptance_results", report)
    return report


def _parse_tool_call(raw_call: Any) -> tuple[str, dict[str, Any] | None, str | None]:
    if not isinstance(raw_call, dict):
        return "<invalid>", None, f"tool_call must be object, got {type(raw_call).__name__}"
    name = raw_call.get("name")
    if not isinstance(name, str) or not name.strip():
        return "<missing>", None, "tool_call missing valid 'name'"
    raw_args = raw_call.get("arguments", raw_call.get("args", {}))
    if raw_args is None:
        return name, {}, None
    if isinstance(raw_args, dict):
        return name, raw_args, None
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
        except json.JSONDecodeError as exc:
            return name, None, f"malformed JSON arguments: {exc}"
        if not isinstance(parsed, dict):
            return name, None, f"arguments JSON must decode to object, got {type(parsed).__name__}"
        return name, parsed, None
    return name, None, f"arguments must be dict or JSON string, got {type(raw_args).__name__}"


def _run_model_loop(
    cfg: RunConfig,
    run_dir: Path,
    db: RunDB,
    backend: RobotBackend,
    tools: Any,
    driver: Any,
) -> tuple[str, int, float, dict[str, Any] | None]:
    defs = tools.definitions()
    instruction = backend.task_instruction()
    previous_feedback: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    cumulative_model_own_s = 0.0
    rounds_executed = 0
    stop_reason = "max_rounds_reached"
    final_self_check: dict[str, Any] | None = None
    consecutive_driver_errors = 0
    round_driver_errors: list[dict[str, Any]] = []
    max_consecutive_driver_errors = 3

    for turn in range(cfg.max_rounds):
        if cfg.policy_time_limit_s is not None and cumulative_model_own_s >= cfg.policy_time_limit_s:
            stop_reason = "policy_time_limit"
            break
        budget = backend.budget() or {}
        ticks_used = budget.get("ticks_used")
        ticks_allowed = budget.get("ticks_allowed", cfg.task_time_limit_ticks)
        if not cfg.run_all_rounds and ticks_allowed is not None and ticks_used is not None and ticks_used >= ticks_allowed:
            stop_reason = "task_tick_budget"
            break

        started_s = time.time()
        obs_packet = tools.ensure_fresh_observation()
        obs_id = obs_packet.get("obs_id") if isinstance(obs_packet, dict) else None
        images = []
        for camera in (obs_packet.get("cameras") or {}).values():
            if not isinstance(camera, dict) or not camera.get("rgb_path"):
                continue
            public_obs = (run_dir / "public/observations").resolve()
            image_path = (run_dir / camera["rgb_path"].lstrip("/")).resolve()
            if not image_path.is_relative_to(public_obs) or not image_path.is_file():
                raise ValueError("invalid observation attachment path")
            images.append(image_path)

        def inputs(restarted: bool = False):
            return build_round_inputs(
                cfg, task_instruction=instruction, round_idx=turn, latest_observation=obs_packet,
                previous_tool_results=previous_feedback, available_tools=defs,
                ticks_used=ticks_used or 0, ticks_allowed=ticks_allowed,
                earlier_rounds=history[:-1] if not restarted else history,
                image_paths=images, conversation_continued=driver.has_active_conversation(),
                conversation_restarted=restarted,
            )

        system, user, images = inputs()
        rounds_executed += 1
        attempt_start = time.monotonic()
        try:
            result = driver.run_round(round_idx=turn, system_prompt=system, user_prompt=user,
                                      image_paths=images, rebuild_on_restart=lambda: inputs(True))
        except Exception as exc:
            elapsed = max(0.0, time.monotonic() - attempt_start)
            is_driver_err = isinstance(exc, PolicyDriverError)
            if is_driver_err:
                own_s, wait_s, reason = exc.model_own_s, exc.reply_wait_s, exc.reason
            else:
                own_s, wait_s, reason = elapsed, elapsed, type(exc).__name__
            cumulative_model_own_s += own_s
            consecutive_driver_errors += 1
            round_driver_errors.append({"round_idx": turn, "reason": reason, "model_own_s": round(own_s, 3)})
            db.set_meta("policy_round_errors", round_driver_errors)
            err_feedback = [{"tool": "<round_driver>", "ok": False, "error": reason}]
            db.record_round(round_idx=turn, started_unix_s=started_s, finished_unix_s=time.time(),
                            model_own_s=own_s, reply_wait_s=wait_s, obs_id=obs_id,
                            report={"driver_error": reason}, tool_calls=[], tool_results=err_feedback)
            history.append({
                "round_idx": turn,
                "tools": "<round_driver>",
                "outcomes": f"<round_driver>:failed({reason})",
                "goal": "",
            })
            write_json_atomic(run_dir / "public/history" / f"round-{turn:03d}.json", {
                "round": turn, "obs_id": obs_id, "report": {"driver_error": reason}, "tool_calls": [],
                "tool_results": err_feedback,
            })
            previous_feedback = err_feedback
            unrecoverable = reason == "minimax_quota_2056" or (not is_driver_err) or any(m in reason for m in ("binary_unavailable", "upstream_delivery_unknown", "upstream_model_mismatch", "minimax_key_unavailable"))
            if unrecoverable or consecutive_driver_errors >= max_consecutive_driver_errors:
                db.set_meta("policy_error", {"reason": reason, "round_idx": turn})
                stop_reason = "policy_driver_failed"
                break
            if cfg.policy_time_limit_s is not None and cumulative_model_own_s >= cfg.policy_time_limit_s:
                stop_reason = "policy_time_limit"
                break
            continue

        consecutive_driver_errors = 0
        report = result.output.get("report", {})
        reply_error = result.output.get("error")
        if reply_error:
            report = {"driver_error": reply_error, "detail": result.output.get("detail")}
        raw_calls = result.output.get("tool_calls", [])
        model_own_s, reply_wait_s = result.model_own_s, result.reply_wait_s
        cumulative_model_own_s += model_own_s

        tool_results: list[dict[str, Any]] = []
        if reply_error:
            tool_results.append({"tool": "<reply>", "ok": False, "error": reply_error, "detail": result.output.get("detail")})
        had_prior_exception = bool(reply_error)
        out_of_time = cfg.policy_time_limit_s is not None and cumulative_model_own_s >= cfg.policy_time_limit_s
        for call_index, raw_call in enumerate(raw_calls):
            if out_of_time:
                tool_results.append({"tool": raw_call.get("name"), "ok": False, "error": "not_executed"})
                continue
            name, parsed_args, parse_err = _parse_tool_call(raw_call)
            if parse_err is not None or parsed_args is None:
                had_prior_exception = True
                tool_results.append({"tool": name, "ok": False, "error": parse_err})
                continue
            if name == "finish_episode" and call_index != len(raw_calls) - 1:
                tool_results.append({"tool": name, "ok": False, "accepted": False, "error": "pending_tool_calls"})
                had_prior_exception = True
                continue
            if name == "finish_episode" and had_prior_exception:
                tool_results.append({
                    "tool": "finish_episode",
                    "ok": False,
                    "accepted": False,
                    "error": "earlier_tool_incomplete",
                })
                continue
            try:
                res = tools.invoke(name, parsed_args, round_idx=turn)
                ok = not (isinstance(res, dict) and res.get("ok") is False)
                had_prior_exception |= not ok
                tool_results.append({"tool": name, "ok": ok, "result": res})
            except Exception as exc:
                had_prior_exception = True
                tool_results.append({"tool": name, "ok": False, "error": f"{type(exc).__name__}: {exc}"})

        finished_s = time.time()
        db.record_round(
            round_idx=turn,
            started_unix_s=started_s,
            finished_unix_s=finished_s,
            model_own_s=model_own_s,
            reply_wait_s=reply_wait_s,
            obs_id=obs_id,
            report=report,
            tool_calls=raw_calls,
            tool_results=tool_results,
        )
        if cfg.experience_records:
            exp = _build_experience_record(cfg, turn, instruction, report, raw_calls, tool_results)
            db.record_experience(turn, exp)

        _, methods_str, outcomes_str = _summarize_execution(raw_calls, tool_results)
        history.append({
            "round_idx": turn,
            "tools": methods_str,
            "outcomes": outcomes_str,
            "goal": _strip_3d_coordinates(report.get("target") or ""),
        })
        write_json_atomic(run_dir / "public/history" / f"round-{turn:03d}.json", {
            "round": turn, "obs_id": obs_id, "report": report, "tool_calls": raw_calls,
            "tool_results": tool_results,
        })
        previous_feedback = tool_results

        if cfg.policy_time_limit_s is not None and cumulative_model_own_s >= cfg.policy_time_limit_s:
            stop_reason = "policy_time_limit"
            break
        if tools.finish_declared():
            stop_reason = "model_declared_finished"
            final_self_check = {key: report.get(key) for key in ("target", "target_state", "previous_step_check", "uncertainty")}
            fin_payload = getattr(tools, "finish_payload", None)
            if isinstance(fin_payload, Mapping):
                for k, v in fin_payload.items():
                    if v is not None:
                        final_self_check[k] = v
            break

    return stop_reason, rounds_executed, cumulative_model_own_s, final_self_check


def execute_run(
    config: RunConfig,
    *,
    backend_factory: Callable[[RunConfig, Path, RunDB], tuple[Any, ...]] | None = None,
    driver_factory: Callable[[RunConfig, Path, RunDB], Any] | None = None,
    base_data_root: Path | None = None,
) -> dict[str, Any]:
    """Execute one isolated Zoetic v2 run across settle_check, acceptance, smoke, or formal modes."""
    cfg = config.validated()
    if base_data_root is not None and (backend_factory is not None and cfg.mode != "qualification"):
        storage_info = {"fixture_root": str(base_data_root)}
    else:
        storage_info = verify_test_storage()
        if quota_blocked(cfg, DATA_MOUNT):
            raise RuntimeError("minimax_quota_2056: " + str(hold_path(DATA_MOUNT)))
        if base_data_root is not None and not Path(base_data_root).resolve().is_relative_to(DATA_MOUNT):
            raise ValueError("production output must be within the verified Test container")
    run_id, run_dir = allocate_run_dir(cfg.task, cfg.mode, base_root=base_data_root)
    db = RunDB(run_dir / "run.db")
    if cfg.model == "MiniMax-M4" and "fixture_root" not in storage_info:
        db.quota_root = DATA_MOUNT
    backend: RobotBackend | None = None
    collection_ticket = None
    _signal_state(run_dir, "initializing", run_id)

    try:
        db.set_meta("zrh_version", ZRH_VERSION)
        db.set_meta("run_id", run_id)
        db.set_meta("config", cfg.as_dict())
        from zoetic.admission import _working_tree_provenance, qualify, require_qualification, stage_robot
        start_provenance = _working_tree_provenance(Path(__file__).resolve().parents[1])
        db.set_meta("source_provenance", start_provenance)
        db.set_meta("git_commit", start_provenance["git_commit"] or _current_git_commit())
        db.set_meta("source_clean", not start_provenance["dirty"])
        if backend_factory is None and cfg.mode != "qualification":
            from zoetic.benchmark import layout_digest
            db.set_meta("layout_sha256", layout_digest(cfg.task, cfg.eval_seed, cfg.layout_id))
        db.set_meta("storage_verification", storage_info)
        cards_manifest = _collect_experience_cards_manifest(cfg.experience_cards_dir)
        if cards_manifest is not None:
            db.set_meta("experience_cards_manifest", cards_manifest)

        if cfg.mode == "qualification":
            summary = qualify(cfg, run_dir, db)
            write_json_atomic(run_dir / "summary.json", summary)
            _signal_state(run_dir, "finished", run_id, stop_reason=summary["stop_reason"])
            return summary
        if cfg.mode in ("smoke", "formal"):
            db.set_meta("qualification", require_qualification(cfg))
        if backend_factory is None and driver_factory is None:
            from zoetic.collection_v1 import start, VERSIONS
            collection_ticket = start(run_dir, DATA_MOUNT, version=VERSIONS[1], mode=cfg.mode,
                                      direct_scene_start=(cfg.mode == "formal"),
                                      commit=db.get_meta("git_commit"), clean=db.get_meta("source_clean"),
                                      register_batch=bool(cfg.collection_batch), batch_id=cfg.collection_batch)
        if backend_factory is None:
            db.set_meta("robot_public_design", stage_robot(cfg.robot, run_dir / "public/robot"))

        with _GPULease(cfg, run_id, skip=(backend_factory is not None)) as gpu_info:
            db.set_meta("gpu_lease", gpu_info)

            from zoetic.kinematics import RobotKinematics
            from zoetic.tools import ToolBox

            kin = RobotKinematics(cfg.robot)
            if backend_factory is not None:
                created = backend_factory(cfg, run_dir, db)
                if len(created) == 3:
                    backend, inspector, startup_manifest = created
                else:
                    backend, inspector = created
                    startup_manifest = {"backend": type(backend).__name__}
            else:
                from zoetic.sim_robodojo import create_sim_session
                backend, inspector, startup_manifest = create_sim_session(cfg, run_dir, db)

            db.set_meta("startup_manifest", startup_manifest)
            tools = ToolBox(cfg, run_dir, db, backend, kin, inspector=inspector)
            _signal_state(run_dir, "running", run_id, mode=cfg.mode)

            rounds_executed = 0
            cumulative_model_own_s = 0.0
            final_self_check: dict[str, Any] | None = None
            acceptance_report: dict[str, Any] | None = None

            if cfg.mode == "settle_check":
                obs = tools.ensure_fresh_observation()
                db.set_meta("settle_check", {
                    "obs_id": (obs or {}).get("obs_id") if isinstance(obs, dict) else None,
                    "clock": backend.clock(),
                    "proprio_keys": sorted((backend.read_proprio() or {}).keys()),
                })
                stop_reason = "settle_check_complete"
            elif cfg.mode == "acceptance":
                acceptance_report = _run_acceptance(tools, backend, db, inspect_public=(backend_factory is None))
                stop_reason = "acceptance_passed" if acceptance_report["passed"] else "acceptance_failed"
            else:
                if driver_factory is not None:
                    driver = driver_factory(cfg, run_dir, db)
                else:
                    from zoetic.agent_host import create_policy_driver
                    driver = create_policy_driver(cfg, run_dir, db)
                try:
                    stop_reason, rounds_executed, cumulative_model_own_s, final_self_check = _run_model_loop(
                        cfg, run_dir, db, backend, tools, driver
                    )
                finally:
                    driver.close()

            flush_info = inspector.flush_recordings()
            eval_readout = inspector.evaluate_four_way(
                model_declared_finished=tools.finish_declared(),
                model_final_self_check=final_self_check,
            )
            db.set_meta("flush_recordings", flush_info)
            db.set_meta("eval_readout", eval_readout.as_dict())
            model_timing = network_timing.summarize(db)
            db.set_meta("run_outcome", {
                "stop_reason": stop_reason,
                "rounds_executed": rounds_executed,
                "cumulative_model_own_s": round(cumulative_model_own_s, 3),
                **model_timing,
                "clock": backend.clock(),
            })

            arm_activity = viewer.summarize_arm_activity([json.loads(r[0]) for r in db.conn.execute("SELECT receipt_json FROM actions ORDER BY seq ASC").fetchall()])
            arm_activity_summary = {k: v for k, v in arm_activity.items() if k != "timeline"}
            db.set_meta("arm_activity", arm_activity_summary)
            viewer_paths = viewer.generate_run_report(run_dir, db)
            summary: dict[str, Any] = {
                "run_id": run_id,
                "run_dir": str(run_dir),
                "task": cfg.task,
                "mode": cfg.mode,
                "stop_reason": stop_reason,
                "rounds_executed": rounds_executed,
                "cumulative_model_own_s": round(cumulative_model_own_s, 3),
                **model_timing,
                "arm_activity": arm_activity_summary,
                "token_summary": db.token_summary(),
                "request_context": db.request_context(),
                "zrh_version": ZRH_VERSION,
                "eval_readout": eval_readout.as_dict(),
                "viewer": viewer_paths,
            }
            if acceptance_report is not None:
                summary["acceptance_results"] = acceptance_report
            write_json_atomic(run_dir / "summary.json", summary)
            _signal_state(run_dir, "collecting" if collection_ticket else "finished", run_id, stop_reason=stop_reason)
            return summary
    except BaseException as exc:
        _signal_state(run_dir, "failed", run_id, error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if backend is not None:
            try:
                backend.close()
            except Exception:
                pass
        if collection_ticket:
            from zoetic.admission import _working_tree_provenance
            end_prov = _working_tree_provenance(Path(__file__).resolve().parents[1])
            db.set_meta("source_provenance_end", end_prov)
            db.set_meta(
                "source_unchanged_at_end",
                end_prov["git_commit"] == collection_ticket["commit"]
                and end_prov["working_tree_sha256"] == start_provenance["working_tree_sha256"],
            )
        db.close()
        if collection_ticket:
            from zoetic.collection_run import finish
            try:
                finish(run_dir, DATA_MOUNT)
            except Exception as exc:
                _signal_state(run_dir, "failed", run_id, error=f"collection: {exc}")
                raise
            if (run_dir / "summary.json").is_file():
                _signal_state(run_dir, "finished", run_id, stop_reason=summary["stop_reason"])


def _read_worker_state(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("state")
    except Exception:
        return None


def run_pairwise_queue(
    configs: list[RunConfig],
    *,
    vary_axis: str,
    max_parallel: int = 2,
    base_data_root: Path | None = None,
) -> dict[str, Any]:
    """Validate pairwise lock and schedule worker subprocesses, gating only until each enters running state."""
    if max_parallel < 1:
        raise ValueError(f"max_parallel must be >= 1; got {max_parallel}")
    from zoetic.benchmark import layout_digests
    suite_info = verify_pairwise_suite(configs, vary_axis=vary_axis, git_commit=_current_git_commit(), layout_hashes=layout_digests(configs))

    IPC_ROOT.mkdir(parents=True, exist_ok=True, mode=0o700)
    batch_dir = IPC_ROOT / f"queue-{uuid.uuid4().hex[:8]}"
    batch_dir.mkdir(parents=True, exist_ok=True, mode=0o700)

    active: list[tuple[int, subprocess.Popen[str], Path]] = []
    completed: list[dict[str, Any]] = []

    def _reap_finished() -> None:
        nonlocal active
        still: list[tuple[int, subprocess.Popen[str], Path]] = []
        for idx, proc, state_path in active:
            rc = proc.poll()
            if rc is not None:
                out, err = proc.communicate()
                completed.append({
                    "index": idx,
                    "returncode": rc,
                    "stdout": out,
                    "stderr": err,
                    "final_state": _read_worker_state(state_path),
                })
            else:
                still.append((idx, proc, state_path))
        active = still

    for idx, cfg in enumerate(configs):
        while len(active) >= max_parallel:
            _reap_finished()
            if len(active) >= max_parallel:
                time.sleep(0.05)

        if quota_blocked(cfg, DATA_MOUNT):
            completed.append({"index": idx, "returncode": None, "stdout": "",
                              "stderr": "minimax_quota_2056", "final_state": "paused"})
            continue
        cfg_path = batch_dir / f"worker-{idx}.config.json"
        state_path = batch_dir / f"worker-{idx}.state.json"
        write_json_atomic(cfg_path, cfg.validated().as_dict())
        cmd = [sys.executable, "-m", "zoetic", "run", "--config-json", str(cfg_path)]
        if base_data_root is not None:
            cmd.extend(["--base-data-root", str(base_data_root)])
        env = {**os.environ, "ZOETIC_READY_FILE": str(state_path)}
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        active.append((idx, proc, state_path))

        # Gate next launch only until child reaches 'running' (or exits early), zero hardcoded sleep(90).
        while proc.poll() is None:
            st = _read_worker_state(state_path)
            if st in ("running", "finished", "failed"):
                break
            time.sleep(0.05)

    while active:
        _reap_finished()
        if active:
            time.sleep(0.05)

    completed.sort(key=lambda r: r["index"])
    failed = [r for r in completed if r["returncode"] != 0]
    return {"suite": suite_info, "workers": completed, "all_succeeded": not failed}
