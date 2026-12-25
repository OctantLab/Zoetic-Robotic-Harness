"""Translate one freshly ticketed v0.6.1 run. Only host-owned records are inspected."""

from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from collection_v1 import BATCH, Record, VERSIONS, read, safe_file, egg_finding, previous_export


def _json(run, name):
    return read(safe_file(run, name)) if (run / name).is_file() else {}


def _blob(rec, event, folder):
    sha = event["blob"]["sha256"]
    if not re.fullmatch("[0-9a-f]{64}", sha):
        raise ValueError("invalid native audit digest")
    path = safe_file(rec.run, folder / "blobs" / sha)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha or len(data) != event["blob"]["bytes"]:
        raise ValueError("altered native audit blob")
    return data, path.relative_to(rec.run)


def _sessions(rec):
    result = defaultdict(list)
    run = rec.run
    for path in sorted((run / "private-cli-audit").glob("*/events.jsonl")):
        st = path.parent.relative_to(run)
        approved, batches = None, defaultdict(list)
        previous = "0" * 64
        with safe_file(run, path.relative_to(run)).open() as src:
            for seq, line in enumerate(src):
                try:
                    event = json.loads(line)
                except ValueError:
                    rec.gap(str(st), "原生审计流末尾不完整", hold=True)
                    break
                expected = event.pop("sha256")
                canonical = json.dumps(
                    event, ensure_ascii=False, sort_keys=True, separators=(",", ":")
                ).encode()
                if (
                    seq != event["seq"]
                    or hashlib.sha256(canonical).hexdigest() != expected
                    or event["previous"] != previous
                ):
                    raise ValueError("modified native audit event chain")
                previous = expected
                if event["kind"] == "native_approved_input":
                    approved = json.loads(_blob(rec, event, st)[0])
                num = event.get("context", {}).get("request_number")
                if isinstance(num, int):
                    batches[num].append(event)
        try:
            prompt = json.loads(approved["prompt"])
            turn = prompt["round"]
            if type(turn) is not int:
                raise ValueError("invalid round")
        except (TypeError, ValueError, KeyError):
            rec.gap(str(st), "审计会话缺少可绑定轮号的原始提示", hold=True)
            continue
        obs = (prompt.get("latest_observation") or {}).get("observation_id")
        result[turn].append((st, obs, batches))
    return result


def _request(rec, rnd, st, num, items, parent):
    by_kind = defaultdict(list)
    for e in items:
        by_kind[e["kind"]].append(e)
    rid = f"{st.name}-{num}"
    inp = by_kind["egress_intent"] or by_kind["native_gateway_received"]
    if not inp:
        rec.gap(rid, "宿主拒绝或未记录请求内容", hold=True)
        return parent
    body, path = _blob(rec, inp[0], st)
    start = inp[0]["time_ns"] / 1e9
    status = by_kind["native_response_status"]
    http = (
        json.loads(_blob(rec, status[0], st)[0]).get("status")
        if status and by_kind["egress_intent"]
        else None
    )
    tokens = by_kind["native_token_usage"]
    raw = json.loads(_blob(rec, tokens[-1], st)[0]) if tokens else {}
    usage = {
        k: raw.get(v)
        for k, v in zip(
            ("input", "cached_input", "output", "reasoning"),
            ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens"),
        )
    }
    chunks = by_kind["native_response_chunk"]
    output = None
    if chunks:
        # Preserve the exact wire response in one gzip member. Original chunk files continue to exist.
        dest = rec.run / "collection-evidence" / f"{rid}.response.gz"
        dest.parent.mkdir(mode=0o700, exist_ok=True)
        tmp = dest.with_suffix(".partial")
        with (
            tmp.open("wb") as file,
            gzip.GzipFile(fileobj=file, mode="wb", filename="", compresslevel=1, mtime=0) as out,
        ):
            for e in chunks:
                out.write(_blob(rec, e, st)[0])
        tmp.replace(dest)
        output = rec.ref(dest.relative_to(rec.run), fmt="gateway-stream-v1")
    terminal = by_kind["native_stream_terminal"]
    return rec.request(
        rnd,
        rid,
        json.loads(body or b"{}"),
        rec.ref(path, expected=inp[0]["blob"]["sha256"]),
        output,
        http,
        usage,
        parent,
        start=start,
        finish=terminal[-1]["time_ns"] / 1e9 if terminal else None,
        output_ok=bool(
            terminal and chunks and json.loads(_blob(rec, terminal[-1], st)[0]).get("state") == "completed"
        ),
    )


def _issued_action_ids(entry):
    """Only execution feedback and host-produced composite stages identify the issuing call."""
    from tool_registry import GROUPS
    name = entry.get("name")
    result = entry.get("result")
    if not isinstance(result, dict):
        return
    if GROUPS.get(name) == "motion" or name == "grasp_execute":
        receipt = result.get("action_result")
        if isinstance(receipt, dict) and isinstance(receipt.get("action_id"), str):
            yield receipt["action_id"]
    elif GROUPS.get(name) == "composite":
        for stage in result.get("stages") or []:
            if isinstance(stage, dict) and isinstance(stage.get("action_id"), str):
                yield stage["action_id"]


def action_origins(run, history):
    """Index exact IDs across rounds. Preserve distinct callers and nested call positions."""
    origins = defaultdict(list)
    lineage = _json(run, "private-tool-lineage.json")
    has_lineage = (run / "private-tool-lineage.json").is_file()
    for rnd, path in sorted(history.items()):
        hp = path.relative_to(run)
        frame = read(safe_file(run, hp))
        round_rows = {
            row["index"]: row
            for row in (lineage.get(str(rnd)) or [])
            if isinstance(row, dict) and type(row.get("index")) is int
        }
        for index, entry in enumerate(frame.get("tool_results", [])):
            result = entry.get("result") or {}
            direct = dict.fromkeys(_issued_action_ids(entry))
            host_row = round_rows.get(index) or {}
            host_direct = [
                aid
                for aid in (host_row.get("issued_action_ids") or [])
                if isinstance(aid, str)
            ]
            pid = result.get("program_id") if isinstance(result, dict) else None
            if not pid and isinstance(host_row.get("program_id"), str):
                pid = host_row["program_id"]
            if entry.get("name") == "run_program" and isinstance(pid, str) and re.fullmatch(r"[0-9a-f]{12}", pid):
                program = Path("program-runs") / pid / "record.json"
                if (run / program).is_file():
                    record = read(safe_file(run, program))
                    for sub, call in enumerate(record.get("calls", [])):
                        sub_host = [
                            aid
                            for aid in (call.get("issued_action_ids") or [])
                            if isinstance(aid, str)
                        ]
                        for aid in dict.fromkeys([*sub_host, *_issued_action_ids(call)]):
                            origins[aid].append((rnd, index, sub, str(program)))
            merged_direct = {}
            for aid in host_direct:
                merged_direct[aid] = str(hp) if aid in direct or not has_lineage else "private-tool-lineage.json"
            for aid in direct:
                merged_direct.setdefault(aid, str(hp))
            for aid, src in merged_direct.items():
                origins[aid].append((rnd, index, None, src))
    return origins


def _record_action(rec, item, path, rnd, parent, command_ref=None):
    aid = item["action_id"]
    refs = [rec.ref(path)]
    result_path = "action-results/" + aid + ".json"
    if (rec.run / result_path).is_file():
        refs.append(rec.ref(result_path))
    issued = rec.event(
        "action_command",
        "host_only",
        refs=[command_ref or refs[0]],
        parents=[parent],
        rnd=rnd,
        action=aid,
        unix=item.get("started_unix_s"),
    )
    return rec.event(
        "action_feedback",
        "host_only",
        refs=refs,
        parents=[issued],
        rnd=rnd,
        action=aid,
        unix=item.get("finished_unix_s"),
    )


def finish(run, mount, code=None, *, register_batch=False, batch_id=None):
    if register_batch and batch_id not in (None, BATCH):
        raise ValueError(f"unknown collection batch {batch_id}")
    run = Path(run).resolve()
    sealed = previous_export(run, mount)
    if sealed is not None:
        return sealed
    cfg = _json(run, "config.json")
    ticket = read(run / "collection-start.json")
    mode = ticket["mode"]
    config = dict(
        zrh_version=VERSIONS[0],
        source_commit=ticket["commit"],
        task=cfg["task"],
        layout=cfg["layout_id"],
        seed=cfg["eval_seed"],
        robot=cfg["robot"],
        model=cfg.get("policy_model") if mode in ("formal", "smoke") else None,
        information_mode="全信息可行性测试"
        if cfg.get("scene_truth_todos")
        else "空间坐标开放模式"
        if cfg.get("privileged_scene_info")
        else "仅传感器模式",
        physics_device=cfg["physics_device"],
        depth_enabled=cfg["depth_camera"],
    )
    rec = Record(run, config)
    config["launch_config_ref"] = rec.ref("config.json")
    rec.observations_from_packets()
    grouped = _sessions(rec) if mode in ("smoke", "formal") else {}
    actions = defaultdict(list)
    for path in sorted((run / "receipts").glob("action-*.json")):
        item = read(safe_file(run, path.relative_to(run)))
        actions[item["action_id"]].append((item, path.relative_to(run)))
    attempts = _json(run, "model-attempts.json")
    history = {int(p.stem.split("-")[-1]): p for p in (run / "public/history").glob("round-[0-9]*.json")}
    origins = action_origins(run, history)
    links = defaultdict(list)
    for aid, candidates in origins.items():
        if len(candidates) == 1 and len(actions.get(aid, ())) == 1:
            rnd, index, sub, source = candidates[0]
            links[rnd, index].append((aid, source))
    expected = set(attempts.get("rounds_started", [])) | set(grouped) | set(history)
    previous = rec.start_event
    for rnd in sorted(expected):
        sessions = sorted(
            grouped.get(rnd, []),
            key=lambda x: min((e["time_ns"] for v in x[2].values() for e in v), default=0),
        )
        obs = rec.observations.get(sessions[0][1]) if sessions else None
        records = [rec.ref(st / "events.jsonl") for st, _, _ in sessions]
        parent = rec.event("round_start", "host_only", refs=records, parents=[previous, obs], rnd=rnd)
        if not sessions:
            rec.gap(f"round-{rnd}/requests", "缺少原生请求与轮的绑定", hold=True)
        for st, _, requests in sessions:
            for number, events in sorted(requests.items()):
                parent = _request(rec, rnd, st, number, events, parent)
        call = run / "calls" / f"{rnd:03d}.json"
        if call.is_file():
            ref = rec.ref(call.relative_to(run))
            parent = rec.event("self_assessment", "host_only", refs=[ref], parents=[parent], rnd=rnd)
        if rnd in history:
            hp = history[rnd].relative_to(run)
            frame = read(safe_file(run, hp))
            href = rec.ref(hp)
            for index, entry in enumerate(frame.get("tool_results", [])):
                command = rec.event("tool_call", "host_only", refs=[href], parents=[parent], rnd=rnd)
                value = entry.get("result") or {}
                action_linked = False
                feedback = []
                for aid, source in links[rnd, index]:
                    item, path = actions.pop(aid)[0]
                    feedback.append(_record_action(rec, item, path, rnd, command, rec.ref(source)))
                    action_linked = True
                obs_id = (
                    (value.get("packet") or {}).get("observation_id")
                    if entry.get("name") == "observe" and isinstance(value, dict)
                    else None
                )
                if action_linked and isinstance(value, dict):
                    obs_id = value.get("observation_id") or obs_id
                observed = rec.observations.get(obs_id)
                if observed and observed != obs:
                    rec.events[observed]["parent_ids"].extend(feedback or [command])
                parent = rec.event(
                    "tool_result", "host_only", refs=[href], parents=[command, *feedback, observed], rnd=rnd
                )
        previous = parent
    for aid, extras in actions.items():
        ambiguous = len(origins.get(aid, ())) > 1 or len(extras) > 1
        for item, path in extras:
            _record_action(rec, item, path, None, rec.start_event)
        rec.gap(aid, "动作编号对应多个调用或回执，归属未知" if ambiguous else "回执可核验，但没有同一工具调用的动作编号")
    trial = _json(run, "trial-report.json") or _json(run, "acceptance-report.json")
    offline = _json(run, "private-offline-evaluation.json")
    reason = trial.get("termination")
    rec.result["termination"] = (
        "cancelled"
        if code in (-2, -15, 130, 143)
        else "runtime_error"
        if code not in (0, None) or not trial
        else "model_finished"
        if reason in ("policy_declaration", "model_stopped")
        else "limit_reached"
        if reason
        in (
            "model_call_budget",
            "budget_after_inflight_call",
            "new_call_time_budget",
            "native_action_budget_exhausted",
        )
        else "controller_finished"
    )
    declaration = _json(run, "control/policy-finish.json")
    if declaration:
        rec.ref("control/policy-finish.json")
        # Free text can declare smoke completion, failure or abandonment. Never infer a boolean.
        if isinstance(declaration.get("claimed_success"), bool):
            rec.result["self_report_met"] = declaration["claimed_success"]
        rec.stats.setdefault("findings", []).append(
            "模型结束声明 " + str(declaration.get("declaration", ""))[:500]
        )
    reward = offline.get("original_reward")
    if isinstance(reward, list) and len(reward) == 1:
        reward = reward[0]
    rec.result.update(
        original_reward=reward if type(reward) in (int, float) else None,
        within_original_limit=offline.get("met_within_original_tick_limit"),
        without_arms_home_met=(offline.get("task_sentence_readout") or {}).get("held"),
    )
    evaluation_refs = []
    if offline:
        evaluation_refs.append(rec.ref("private-offline-evaluation.json"))
    egg = {} if cfg.get("egg_events_only") else _json(run, "private-egg-audit/audit.json")
    if egg:
        if not egg.get("final"):
            rec.gap("egg_audit_final", "检测器尚未签发最终逐蛋核验", hold=True)
        stable, lid = egg.get("all_four_separate_and_stable"), (egg.get("lid") or {}).get("closed")
        rec.result["physical_goal_met"] = (
            (False if False in (stable, lid) else True if stable is True and lid is True else None)
            if egg.get("final")
            else None
        )
        ref = rec.ref("private-egg-audit/audit.json")
        evaluation_refs.append(ref)
        rec.stats.setdefault("findings", []).extend(
            egg_finding(row["egg"], row) for row in egg.get("four_eggs", [])
        )
    else:
        physical = offline.get("physical_task_readout") or {}
        if physical.get("method") == "visible_stack_surfaces_v1" and physical.get("available") is True:
            support = physical.get("support") or {}
            if physical.get("geometry_compatible") is False:
                rec.result["physical_goal_met"] = False
            elif (
                physical.get("geometry_compatible") is True
                and support.get("supported_each_step_with_open_grippers") is True
            ):
                rec.result["physical_goal_met"] = True
            rec.stats.setdefault("findings", []).append(
                "积木末态几何相容与逐步承托读数见原始物理核验，缺测保留未知。"
            )
        for name in ("physical_goal_met", "verified_stack", "physically_verified", "passed"):
            if physical.get("available") is True and type(physical.get(name)) is bool:
                rec.result["physical_goal_met"] = physical[name]
                break
    common = _json(run, "private-common-physics/audit.json")
    if cfg.get("task") in ("stack_blocks", "deposit_coin", "push_T"):
        rec.stats["common_state_passed"] = common.get("state_passed")
        rec.stats["common_action_and_state_passed"] = common.get("passed")
        if not common:
            rec.gap("common_physics", "本场缺少跨版本共同物理核验读数")
    if common:
        def status(value):
            return "通过" if value is True else "失败" if value is False else "未知"
        rec.stats.setdefault("findings", []).append(
            f"跨版本共同判据的物理终态{status(common.get('state_passed'))}，"
            f"主动动作与终态合并判断{status(common.get('passed'))}。"
        )
        for path in sorted((run / "private-common-physics").glob("*")):
            if path.is_file():
                evaluation_refs.append(rec.ref(path.relative_to(run)))
        for source in ("private-physics.jsonl.gz", "private-drive-diagnostics/source-contacts.jsonl.gz"):
            if (run / source).is_file():
                evaluation_refs.append(rec.ref(source))
    for directory in ("private-task-instruments", "private-fluid-readback"):
        for path in sorted((run / directory).glob("*")):
            if path.is_file() and path.suffix in (".npz", ".json"):
                evaluation_refs.append(rec.ref(path.relative_to(run)))
    rec.result["physical_evidence_ids"] = evaluation_refs
    if evaluation_refs:
        rec.event("offline_evaluation", "host_only", refs=evaluation_refs, parents=[previous])
    if mode in ("formal", "smoke") and not rec.usage:
        rec.gap("request_input", "没有可核验的实际模型输入", hold=True)
    timeline = run / "motion-timeline.jsonl"
    if (
        timeline.exists()
        and timeline.stat().st_size
        and not (run / "review-video/video-report.json").is_file()
    ):
        tool = Path(__file__).resolve().parent.parent / "tools/render_review_video.py"
        proc = subprocess.run([sys.executable, "-B", str(tool), str(run)], capture_output=True, text=True)
        if proc.returncode:
            rec.gap("review-video", "审阅视频生成失败", hold=True)
    for pattern in (
        "request.json",
        "trial-report.json",
        "acceptance-report.json",
        "motion-timeline.jsonl",
        "review-video/*.mp4",
        "review-video/*.json",
        "motion-frames/*.zip",
        "private-physics.jsonl.gz",
        "private-drive-diagnostics/*.gz",
        "private-drive-diagnostics/*.json",
        "private-recorder-index.json",
        "private-egg-audit/*.json",
        "private-egg-audit/*.npy",
        "private-egg-audit/*.gz",
        "private-egg-audit/*/*.gz",
        "private-egg-audit/batches/*.json",
    ):
        for path in sorted(run.glob(pattern)):
            rec.ref(path.relative_to(run))
    media = _json(run, "review-video/video-report.json")
    if media:
        cams = {
            row.get("camera")
            for row in media.get("videos", [])
            if row.get("fully_decoded") is True and row.get("duration_matches_timeline") is True
        }
        if cams != {"head", "left_wrist", "right_wrist"}:
            rec.gap("review-video", "三机位视频解码或仿真时长未通过", hold=True)
    if mode in ("smoke", "formal") and not media:
        rec.gap(
            "review-video", "缺少三机位视频覆盖回执", hold=timeline.exists() and timeline.stat().st_size > 0
        )
    if (
        (run / "admission-waiver.json").exists()
        or not ticket["clean"]
        or trial.get("source_unchanged") is False
    ):
        rec.gap("source", "源码在运行中改变、工作树有改动或准入证明被豁免", hold=True)
    last_obs_sim = max(
        (e["sim_s"] for e in rec.events.values() if e["kind"] == "observation" and e["sim_s"] is not None),
        default=None,
    )
    if last_obs_sim is not None:
        rec.stats.setdefault("findings", []).append(f"最后发布的观测位于仿真 {last_obs_sim:.3f} 秒。")
    rec.stats.update(
        model_s=trial.get("elapsed_model_s"),
        ticks=offline.get("private_steps_at_end"),
        sim_s=(trial.get("final_source_clock") or {}).get("simulation_seconds"),
        wall_s=time.time() - ticket["started_unix_s"],
    )
    if cfg.get("egg_events_only"):
        from egg_events_only import summarize
        summarize(rec, run)
    return rec.write(mount, stop_unix=time.time())
