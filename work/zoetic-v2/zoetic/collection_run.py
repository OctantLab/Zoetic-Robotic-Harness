"""Export one freshly ticketed ZRH v2.0.1 run from its sealed host database."""

from collections import defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import time
import zlib

from zoetic.collection_v1 import (
    CAMERAS,
    Record,
    VERSIONS,
    image_hashes,
    publish,
    read,
    safe_file,
    egg_finding,
    previous_export,
)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _bind_requests(db, rec):
    """Verify the original bytes and predecessor hash before labeling an input as sent."""
    previous = "0" * 64
    result = defaultdict(list)
    directory = rec.run / "collection-evidence"
    directory.mkdir(exist_ok=True, mode=0o700)
    for row in db.execute("SELECT * FROM model_requests ORDER BY seq"):
        request = zlib.decompress(row["req_blob"])
        response = zlib.decompress(row["resp_blob"])
        envelope = {
            k: row[k]
            for k in ("round_idx", "provider", "model", "http_status", "req_sha256", "resp_sha256")
        }
        envelope["prev"] = previous
        chain = _sha(json.dumps(envelope, sort_keys=True, separators=(",", ":")).encode())
        if (
            row["prev_chain_sha256"] != previous
            or chain != row["chain_sha256"]
            or _sha(request) != row["req_sha256"]
            or _sha(response) != row["resp_sha256"]
        ):
            raise ValueError("damaged model_requests row " + str(row["seq"]))
        previous = chain
        pointer = directory / f"request-{row['seq']:06d}.json"
        publish(
            pointer,
            {
                "database": "run.db",
                "table": "model_requests",
                "seq": row["seq"],
                "fields": ["req_blob", "resp_blob"],
                "compression": "zlib",
                "duration_s": row["duration_s"],
                "chain_sha256": chain,
                **envelope,
            },
        )
        usage = {
            k: row[v]
            for k, v in zip(
                ("input", "cached_input", "output", "reasoning"),
                ("input_tokens", "cached_tokens", "output_tokens", "reasoning_tokens"),
            )
        }
        keys = row.keys()
        if row["provider"] == "local_http":
            try:
                choices = json.loads(response).get("choices") or []
                complete = bool(choices and choices[0].get("finish_reason"))
            except (ValueError, AttributeError):
                complete = False
        else:
            complete = any(line.strip() == b"event: response.completed" for line in response.splitlines())
        item = dict(
            rid=f"request-{row['seq']}",
            body=None,
            images=list(image_hashes(json.loads(request))),
            ref=rec.ref(pointer.relative_to(rec.run)),
            http_status=row["http_status"],
            usage=usage,
            start=row["started_unix_s"] if "started_unix_s" in keys else None,
            finish=row["finished_unix_s"] if "finished_unix_s" in keys else None,
            output_ok=complete,
        )
        result[row["round_idx"]].append(item)
    for row in db.execute("SELECT id,round_idx FROM pending_model_requests ORDER BY id"):
        rec.gap(
            f"round-{row['round_idx']}/pending-{row['id']}",
            "请求内容已持久化，服务端收件和输出未知",
            hold=True,
        )
    return result


def _action_ids(value):
    if isinstance(value, dict):
        if isinstance(value.get("action_id"), str):
            yield value["action_id"]
        for v in value.values():
            yield from _action_ids(v)
    elif isinstance(value, list):
        for v in value:
            yield from _action_ids(v)


def _action(rec, row, parent, refs, rnd):
    item = json.loads(row["receipt_json"])
    aid = row["action_id"]
    command = rec.event("action_command", "host_only", refs=refs, parents=[parent], rnd=rnd, action=aid)
    return rec.event(
        "action_feedback",
        "host_only",
        refs=refs,
        parents=[command],
        rnd=rnd,
        action=aid,
        unix=item.get("finished_unix_s"),
        sim=item.get("sim_time_at_end_s"),
    )


def _video(rec, cfg):
    if not cfg.get("record_video"):
        rec.gap("videos", "启动项关闭了视频录制")
        return
    map_path = rec.run / "videos/video-time-map.json"
    if not map_path.is_file():
        rec.gap("videos", "缺少帧与仿真时间映射", hold=True)
        return
    rec.ref(map_path.relative_to(rec.run))
    mapping = read(map_path)
    for camera in CAMERAS:
        path = rec.run / "videos" / (camera + ".mp4")
        if not path.is_file():
            rec.gap("videos/" + camera, "缺少视频", hold=True)
            continue
        rec.ref(path.relative_to(rec.run))
        ranges = mapping["ranges"].get(camera, [])
        pos = 0
        for item in ranges:
            if (
                item["first_frame"] != pos
                or item["end_frame_exclusive"] <= pos
                or item.get("captured_sim_s") is None
            ):
                rec.gap("videos/" + camera, "逐帧时间覆盖不完整", hold=True)
            pos = item["end_frame_exclusive"]
        # Decode every frame, retain independent stream count. Encoder success alone does not prove coverage.
        from zoetic.sim_robodojo import FFMPEG_BIN, _ffmpeg_env

        ffprobe = str(Path(FFMPEG_BIN).with_name("ffprobe"))
        child = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=nb_read_frames",
                "-of",
                "csv=p=0",
                str(path),
            ],
            capture_output=True,
            text=True,
            env=_ffmpeg_env(),
        )
        if (
            pos <= 0
            or pos != mapping["frame_counts"].get(camera)
            or child.returncode
            or child.stderr.strip()
            or child.stdout.strip() != str(pos)
        ):
            rec.gap("videos/" + camera, "解码帧数与时间映射不一致", hold=True)


def finish(run, mount):
    run = Path(run).resolve()
    sealed = previous_export(run, mount)
    if sealed is not None:
        return sealed
    ticket = read(safe_file(run, "collection-start.json"))
    wal = run / "run.db-wal"
    if wal.exists() and wal.stat().st_size:
        raise ValueError("cannot attest run.db while evidence remains in its WAL")
    with closing(
        sqlite3.connect(safe_file(run, "run.db").as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        db.row_factory = sqlite3.Row
        meta = {row[0]: json.loads(row[1]) for row in db.execute("SELECT key,value_json FROM metadata")}
        cfg = meta["config"]
        names = (
            "config",
            "git_commit",
            "source_clean",
            "source_unchanged_at_end",
            "qualification",
            "layout_sha256",
            "storage_verification",
            "run_outcome",
            "raw_contact_recording",
            "eval_readout",
        )
        publish(run / "collection-runtime.json", {k: meta.get(k) for k in names})
        config = dict(
            zrh_version=VERSIONS[1],
            source_commit=ticket["commit"],
            task=cfg["task"],
            layout=cfg["layout_id"],
            seed=cfg["eval_seed"],
            robot=cfg["robot"],
            model=cfg["model"] if cfg["mode"] in ("formal", "smoke") else None,
            information_mode={
                "sensor_only": "仅传感器模式",
                "spatial_open": "空间坐标开放模式",
                "full_feasibility": "全信息可行性测试",
            }[cfg["info_mode"]],
            depth_enabled=cfg["depth_enabled"],
            physics_device=cfg["physics_device"],
        )
        rec = Record(run, config)
        common = rec.ref("collection-runtime.json")
        config["launch_config_ref"] = common
        source = rec.ref("run.db", fmt="zoetic-sqlite-v2")
        rec.observations_from_packets(wall_times=meta.get("observation_wall_times"))
        requests = _bind_requests(db, rec)
        rounds = {r["round_idx"]: r for r in db.execute("SELECT * FROM rounds ORDER BY round_idx")}
        actions = {row["action_id"]: row for row in db.execute("SELECT * FROM actions ORDER BY seq")}
        parent = rec.start_event
        for rnd in sorted(set(rounds) | set(requests)):
            row = rounds.get(rnd)
            history = run / "public/history" / f"round-{rnd:03d}.json"
            refs = [source, rec.ref(history.relative_to(run))] if history.is_file() else [source]
            obs = rec.observations.get(row["obs_id"]) if row else None
            # The runtime timestamps the beginning of the round before it acquires
            # a fresh packet. Reused observations keep their original parents.
            if obs and row and rec.events[obs]["wall_s"] is not None:
                obs_unix = ticket["started_unix_s"] + rec.events[obs]["wall_s"]
                if obs_unix >= row["started_unix_s"] and parent != rec.start_event:
                    rec.events[obs]["parent_ids"].append(parent)
            parent = rec.event(
                "round_start",
                "host_only",
                refs=refs,
                parents=[parent, obs],
                rnd=rnd,
                unix=row["started_unix_s"] if row else None,
            )
            for req in requests.get(rnd, []):
                parent = rec.request(rnd=rnd, parent=parent, output_ref=req["ref"], **req)
            if row is None:
                rec.gap(f"round-{rnd}", "模型请求有记录，本轮终态缺失")
                continue
            if not requests.get(rnd):
                rec.gap(f"round-{rnd}/requests", "轮记录缺少实际的模型请求", hold=True)
            parent = rec.event("self_assessment", "host_only", refs=refs, parents=[parent], rnd=rnd)
            calls, results = json.loads(row["tool_calls_json"]), json.loads(row["tool_results_json"])
            for i, call in enumerate(calls):
                command = rec.event("tool_call", "host_only", refs=refs, parents=[parent], rnd=rnd)
                if i >= len(results):
                    rec.gap(f"round-{rnd}/tool-{i}", "工具已请求，执行结果缺失")
                    parent = command
                    continue
                value = results[i].get("result")
                for aid in dict.fromkeys(_action_ids(value)):
                    if aid in actions:
                        command = _action(rec, actions.pop(aid), command, refs, rnd)
                # An observe tool publishes a new packet before handing its result to the policy.
                obs_result = (
                    rec.observations.get(value.get("obs_id"))
                    if isinstance(value, dict) and results[i].get("tool") == "observe"
                    else None
                )
                if obs_result:
                    rec.events[obs_result]["parent_ids"].append(command)
                parent = rec.event(
                    "tool_result", "host_only", refs=refs, parents=[command, obs_result], rnd=rnd
                )
        for row in actions.values():
            parent = _action(rec, row, parent, [source], row["round_idx"])
    out = meta.get("run_outcome", {})
    evaluation = meta.get("eval_readout", {})
    qual_meta = meta.get("qualification") or {}
    qual_missing = (
        cfg["mode"] in ("formal", "smoke")
        and (not qual_meta or qual_meta.get("status") == "not_provided")
    )
    if (
        meta.get("git_commit") != ticket["commit"]
        or not ticket["clean"]
        or meta.get("source_unchanged_at_end") is not True
        or qual_missing
    ):
        rec.gap("source", "源码非干净提交、中途变更或缺少全量准入证明（保留审计来源，仅不计入严格合集批次）", hold=True)
    if cfg["mode"] in ("formal", "smoke") and not rec.usage:
        rec.gap("request_input", "没有可核验的实际模型输入", hold=True)
    why = out.get("stop_reason")
    end = (
        "runtime_error"
        if not why
        else (
            "model_finished"
            if why == "model_declared_finished"
            else "limit_reached"
            if why in ("max_rounds_reached", "policy_time_limit", "task_tick_budget")
            else "controller_finished"
        )
    )
    rec.result.update(
        termination=end,
        original_reward=evaluation.get("original_reward"),
        within_original_limit=evaluation.get("met_within_original_tick_limit"),
        without_arms_home_met=evaluation.get("without_arms_home_passed"),
        physical_goal_met=evaluation.get("physical_verification_passed"),
        self_report_met=(evaluation.get("model_final_self_check") or {}).get("claimed_success"),
    )
    if type(rec.result["self_report_met"]) is not bool:
        rec.result["self_report_met"] = None
    physical = [source, common] if evaluation else []
    for pattern in (
        "private-task-instruments/*.json",
        "private-task-instruments/*.npz",
        "private-fluid-readback/*.json",
        "private-fluid-readback/*.npz",
        "private-native-contacts/*.json",
        "private-native-contacts/*.gz",
        "private-native-contacts/*.jsonl",
        "private-common-physics/*.json",
        "private-common-physics/*.npz",
        "private-egg-audit/*.json",
        "private-egg-audit/*.gz",
        "private-egg-audit/*.npz",
        "private-egg-audit/*.npy",
    ):
        for path in sorted(run.glob(pattern)):
            physical.append(rec.ref(path.relative_to(run)))
    rec.result["physical_evidence_ids"] = physical
    if evaluation:
        rec.event(
            "offline_evaluation",
            "host_only",
            refs=physical,
            parents=[parent],
            sim=out.get("clock", {}).get("sim_seconds"),
        )
    _video(rec, cfg)
    if (run / "summary.json").is_file():
        rec.ref("summary.json")
    rec.stats.update(
        ticks=evaluation.get("original_ticks_used"),
        sim_s=out.get("clock", {}).get("sim_seconds"),
        model_s=out.get("cumulative_model_own_s"),
        wall_s=time.time() - ticket["started_unix_s"],
        findings=[str(x) for x in evaluation.get("physical_findings", [])],
    )
    task_common = (evaluation.get("physical_evidence") or {}).get("common_physics")
    if cfg.get("task") in ("stack_blocks", "deposit_coin", "push_T"):
        rec.stats["common_state_passed"] = (task_common or {}).get("state_passed")
        rec.stats["common_action_and_state_passed"] = (task_common or {}).get("passed")
        label = {True: "是", False: "否", None: "未知"}
        rec.stats["findings"].append(
            "跨版本共同判据：终态几何、稳定与承托 "
            + label[rec.stats["common_state_passed"]] + "，含机器人动作历史的完整结果 "
            + label[rec.stats["common_action_and_state_passed"]] + "。"
        )
        if not task_common:
            rec.gap("common_physics", "本场缺少跨版本共同物理核验读数")
    egg_audit_path = run / "private-egg-audit/audit.json"
    if not cfg.get("egg_events_only") and egg_audit_path.is_file():
        egg_audit = read(safe_file(run, egg_audit_path.relative_to(run)))
        rec.stats["findings"].extend(
            egg_finding(name, item) for name, item in egg_audit.get("eggs", {}).items()
        )
    if cfg.get("egg_events_only"):
        from .egg_events_only import summarize
        summarize(rec, run)
    return rec.write(mount, stop_unix=time.time())
