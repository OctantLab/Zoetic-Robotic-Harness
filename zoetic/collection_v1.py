"""Frozen, host-only zrh-collection-v1 contract. Each ZRH release ships its own copy."""

import base64
import contextlib
import fcntl
import hashlib
import json
import math
import mimetypes
import os
from pathlib import Path
import re
import tempfile
import time
from collections import Counter, defaultdict
from heapq import heappop, heappush

from zoetic import ZRH_VERSION

SCHEMA = Path(__file__).with_name("zrh-collection-v1.schema.json")
BATCH = "zrh-unified-data-v1"
VERSIONS = ("ZRH v0.6.1", ZRH_VERSION)
REPORT = "任务运行报告.md"
CAMERAS = ("head", "left_wrist", "right_wrist")
TOKEN_KEYS = ("input", "cached_input", "output", "reasoning")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def publish(path, value):
    """Install a whole immutable record, including the directory entry, before admission."""
    data = (
        value
        if isinstance(value, str)
        else json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    )
    fd, name = tempfile.mkstemp(dir=path.parent, prefix="." + path.name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write(data + "\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(name, path)
        parent = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)
    finally:
        Path(name).unlink(missing_ok=True)


def safe_file(run, rel):
    rel = Path(rel)

    def allowed(parts):
        return not any(
            p == ".."
            or p.startswith("private-cli-home")
            or p in ("auth.json", "credentials.json", ".env", "cli-session.json")
            for p in parts
        )

    if rel.is_absolute() or not allowed(rel.parts):
        raise ValueError("invalid evidence path")
    path = (run / rel).resolve(strict=True)
    if not path.is_relative_to(run) or not allowed(path.relative_to(run).parts) or not path.is_file():
        raise ValueError("evidence outside this run")
    return path


def registry_path(mount):
    return Path(mount) / "work" / BATCH / "admission.json"


@contextlib.contextmanager
def locked_registry(mount):
    path = registry_path(mount)
    if not path.exists():
        raise RuntimeError("unified collection registry is missing")
    with (path.parent / ".admission.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = read(path)
        if (
            state.get("batch_id") != BATCH
            or state.get("schema_sha256") != digest(SCHEMA)
            or state.get("historical_runs_eligible") is not False
        ):
            raise ValueError("wrong collection contract or registry")
        yield state
        publish(path, state)


def format_source_signature(commit):
    """Fingerprint the schema, producer, event validation and report renderer at a Git revision."""
    import ast
    import subprocess

    if not re.fullmatch("[a-f0-9]{40}", commit or ""):
        return None
    folder = SCHEMA.parent
    try:
        prefix = subprocess.check_output(
            ["git", "-C", str(folder), "rev-parse", "--show-prefix"], text=True
        ).strip()
        signature = hashlib.sha256()
        for name in (SCHEMA.name, "collection_run.py", "collection_v1.py"):
            raw = subprocess.check_output(
                ["git", "-C", str(folder), "show", commit + ":" + prefix + name],
                stderr=subprocess.DEVNULL,
            )
            if name == "collection_v1.py":
                module = ast.parse(raw)
                module.body = [item for item in module.body
                               if not isinstance(item, ast.FunctionDef) or item.name not in ("start", "format_source_signature")]
                raw = ast.dump(module, include_attributes=False).encode()
            signature.update(name.encode() + b"\0" + hashlib.sha256(raw).digest())
        return signature.hexdigest()
    except (OSError, SyntaxError, subprocess.CalledProcessError):
        return None


def start(run, mount, *, version, mode, commit, clean, direct_scene_start=False, register_batch=False, batch_id=None):
    """Only called on a fresh allocation, before starting the simulator or policy."""
    run = Path(run).resolve(strict=True)
    mount = Path(mount).resolve(strict=True)
    if (
        not run.is_relative_to(mount)
        or version not in VERSIONS
        or not re.fullmatch("[a-f0-9]{40}", commit or "")
    ):
        raise ValueError("invalid collection run binding")
    ticket_path = run / "collection-start.json"
    existing = any(
        (run / item).exists()
        for item in (
            "record.json",
            REPORT,
            "trial-report.json",
            "summary.json",
            "collection-verification.json",
            "private-offline-evaluation.json",
        )
    )
    if ticket_path.exists() or existing or any((run / "public/observations").glob("obs-*/packet.json")):
        raise ValueError("collection tickets require a fresh run before first observation")
    ticket = {
        "run_id": run.name,
        "version": version,
        "mode": mode,
        "commit": commit,
        "clean": clean is True,
        "register_batch": bool(register_batch),
        "batch_id": batch_id if register_batch else None,
        "batch_registration": (batch_id or BATCH) if register_batch else "local_only",
        "started_unix_s": time.time(),
        "directory": str(run.relative_to(mount)),
        "schema_sha256": digest(SCHEMA),
    }
    if mode == "formal" and register_batch:
        with locked_registry(mount) as state:
            accepted = state.get("format_receipts", {}).get(version, {})
            if (
                not clean
                or state.get("collection_status") != "open"
                or not all(state["acceptance_verified"].get(v) is True for v in VERSIONS)
                or (accepted.get("commit") != commit and not direct_scene_start)
            ):
                raise RuntimeError(
                    "formal collection requires verified format receipts on the current revision"
                )
            if direct_scene_start:
                previous = accepted.get("commit")
                previous_signature = format_source_signature(previous)
                current_signature = format_source_signature(commit)
                same_format = current_signature is not None and current_signature == previous_signature
                ticket["format_basis"] = {
                    "scene_precheck": "skipped",
                    "historical_smoke_run_id": accepted.get("run_id"),
                    "historical_smoke_commit": previous,
                    "historical_record_sha256": accepted.get("record_sha256"),
                    "historical_format_signature": previous_signature,
                    "current_format_signature": current_signature,
                    "format_source_equivalent": same_format,
                    "validation": "validate_this_formal_run_before_eligibility",
                }
            if run.name in state["registered_run_ids"]:
                raise RuntimeError("duplicate or historical collection run")
            publish(ticket_path, ticket)
            state["registered_run_ids"].append(run.name)
            state.setdefault("starts", {})[run.name] = ticket
    else:
        publish(ticket_path, ticket)
    return ticket


def validate(run, record):
    from jsonschema import Draft202012Validator

    Draft202012Validator(read(SCHEMA)).validate(record)
    evidence = {}
    paths = set()
    for ref in record["evidence"]:
        if ref["id"] in evidence or ref["path"] in paths:
            raise ValueError("duplicate evidence reference")
        if digest(safe_file(run, ref["path"])) != ref["sha256"]:
            raise ValueError("evidence hash differs: " + ref["path"])
        evidence[ref["id"]] = ref
        paths.add(ref["path"])
    if record["config"]["launch_config_ref"] not in evidence:
        raise ValueError("unbound launch configuration")
    known = set()
    for row in record["events"]:
        if (
            row["id"] in known
            or not set(row["parent_ids"]) <= known
            or not set(row["evidence_ids"]) <= evidence.keys()
        ):
            raise ValueError("event order or evidence reference invalid: " + row["id"])
        known.add(row["id"])
    if not set(record["result"]["physical_evidence_ids"]) <= evidence.keys():
        raise ValueError("unbound physical finding")


def image_hashes(payload):
    """Hashes of the actual provider request image bytes, including CLI-generated images."""
    if isinstance(payload, dict):
        url = payload.get("image_url")
        if isinstance(url, dict):
            url = url.get("url")
        if isinstance(url, str) and url.startswith("data:image/") and ";base64," in url:
            yield hashlib.sha256(base64.b64decode(url.split(",", 1)[1], validate=True)).hexdigest()
        for value in payload.values():
            if isinstance(value, (dict, list)):
                yield from image_hashes(value)
    elif isinstance(payload, list):
        for item in payload:
            yield from image_hashes(item)


class Record:
    def __init__(self, run, config):
        self.run = Path(run).resolve(strict=True)
        self.ticket = read(self.run / "collection-start.json")
        self.refs, self.events, self.gaps = {}, {}, []
        self.holds = []
        self.images = defaultdict(list)
        self.observations = {}
        self.usage = []
        self.stats = {
            "self_assessment_scope": {"smoke": "interface_check", "formal": "task_goal"}.get(self.ticket["mode"])
        }
        self.config = config
        self.result = dict(
            termination="runtime_error",
            self_report_met=None,
            original_reward=None,
            within_original_limit=None,
            without_arms_home_met=None,
            physical_goal_met=None,
            physical_evidence_ids=[],
            token_counts=dict.fromkeys(TOKEN_KEYS),
        )
        self.start_event = self.event(
            "run_start",
            "host_only",
            refs=[self.ref("collection-start.json")],
            unix=self.ticket["started_unix_s"],
        )

    def gap(self, field, reason, *, hold=False):
        item = {"field_or_event": field, "reason": reason}
        if item not in self.gaps:
            self.gaps.append(item)
        if hold and field not in self.holds:
            self.holds.append(field)

    def ref(self, rel, *, expected=None, fmt=None):
        path = safe_file(self.run, rel)
        rel = str(path.relative_to(self.run))
        if rel not in self.refs:
            self.refs[rel] = {
                "id": f"ev-{len(self.refs) + 1}",
                "path": rel,
                "sha256": digest(path),
                "media_type": mimetypes.guess_type(rel)[0] or "application/octet-stream",
                "source_format": fmt or path.suffix.lstrip(".") or "native-blob",
            }
        item = self.refs[rel]
        if expected is not None and expected != item["sha256"]:
            raise ValueError("evidence contract changed: " + rel)
        return item["id"]

    def event(
        self,
        kind,
        visibility,
        *,
        refs=(),
        parents=(),
        rnd=None,
        req=None,
        action=None,
        unix=None,
        sim=None,
        eid=None,
    ):
        eid = eid or f"event-{len(self.events) + 1}"
        if eid in self.events:
            raise ValueError("duplicate event ID")
        wall = max(0.0, unix - self.ticket["started_unix_s"]) if unix is not None else None
        self.events[eid] = dict(
            id=eid,
            kind=kind,
            visibility=visibility,
            round_id=f"round-{rnd}" if rnd is not None else None,
            request_id=req,
            action_id=action,
            wall_s=wall,
            sim_s=sim,
            parent_ids=list(dict.fromkeys(p for p in parents if p)),
            evidence_ids=list(dict.fromkeys(refs)),
        )
        return eid

    def observations_from_packets(self, wall_times=None):
        for path in sorted((self.run / "public/observations").glob("obs-*/packet.json")):
            packet = read(path)
            refs = [self.ref(path.relative_to(self.run))]
            obs_id = packet.get("observation_id") or packet.get("obs_id")
            clock = packet.get("clock") or {}
            sent = []
            for camera in CAMERAS:
                cam = (packet.get("cameras") or {}).get(camera, {})
                for kind in ("rgb", "depth", "calibration"):
                    if kind == "depth" and not self.config["depth_enabled"]:
                        continue
                    binding = (cam.get("files") or {}).get(kind) or {}
                    raw = binding.get("path") or cam.get(kind + "_path")
                    if not raw:
                        self.gap(f"{obs_id}/{camera}/{kind}", "已发布观测缺少该附件绑定", hold=True)
                        continue
                    # Path must name this observation and this camera.
                    parts = Path(raw).parts
                    if parts[-3:-1] != (obs_id, camera):
                        raise ValueError("camera binding points to a different observation")
                    rel = (path.parent / camera / parts[-1]).relative_to(self.run)
                    ref = self.ref(rel, expected=binding.get("sha256"))
                    refs.append(ref)
                    if kind == "rgb":
                        sent.append((self.refs[str(rel)]["sha256"], ref))
            unix_wall = clock.get("wall_unix_s", packet.get("captured_unix_s"))
            if unix_wall is None and isinstance(wall_times, dict) and obs_id in wall_times:
                unix_wall = wall_times[obs_id]
            obs = self.event(
                "observation",
                "published",
                refs=refs,
                parents=[self.start_event],
                unix=unix_wall,
                sim=clock.get("sim_seconds", packet.get("simulation_seconds")),
            )
            self.observations[obs_id] = obs
            for sha, ref in sent:
                self.images[sha].append((ref, obs))

    def request(
        self,
        rnd,
        rid,
        body,
        ref,
        output_ref,
        http_status,
        usage,
        parent,
        *,
        start=None,
        finish=None,
        output_ok=True,
        images=None,
    ):
        ok = isinstance(http_status, int) and 200 <= http_status < 300
        attachments = []
        parents = [parent]
        for sha in image_hashes(body) if images is None else images:
            matches = self.images.get(sha, [])
            if matches:
                # Equal byte content can occur at different times. Only claim the bytes;
                # the round's packet supplies the observation identity when available.
                attachments.append(matches[0][0])
        inp = self.event(
            "request_input",
            "sent_to_model" if ok else "unknown",
            refs=[ref, *attachments],
            parents=parents,
            rnd=rnd,
            req=rid,
            unix=start,
        )
        self.usage.append(usage)
        if not ok:
            self.gap(rid, "缺少服务端成功接收的证据", hold=True)
        if output_ref is None or not output_ok:
            self.gap(rid + "/output", "缺少完整的服务端输出回执", hold=True)
        return self.event(
            "request_output",
            "host_only" if output_ok else "unknown",
            refs=[output_ref] if output_ref else [],
            parents=[inp],
            rnd=rnd,
            req=rid,
            unix=finish,
        )

    def ordered(self):
        # Topological order with measured clock priority. Unknown clocks stay unknown.
        outgoing = defaultdict(list)
        counts = {}
        heap = []
        index = {eid: i for i, eid in enumerate(self.events)}

        def add(eid):
            wall = self.events[eid]["wall_s"]
            heappush(heap, (wall if wall is not None else math.inf, index[eid], eid))

        for eid, ev in self.events.items():
            counts[eid] = len(ev["parent_ids"])
            for pid in ev["parent_ids"]:
                outgoing[pid].append(eid)
            if not counts[eid]:
                add(eid)
        ordered = []
        while heap:
            _, _, eid = heappop(heap)
            ordered.append(self.events[eid])
            for child in outgoing[eid]:
                counts[child] -= 1
                if not counts[child]:
                    add(child)
        if len(ordered) != len(self.events):
            raise ValueError("event cycle or missing parent")
        return ordered

    def write(self, mount, *, stop_unix=None):
        for k in TOKEN_KEYS:
            values = [row.get(k) for row in self.usage]
            if values and all(type(v) is int and v >= 0 for v in values):
                self.result["token_counts"][k] = sum(values)
            else:
                self.gap("token_counts." + k, "没有可完整求和的逐请求读数")
        for k in (
            "original_reward",
            "physical_goal_met",
            "self_report_met",
            "within_original_limit",
            "without_arms_home_met",
        ):
            if self.stats.get("egg_events_only") and k != "self_report_met":
                continue
            if self.result[k] is None:
                self.gap(k, "本次运行没有形成可独立核验的对应读数")
        if any(e["wall_s"] is None or e["sim_s"] is None for e in self.events.values()):
            self.gap("events.wall_s/sim_s", "源记录未提供的时钟保留为空")
        trace = self.run / "collection-evidence/file-reads.jsonl"
        if trace.is_file():
            ledger = self.ref(trace.relative_to(self.run))
            with trace.open() as stream:
                for line in stream:
                    item = json.loads(line)
                    rel = Path(item["path"])
                    if (
                        not rel.parts[:2] == ("public", "observations")
                        or type(item.get("bytes")) is not int
                        or item["bytes"] <= 0
                        or item.get("source")
                        not in {"native_cli_strace", "generated_program_strace", "artifact_read_sdk"}
                    ):
                        raise ValueError("invalid positive public attachment read receipt")
                    observed_ref = self.ref(rel, expected=item.get("sha256"))
                    rnd = item.get("round_idx", item.get("round"))
                    if type(rnd) is not int:
                        raise ValueError("file read receipt has no valid round")
                    parent = next(
                        (
                            e["id"]
                            for e in self.events.values()
                            if e["kind"] == "round_start" and e["round_id"] == f"round-{rnd}"
                        ),
                        self.start_event,
                    )
                    self.event(
                        "file_read",
                        "read_by_program",
                        refs=[ledger, observed_ref],
                        parents=[parent],
                        rnd=rnd,
                        unix=item.get("unix_s"),
                    )
        coverage = self.run / "collection-evidence/file-read-coverage.jsonl"
        if coverage.is_file():
            self.ref(coverage.relative_to(self.run))
        self.gap("file_read", "仅记录带实际读取回执的事件。任意 CLI 命令提到路径不足以证明读取")
        ends = set(self.events) - set(p for e in self.events.values() for p in e["parent_ids"])
        self.event("run_end", "host_only", parents=sorted(ends), unix=stop_unix)
        summary_path = self.run / "collection-summary.json"
        publish(summary_path, self.stats)
        self.ref(summary_path.relative_to(self.run))
        record = dict(
            format_version=1,
            report_type="任务运行报告",
            run_id=self.run.name,
            config=self.config,
            events=self.ordered(),
            evidence=list(self.refs.values()),
            result=self.result,
            gaps=self.gaps,
        )
        validate(self.run, record)
        publish(self.run / "record.json", record)
        publish(self.run / REPORT, render_from_evidence(self.run, record))
        verification = {
            "run_id": self.run.name,
            "mode": self.ticket["mode"],
            "commit": self.ticket["commit"],
            "schema_sha256": digest(SCHEMA),
            "record_sha256": digest(self.run / "record.json"),
            "report_sha256": digest(self.run / REPORT),
            "holds": self.holds,
            "verified": True,
        }
        publish(self.run / "collection-verification.json", verification)
        register_outcome(mount, self.ticket, verification)
        return verification


def register_outcome(mount, ticket, verification):
    if ticket.get("mode") != "formal" or not ticket.get("register_batch"):
        return
    rid = ticket["run_id"]
    with locked_registry(mount) as state:
        if state.get("starts", {}).get(rid) != ticket:
            raise ValueError("unregistered or changed collection ticket")
        state["eligible_run_ids"] = [x for x in state["eligible_run_ids"] if x != rid]
        if not verification["holds"]:
            state["eligible_run_ids"].append(rid)
        state.setdefault("outcomes", {})[rid] = verification


def previous_export(run, mount):
    """Complete the registry transaction after a crash without regenerating event times or hashes."""
    if not (run / "collection-verification.json").is_file():
        return None
    proof = read(safe_file(run, "collection-verification.json"))
    ticket = read(safe_file(run, "collection-start.json"))
    if (
        proof.get("verified") is not True
        or proof.get("run_id") != run.name
        or proof.get("commit") != ticket["commit"]
        or proof.get("schema_sha256") != digest(SCHEMA)
        or proof.get("record_sha256") != digest(safe_file(run, "record.json"))
        or proof.get("report_sha256") != digest(safe_file(run, REPORT))
    ):
        raise ValueError("sealed record or report was modified")
    validate(run, read(safe_file(run, "record.json")))
    register_outcome(mount, ticket, proof)
    return proof


def egg_finding(name, item):
    def status(value):
        if isinstance(value, dict):
            return f"第 {value['step']} 步" if "step" in value else "有证据"
        return {True: "是", False: "否", None: "未知"}.get(value, str(value))

    return (
        f"{name} 抓起随动 {status(item.get('lift_carry'))}，松爪 {status(item.get('release'))}，"
        f"退开 {status(item.get('withdrawal'))}，槽位 {item.get('socket_id') if item.get('socket_id') is not None else '未知'}，"
        f"稳定 {status(item.get('stable'))}。"
    )


def render(record, stats):
    r, c = record["result"], record["config"]

    def show(v):
        return {True: "是", False: "否", None: "未知"}[v] if v is None or type(v) is bool else str(v)

    terms = {
        "model_finished": "模型声明结束",
        "controller_finished": "控制器结束",
        "limit_reached": "达到预算上限",
        "cancelled": "已取消",
        "runtime_error": "运行错误",
    }

    kinds = {
        "run_start": "任务运行开始",
        "round_start": "一轮分析执行开始",
        "request_input": "单一请求输入",
        "request_output": "单一请求输出",
        "observation": "公开观测",
        "file_read": "程序实际读取",
        "tool_call": "调用工具",
        "tool_result": "工具返回",
        "action_command": "动作指令",
        "action_feedback": "动作反馈",
        "self_assessment": "模型自评",
        "offline_evaluation": "宿主离线核验",
        "run_end": "任务运行结束",
    }

    def refs(e):
        return "、".join(e["evidence_ids"]) or "无"

    counts = Counter(e["kind"] for e in record["events"])
    interface_check = stats.get("self_assessment_scope") == "interface_check"
    assessment = "模型自评接口检查通过（AI 自评参考，非人类评分）" if interface_check else "模型自评达成（AI 自评参考，非人类评分）"
    physical = "宿主程序核实的完整任务物理结果（AI／程序参考判定，非人类评分）" if interface_check else "宿主程序核实的物理完成情况（AI／程序参考判定，非人类评分）"
    lines = [
        "# 任务运行报告",
        "",
        "## 一、结论与证据",
        "",
        "M11 宿主私有评估与诊断、M14 回放与报告。",
        "",
        "说明：本报告中的自评、奖励与核验结果均为 AI／自动程序参考判定（非真实人类根据录像判定的分数），最终评估以人类审看录像为准。",
        "",
        *([f"结束方式 {terms[r['termination']]}。本场宿主逐颗记录抓取与释放，见第五节。"]
          if stats.get("egg_events_only") else [
        f"结束方式 {terms[r['termination']]}。{assessment} {show(r['self_report_met'])}。{physical} {show(r['physical_goal_met'])}。",
        f"原版奖励（AI／程序参考分数，非人类评分） {show(r['original_reward'])}。去掉手臂回原位条件（程序参考判定） {show(r['without_arms_home_met'])}。在原版时限内达成（程序参考判定） {show(r['within_original_limit'])}。",]),
        "",
        "## 二、任务配置",
        "",
        "M01 运行管理、M02 模型接入、M10 仿真后端。",
        "",
        f"{record['run_id']} · {c['zrh_version']} · `{c['source_commit']}`",
        f"任务 `{c['task']}`，布局 {c['layout']}，评估 seed {c['seed']}，机器人 {c['robot']}。",
        f"策略模型 {show(c['model'])}。{c['information_mode']}，深度开启 {show(c['depth_enabled'])}，物理设备 {show(c['physics_device'])}。生效配置见 {c['launch_config_ref']}。",
        "",
        "## 三、观测、决策与执行",
        "",
        "M04 观测发布、M05 工具层、M06 执行通道、M07 执行器。",
        "",
        f"{counts['round_start']} 轮分析执行，{counts['request_input']} 次单一请求，{counts['action_feedback']} 份动作反馈。",
        "",
        "| 事件 | 类型 | 轮 / 请求 / 动作 | 墙钟 / 仿真秒 | 前序事件 | 证据 |",
        "|---|---|---|---|---|---|",
    ]
    for e in record["events"]:
        labels = " / ".join(v for v in (e["round_id"], e["request_id"], e["action_id"]) if v) or "—"
        lines.append(
            f"| {e['id']} | {kinds[e['kind']]} | {labels} | {show(e['wall_s'])} / {show(e['sim_s'])} | {', '.join(e['parent_ids'])} | {refs(e)} |"
        )
    lines += [
        "",
        "## 四、耗时与用量",
        "",
        "M02 模型接入、M13 审计与存储。",
        "",
        f"模型秒数 {show(stats.get('model_s'))}。项目墙钟秒数 {show(stats.get('wall_s'))}。结束时仿真秒数 {show(stats.get('sim_s'))}。执行的控制步 {show(stats.get('ticks'))}。",
        "模型 token（输入、缓存输入、输出、推理） "
        + " / ".join(show(r["token_counts"][k]) for k in TOKEN_KEYS)
        + "。",
        "",
        "## 五、离线核验",
        "",
        "M11 宿主私有评估与诊断。",
        "",
        "物理证据 " + ("、".join(r["physical_evidence_ids"]) or "未知") + "。",
    ]
    lines.extend(stats.get("findings", []))
    if (
        not interface_check
        and r["physical_goal_met"] is not None
        and r["self_report_met"] is not None
        and r["self_report_met"] != r["physical_goal_met"]
    ):
        lines.append("模型自评与宿主物理核验不一致，以上均为 AI／自动程序参考判定（非人类评分），分别使用第一节的两项读数并结合录像人工复核。")
    lines += [
        "",
        "## 六、媒体与数据完整性",
        "",
        "M13 审计与存储、M14 回放与报告。",
        "",
        f"本记录引用 {len(record['evidence'])} 份经 SHA-256 核验的运行内文件。",
        "",
    ]
    if stats.get("evidence_bytes") is not None:
        lines.append(f"本次报告引用的原始证据合计 {stats['evidence_bytes']:,} 字节。")
        lines.append("")
    for e in record["evidence"]:
        if e["media_type"].startswith("video/") or "time-map" in e["path"]:
            lines.append(f"- [{e['path']}]({e['path']}) · {e['id']}")
    lines += ["", "缺口", ""]
    lines += [f"- {g['field_or_event']} — {g['reason']}" for g in record["gaps"]]
    lines += ["", "所有证据的路径、ID 和哈希收录在 [统一记录](record.json)。"]
    return "\n".join(lines)


def render_from_evidence(run, record):
    summary = next(r for r in record["evidence"] if r["path"] == "collection-summary.json")
    path = safe_file(run, summary["path"])
    if digest(path) != summary["sha256"]:
        raise ValueError("report measurements have changed")
    stats = read(path)
    stats["evidence_bytes"] = sum(safe_file(run, ref["path"]).stat().st_size for ref in record["evidence"])
    return render(record, stats)


def smoke_action_chain(record):
    """Trace one received three-camera observation through a request, action and fresh observation."""
    observation_images = defaultdict(dict)
    for ref in record["evidence"]:
        path = Path(ref["path"])
        if path.name == "rgb.jpg" and path.parent.name in CAMERAS and path.parts[:2] == ("public", "observations"):
            observation_images[path.parent.parent][path.parent.name] = ref["id"]
    triplets = [set(refs.values()) for refs in observation_images.values() if set(refs) == set(CAMERAS)]
    inputs, commands = {}, {}
    after_response, after_feedback = set(), set()
    for event in record["events"]:  # validated parent-before-child order
        eid, kind = event["id"], event["kind"]
        parents = set(event["parent_ids"])
        if kind == "request_input" and event["visibility"] == "sent_to_model":
            if any(rgb.issubset(event["evidence_ids"]) for rgb in triplets):
                inputs[eid] = event["request_id"]
        if kind == "request_output" and event["visibility"] == "host_only":
            if any(parent in inputs and inputs[parent] == event["request_id"] for parent in parents):
                after_response.add(eid)
        if parents & after_response:
            after_response.add(eid)
        if kind == "action_command" and event["action_id"] and eid in after_response:
            commands[eid] = event["action_id"]
        if kind == "action_feedback" and event["action_id"]:
            if any(commands.get(parent) == event["action_id"] for parent in parents):
                after_feedback.add(eid)
        if parents & after_feedback:
            after_feedback.add(eid)
            if kind == "observation":
                return True
    return False


def accept_format(run, mount):
    """Verify a newly ticketed, qualified, unmixed real smoke before opening either route."""
    run = Path(run).resolve(strict=True)
    mount = Path(mount).resolve(strict=True)
    ticket = read(safe_file(run, "collection-start.json"))
    proof = read(safe_file(run, "collection-verification.json"))
    record = read(safe_file(run, "record.json"))
    if (
        not run.is_relative_to(mount)
        or not ticket["clean"]
        or ticket["mode"] != "smoke"
        or not run.name.startswith("smoke-")
        or ticket["run_id"] != run.name
        or proof["record_sha256"] != digest(run / "record.json")
        or proof["report_sha256"] != digest(run / REPORT)
        or proof["holds"]
        or not proof["verified"]
        or record["config"]["source_commit"] != ticket["commit"]
    ):
        raise ValueError("format smoke has missing or conflicting evidence")
    validate(run, record)
    if (run / REPORT).read_text() != render_from_evidence(run, record) + "\n":
        raise ValueError("report differs from the common renderer and signed record")
    events = record["events"]
    kinds = {e["kind"] for e in events}
    if (
        not smoke_action_chain(record)
        or len({e["id"] for e in events if e["kind"] == "observation"}) < 2
        or not {"file_read", "offline_evaluation"} <= kinds
    ):
        raise ValueError(
            "smoke lacks a three-camera request to action to observation chain, verified file read or evaluation"
        )
    paths = {item["path"] for item in record["evidence"]}
    video_dir = "review-video" if ticket["version"] == VERSIONS[0] else "videos"
    suffix = "-motion-only.mp4" if ticket["version"] == VERSIONS[0] else ".mp4"
    required_media = {f"{video_dir}/{cam}{suffix}" for cam in CAMERAS} | {
        f"{video_dir}/video-time-map.json"
    }
    if not required_media <= paths:
        raise ValueError("smoke lacks all three videos or their simulated time map")
    if ticket["version"] == VERSIONS[0]:
        good = (
            read(safe_file(run, "trial-report.json")).get("passed") is True
            and not (run / "admission-waiver.json").exists()
        )
        qualified = read(safe_file(run, "qualification-binding.json")).get("passed") is True
    else:
        good = read(safe_file(run, "summary.json")).get("stop_reason") == "model_declared_finished"
        runtime = read(safe_file(run, "collection-runtime.json"))
        qual = runtime.get("qualification") or {}
        qualpath = Path(qual.get("path", "")).resolve()
        qualified = (
            qualpath.is_relative_to(mount)
            and qualpath.name == "qualification-proof.json"
            and qualpath.is_file()
            and digest(qualpath) == qual.get("sha256")
            and read(qualpath).get("passed") is True
            and runtime.get("source_clean") is True
        )
    if not good or not qualified:
        raise ValueError("smoke outcome or policy qualification did not pass")
    with locked_registry(mount) as state:
        version = ticket["version"]
        state.setdefault("format_receipts", {})[version] = {
            "run_id": run.name,
            "commit": ticket["commit"],
            "directory": str(run.relative_to(mount)),
            "record_sha256": proof["record_sha256"],
            "report_sha256": proof["report_sha256"],
        }
        state["acceptance_verified"][version] = True
        if all(state["acceptance_verified"].get(v) is True for v in VERSIONS):
            state["collection_status"] = "open"
    return proof


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="验收新建冒烟任务运行的统一记录、资格与三机位视频")
    parser.add_argument("run", type=Path)
    parser.add_argument("--mount", type=Path, required=True)
    options = parser.parse_args()
    print(json.dumps(accept_format(options.run, options.mount), ensure_ascii=False, indent=2))
