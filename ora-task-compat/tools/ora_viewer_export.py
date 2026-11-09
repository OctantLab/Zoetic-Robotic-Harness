#!/usr/bin/env python3
"""Project "generic harness" runs into the layout ORA's local run viewer reads.

The generic harness (work/ora-task-compat/robodojo_generic) records a run as
calls/NNN.json, public/history/round-NNNN.json, action-results/, receipts/ and
public/observations/<obs-id>/<camera>/rgb.jpg.  ORA's viewer instead discovers
``<root>/**/runs/<run_id>/plan.json`` and compiles ``events.jsonl``,
``agent-events.jsonl`` and ``policy-state/``.  This tool writes a *derived,
read-only projection* of a generic run in that layout:

    <workspace>/<experiment>/runs/<run_id>/
        plan.json status.json result.json launch.json runtime-metrics.json
        evaluation.json            (only when an offline reward exists; never "valid")
        events.jsonl               one observation + tools + first action per model round
        agent-events.jsonl         model text, tool proposals/results/images in order
        policy-state/              one synthesized state per model round
        generic-policy-state/      copies of the harness's own states, rgb paths rewritten
        observations/ tool-results/ receipts/ review-video/ source/

Honesty rules that are deliberate, not accidental:
  * ``official_success`` is always null: these are not official benchmark results.
  * No seal.json is written and evaluation.json never says "valid", so the
    viewer files the runs under "Behavioral"/"All", never under "Formal".
  * Everything the exporter adds to the model text is under a marked footer.
  * Missing token usage stays unknown (null); it is never filled with zero.

The source run is never opened for writing.  Images and other immutable evidence
are hard-linked when the export is on the same filesystem (falls back to copy),
so exported files must never be edited in place.

Usage:
    ora_viewer_export.py RUN_DIR... [--workspace DIR] [--experiment NAME]
    ora_viewer_export.py --manifest rescore-manifest.json [--workspace DIR]
    ORA/.venv/bin/python ora_viewer_export.py RUN_DIR... --verify-with-viewer --verify-http
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping

EXPORT_SCHEMA = "robodojo-generic.ora-viewer-export.v1"
EXPORTER_VERSION = "1.0.0"
MARKER = "export-manifest.json"

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_MOUNT = REPO_ROOT / ".isaac-test-data"
DEFAULT_GENERIC_ROOT = DATA_MOUNT / "work/ora-task-compat/generic"
DEFAULT_WORKSPACE = DATA_MOUNT / "work/ora-task-compat/_viewer-export"
DEFAULT_ORA_ROOT = REPO_ROOT / "ORA"

REPORT_FIELDS = (
    ("observation", "Observation"),
    ("judgement", "Judgement"),
    ("uncertainty", "Uncertainty"),
    ("needed_information", "Needed information"),
    ("next_action", "Next action"),
    ("verification", "Verification"),
    ("previous_result", "Previous result"),
)
SOURCE_COPIES = (
    "config.json", "request.json", "task-instruction.json", "launch-status.json",
    "trial-status.json", "shutdown-status.json", "private-offline-evaluation.json",
    "HOST_STOP.json", "trial-report.json", "token-usage.json", "tool-definitions.json",
    "source-fingerprint.json", "observation-clocks.jsonl",
)
MEDIA_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}
PERCEPTION_KEYS = (
    "model_backends", "privileged_scene_info", "thin_object_tools", "reach_map_tool",
    "grasp_journal", "refined_finger_spheres", "correct_table_proxy", "support_base_contact",
    "contact_approach_route", "b601_motion_profile", "action_codec",
)
FOOTER_MARK = "—— export context (added by ora_viewer_export; NOT model output) ——"


class ExportError(RuntimeError):
    pass


# --------------------------------------------------------------------------- helpers

def slug(value: Any) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "-", str(value)).strip("-.")
    return text or "x"


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def read_object(path: Path) -> dict[str, Any]:
    value = read_json(path)
    return value if isinstance(value, dict) else {}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8", errors="replace") as source:
            for line in source:
                try:
                    value = json.loads(line)
                except ValueError:
                    continue
                if isinstance(value, dict):
                    records.append(value)
    except OSError:
        pass
    return records


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iso_to_unix(value: Any) -> float | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value).timestamp()
    except ValueError:
        return None


def number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]


def short_json(value: Any, limit: int = 160) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True) if not isinstance(value, str) else value
    return text if len(text) <= limit else text[: limit - 1] + "…"


class Writer:
    """Writes one exported run; never opens an existing file for writing."""

    def __init__(self, root: Path, *, force_copy: bool = False) -> None:
        self.root = root
        self.force_copy = force_copy
        self.stats = Counter()
        self._linked: dict[str, dict[str, Any]] = {}

    def _target(self, relative: str) -> Path:
        target = self.root / relative
        if not os.path.abspath(target).startswith(os.path.abspath(self.root) + os.sep):
            raise ExportError(f"refusing to write outside the exported run: {relative}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            target.unlink()  # unlink, never truncate: the old name may be a hard link
        return target

    def text(self, relative: str, content: str) -> Path:
        target = self._target(relative)
        data = content.encode("utf-8")
        with open(target, "xb") as sink:
            sink.write(data)
        self.stats["written_files"] += 1
        self.stats["written_bytes"] += len(data)
        return target

    def json(self, relative: str, value: Any, *, indent: int | None = 1) -> Path:
        return self.text(relative, json.dumps(value, ensure_ascii=False, indent=indent) + "\n")

    def jsonl(self, relative: str, records: Iterable[Mapping[str, Any]]) -> Path:
        return self.text(relative, "".join(
            json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n" for record in records
        ))

    def link(self, source: Path, relative: str, *, digest: bool = True) -> dict[str, Any] | None:
        """Hard-link (or copy) one immutable source file into the run; returns its reference."""
        if relative in self._linked:
            return self._linked[relative]
        try:
            real = Path(os.path.realpath(source))
            if not real.is_file():
                return None
        except OSError:
            return None
        target = self._target(relative)
        mode = "copy"
        if not self.force_copy:
            try:
                os.link(real, target)
                mode = "hardlink"
            except OSError:
                mode = "copy"
        if mode == "copy":
            shutil.copy2(real, target)
        size = target.stat().st_size
        self.stats[f"{mode}_files"] += 1
        self.stats[f"{mode}_bytes"] += size
        reference: dict[str, Any] = {"path": relative, "bytes": size}
        if digest:
            reference["sha256"] = sha256_file(target)
        media = MEDIA_TYPES.get(target.suffix.lower())
        if media:
            reference["media_type"] = media
        self._linked[relative] = reference
        return reference


# --------------------------------------------------------------------------- source run

class Source:
    """Everything the exporter reads from one generic-harness run (read-only)."""

    def __init__(self, run_dir: Path) -> None:
        self.dir = run_dir.resolve()
        if not self.dir.is_dir():
            raise ExportError(f"run directory not found: {run_dir}")
        self.public = self.dir / "public"
        self.config = read_object(self.dir / "config.json")
        self.request = read_object(self.dir / "request.json")
        self.trial_report = read_object(self.dir / "trial-report.json")
        self.has_trial_report = (self.dir / "trial-report.json").is_file()
        self.task_instruction = read_object(self.dir / "task-instruction.json")
        self.launch_status = read_object(self.dir / "launch-status.json")
        self.trial_status = read_object(self.dir / "trial-status.json")
        self.host_stop = read_object(self.dir / "HOST_STOP.json")
        offline = self.trial_report.get("offline_evaluation")
        if not isinstance(offline, dict):
            offline = read_object(self.dir / "private-offline-evaluation.json")
        self.offline = offline if isinstance(offline, dict) else {}
        self.calls = self._numbered(self.dir / "calls", r"(\d+)\.json")
        self.history = self._numbered(self.public / "history", r"round-(\d+)\.json")
        usage = read_json(self.dir / "token-usage.json")
        self.token_usage = usage if isinstance(usage, list) else []
        self.packets = self._packets()
        self.action_results = self._action_results()
        self.receipts = self._receipts()
        self.tool_events = [
            event for event in read_jsonl(self.dir / "private-tool-events.jsonl")
            if event.get("type") == "tool_result"
        ]
        self.policy_manifest = read_object(self.dir / "policy-state/manifest.json")
        definitions = read_json(self.dir / "tool-definitions.json")
        self.tool_names = [
            str(item.get("name") or (item.get("function") or {}).get("name"))
            for item in (definitions if isinstance(definitions, list) else [])
            if isinstance(item, dict)
        ]

    @staticmethod
    def _numbered(directory: Path, pattern: str) -> dict[int, dict[str, Any]]:
        found: dict[int, dict[str, Any]] = {}
        try:
            names = sorted(os.listdir(directory))
        except OSError:
            return found
        for name in names:
            match = re.fullmatch(pattern, name)
            if match:
                value = read_json(directory / name)
                if isinstance(value, dict):
                    found[int(match.group(1))] = value
        return found

    def _packets(self) -> dict[str, dict[str, Any]]:
        packets: dict[str, dict[str, Any]] = {}
        directory = self.public / "observations"
        try:
            entries = sorted(entry.name for entry in os.scandir(directory) if entry.is_dir())
        except OSError:
            return packets
        for name in entries:
            packet = read_object(directory / name / "packet.json")
            packet.setdefault("observation_id", name)
            packet["_dir"] = directory / name
            packets[name] = packet
        return packets

    def _action_results(self) -> dict[str, dict[str, Any]]:
        results: dict[str, dict[str, Any]] = {}
        directory = self.dir / "action-results"
        try:
            names = sorted(os.listdir(directory))
        except OSError:
            return results
        for name in names:
            if name.endswith(".json"):
                value = read_object(directory / name)
                action_id = value.get("action_id") or name[:-5]
                value["_file"] = directory / name
                results[str(action_id)] = value
        return results

    def _receipts(self) -> dict[str, tuple[Path, dict[str, Any]]]:
        receipts: dict[str, tuple[Path, dict[str, Any]]] = {}
        directory = self.dir / "receipts"
        try:
            names = sorted(os.listdir(directory))
        except OSError:
            return receipts
        for name in names:
            if name.endswith(".json"):
                value = read_object(directory / name)
                if isinstance(value.get("action_id"), str):
                    receipts[value["action_id"]] = (directory / name, value)
        return receipts

    # -- identity -----------------------------------------------------------
    @property
    def task(self) -> str:
        return str(self.config.get("task") or self.task_instruction.get("task") or self.dir.parent.name)

    @property
    def seed(self) -> Any:
        mapping = self.request.get("seed_mapping")
        if isinstance(mapping, dict) and mapping.get("native_environment_seed") is not None:
            return mapping["native_environment_seed"]
        return self.config.get("layout_id")

    @property
    def robot(self) -> str | None:
        value = self.config.get("robot") or self.request.get("robot")
        return str(value) if value else None

    @property
    def model(self) -> str | None:
        value = self.request.get("model")
        return str(value) if value else None

    def ordered_observations(self) -> list[str]:
        def key(item: tuple[str, dict[str, Any]]) -> tuple:
            packet = item[1]
            sequence = packet.get("sequence")
            captured = number(packet.get("captured_unix_s"))
            return (
                not isinstance(sequence, int), sequence if isinstance(sequence, int) else 0,
                captured is None, captured or 0.0, item[0],
            )
        return [name for name, _packet in sorted(self.packets.items(), key=key)]

    def public_file(self, reference: Any) -> Path | None:
        """Resolve a harness-public path such as /observations/<id>/head/rgb.jpg."""
        if not isinstance(reference, str) or not reference:
            return None
        candidate = (self.public / reference.lstrip("/")).resolve()
        if not candidate.is_relative_to(self.public.resolve()):
            return None
        if candidate.is_file():
            return candidate
        # Storage maintenance re-encodes PNG evidence as lossless WebP.
        for suffix in (".webp", ".png", ".jpg"):
            other = candidate.with_suffix(suffix)
            if other.is_file():
                return other
        return None

    def camera_files(self, observation_id: str) -> dict[str, Path]:
        packet = self.packets.get(observation_id)
        if not packet:
            return {}
        found: dict[str, Path] = {}
        cameras = packet.get("cameras")
        if isinstance(cameras, dict):
            for name, camera in cameras.items():
                files = camera.get("files") if isinstance(camera, dict) else None
                rgb = files.get("rgb") if isinstance(files, dict) else None
                path = self.public_file(rgb.get("path") if isinstance(rgb, dict) else None)
                if path is not None:
                    found[str(name)] = path
        if not found:
            try:
                names = sorted(entry.name for entry in os.scandir(packet["_dir"]) if entry.is_dir())
            except OSError:
                names = []
            for name in names:
                for candidate in ("rgb.jpg", "rgb.png", "rgb.webp"):
                    path = packet["_dir"] / name / candidate
                    if path.is_file():
                        found[name] = path
                        break
        return found


# --------------------------------------------------------------------------- projection

def returned_observation(result: Any) -> str | None:
    """The observation a tool produced (action tools, observe) or ran on (perception)."""
    if not isinstance(result, dict):
        return None
    value = result.get("observation_id")
    if isinstance(value, str):
        return value
    packet = result.get("packet")
    if isinstance(packet, dict) and isinstance(packet.get("observation_id"), str):
        return packet["observation_id"]
    return None


def action_of(result: Any) -> dict[str, Any] | None:
    if not isinstance(result, dict):
        return None
    action = result.get("action_result")
    if isinstance(action, dict) and isinstance(action.get("action_id"), str):
        return action
    return None


def tool_ok(result: Any) -> bool:
    if isinstance(result, dict):
        if result.get("error") or result.get("success") is False:
            return False
        if result.get("status") == "result_not_recorded":
            return False
    return True


def arguments_of(raw: Any) -> Any:
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except ValueError:
            return {"unparsed_arguments": raw}
    return raw


def recover_tools(source: Source, index: int, call: Mapping[str, Any], consumed: set[int],
                  history_actions: set[str]) -> list[dict[str, Any]]:
    """Tool calls of a round whose public history was never written (run ended mid-round)."""
    output = call.get("output") if isinstance(call.get("output"), dict) else {}
    requested = output.get("tool_calls") if isinstance(output.get("tool_calls"), list) else []
    timing = (call.get("message") or {}).get("call_timing") if isinstance(call.get("message"), dict) else {}
    finished = iso_to_unix((timing or {}).get("finished_at"))
    tools: list[dict[str, Any]] = []
    for item in requested:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name"))
        arguments = arguments_of(item.get("arguments"))
        match = None
        for position, event in enumerate(source.tool_events):
            started = number(event.get("started"))
            if (position not in consumed and event.get("tool") == name
                    and event.get("arguments") == arguments
                    and (finished is None or started is None or started >= finished - 1.0)):
                match = position
                break
        if match is None:
            result: Any = {
                "status": "result_not_recorded",
                "export_note": "The run ended before this round's public history was written; "
                               "no result for this tool call was recovered.",
            }
        else:
            consumed.add(match)
            event = source.tool_events[match]
            result = {
                "export_recovered_from": "private-tool-events.jsonl (round history was never written)",
                "tool_result": event.get("result"),
                "tool_started_unix_s": event.get("started"),
                "tool_finished_unix_s": event.get("finished"),
            }
        tools.append({"name": name, "arguments": arguments, "result": result, "recovered": True})
    # Bind action results that no written round references, in file order, only when unambiguous.
    orphans = sorted(
        (value for key, value in source.action_results.items() if key not in history_actions),
        key=lambda value: (value["_file"].stat().st_mtime, str(value.get("action_id"))),
    )
    submitted = [
        tool for tool in tools
        if isinstance(tool["result"], dict) and isinstance(tool["result"].get("tool_result"), dict)
        and tool["result"]["tool_result"].get("status") == "submitted"
    ]
    if orphans and len(orphans) == len(submitted):
        for tool, orphan in zip(submitted, orphans):
            tool["result"]["action_result"] = {k: v for k, v in orphan.items() if not k.startswith("_")}
            history_actions.add(str(orphan.get("action_id")))
    return tools


def action_line(tool: Mapping[str, Any]) -> str | None:
    action = action_of(tool.get("result"))
    if action is None:
        return None
    result = action.get("result") if isinstance(action.get("result"), dict) else {}
    parts = [f"{tool.get('name')} → {action.get('action_id')}", f"state {action.get('state')}"]
    if result.get("execution_status") is not None:
        parts.append(f"execution_status {result.get('execution_status')}")
    if result.get("failure_code"):
        parts.append(f"failure {result.get('failure_stage')}/{result.get('failure_code')}")
    arms = result.get("arms") if isinstance(result.get("arms"), dict) else {}
    for arm, value in arms.items():
        error = value.get("pose_error") if isinstance(value, dict) else None
        if isinstance(error, dict) and number(error.get("translation_m")) is not None:
            parts.append(f"{arm} pose error {error['translation_m'] * 1000:.1f} mm")
    observation = returned_observation(tool.get("result"))
    if observation:
        parts.append(f"→ {observation}")
    return " · ".join(parts)


def run_context_lines(source: Source, meta: Mapping[str, Any]) -> list[str]:
    config = source.config
    perception = ", ".join(
        f"{key}={json.dumps(config[key])}" for key in PERCEPTION_KEYS if key in config
    ) or "not recorded"
    offline = source.offline
    reward = offline.get("original_reward") if offline else None
    lines = [
        "Source: generic harness (排演场 / robodojo_generic) — NOT an official benchmark run; "
        "official_success is intentionally null.",
        f"Robot: {source.robot or 'not recorded'} · Model: {source.model or 'not recorded'}"
        f" · effort {source.request.get('effort', 'not recorded')}"
        f" · speed {source.request.get('speed', 'not recorded')}",
        f"Task: {source.task} · seed {meta['seed']} (seed_mapping {json.dumps(source.request.get('seed_mapping'))})"
        f" · layout_id {config.get('layout_id')}",
        f"Termination: {meta['termination']} · state {meta['state']}"
        f" · model calls {meta['model_calls']} · physical actions {meta['decisions']}",
        "Original RoboDojo reward (offline, unofficial): "
        + (f"{json.dumps(reward)} · final task condition {json.dumps(offline.get('original_final_task_condition'))}"
           if offline else "not recorded"),
        f"Perception / harness settings: {perception}",
        f"Toolset ({len(source.tool_names)}): {', '.join(source.tool_names) or 'not recorded'}",
    ]
    return lines


def step_text(source: Source, meta: Mapping[str, Any], position: int, total: int,
              report: Mapping[str, Any] | None, tools: list[dict[str, Any]],
              *, generic_round: int, recovered: bool, observation_id: str | None) -> str:
    lines: list[str] = []
    if isinstance(report, dict) and report:
        for key, label in REPORT_FIELDS:
            value = report.get(key)
            lines.append(f"{label}: {value if value not in (None, '') else '(not provided)'}")
        for key, value in report.items():
            if key not in {field for field, _label in REPORT_FIELDS}:
                lines.append(f"{key}: {short_json(value, 600)}")
    else:
        lines.append("(No structured report was recorded for this round.)")
    lines.append("")
    lines.append(FOOTER_MARK)
    lines.append(
        f"Round {position + 1}/{total} (generic round {generic_round}) · current observation "
        f"{observation_id or 'none recorded'} · tool calls {len(tools)}"
        + (" · results recovered/absent: run ended before this round's history was written" if recovered else "")
    )
    names = [str(tool.get("name")) for tool in tools]
    if names:
        lines.append("Tool calls: " + ", ".join(names))
    actions = [line for line in (action_line(tool) for tool in tools) if line]
    if actions:
        lines.append("Physical actions this round:")
        lines.extend(f"  {position + 1}. {line}" for position, line in enumerate(actions))
        if len(actions) > 1:
            lines.append("  (The viewer's single 'Runtime action / Environment receipt' pair shows the "
                         "first action; every action's result is in its tool card.)")
    if position == 0:
        lines.extend(run_context_lines(source, meta))
    else:
        offline = source.offline
        lines.append(
            f"Run: {source.robot or 'robot n/r'} · {source.model or 'model n/r'} · termination "
            f"{meta['termination']} · unofficial original reward "
            f"{json.dumps(offline.get('original_reward')) if offline else 'not recorded'}"
        )
    return "\n".join(lines)


def usage_of(message: Mapping[str, Any] | None) -> dict[str, Any] | None:
    usage = message.get("usage") if isinstance(message, dict) else None
    if not isinstance(usage, dict):
        return None
    totals = usage.get("known_totals") if isinstance(usage.get("known_totals"), dict) else {}
    return {
        **totals,
        "requests_attempted": usage.get("requests_attempted"),
        "complete_by_field": usage.get("complete_by_field"),
        "source": usage.get("source"),
        "note": usage.get("note"),
    }


def runtime_metrics(run_id: str, messages: list[Mapping[str, Any] | None], wall_s: float | None,
                    latencies: list[float]) -> dict[str, Any]:
    """Shape read by viewer/pricing.py; unknown usage stays null, never zero."""
    fields = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens", "total_tokens")
    totals = dict.fromkeys(fields, 0)
    complete = dict.fromkeys(fields, bool(messages))
    request_inputs: list[float] = []
    exchanges = 0
    calls_with_cache = 0
    calls_reported = 0
    for message in messages:
        usage = message.get("usage") if isinstance(message, dict) else None
        if not isinstance(usage, dict):
            complete = dict.fromkeys(fields, False)
            continue
        known = usage.get("known_totals") if isinstance(usage.get("known_totals"), dict) else {}
        flags = usage.get("complete_by_field") if isinstance(usage.get("complete_by_field"), dict) else {}
        for field in fields:
            value = known.get(field)
            if isinstance(value, int) and not isinstance(value, bool) and flags.get(field) is True:
                totals[field] += value
            else:
                complete[field] = False
        for request in usage.get("requests") or []:
            if not isinstance(request, dict):
                continue
            exchanges += 1
            if number(request.get("input_tokens")) is not None:
                request_inputs.append(float(request["input_tokens"]))
            if number(request.get("cached_input_tokens")) is not None:
                calls_reported += 1
                calls_with_cache += request["cached_input_tokens"] > 0
    value = lambda field: totals[field] if complete[field] else None  # noqa: E731
    cache_reported = complete["input_tokens"] and complete["cached_input_tokens"]
    input_tokens, cached = value("input_tokens"), value("cached_input_tokens")
    return {
        "schema": "robodojo-generic.viewer-export.runtime-metrics.v1",
        "shape": "subset of ora.runtime-metrics.v1 read by viewer/pricing.py and the run pages",
        "run_id": run_id,
        "measurement_status": "complete" if all(complete.values()) else "partial_usage_unknown_not_zero",
        "measurement_quality": {
            "request_context": "provider_reported_per_request" if request_inputs else "missing",
            "provider_cache_telemetry": "provider_reported" if cache_reported else "missing",
            "image_inventory": "missing",
        },
        "workload": {
            "input_tokens": input_tokens,
            "cached_input_tokens": cached,
            "uncached_input_tokens": input_tokens - cached if cache_reported else None,
            "output_tokens": value("output_tokens"),
            "reasoning_tokens": value("reasoning_tokens"),
            "total_tokens": value("total_tokens"),
            "model_calls": len(messages),
            "provider_requests": exchanges,
        },
        "cache": {
            "status": "reported" if cache_reported else "unknown",
            "measurement": "provider response usage summed over every request of every model call",
            "cache_read_input_tokens": cached if cache_reported else None,
            "input_tokens_with_cache_read_telemetry": input_tokens if cache_reported else None,
            "token_cache_read_ratio": (cached / input_tokens) if cache_reported and input_tokens else None,
            "call_cache_read_hit_rate": (calls_with_cache / calls_reported) if calls_reported else None,
        },
        "context": {
            "measurement": "provider_reported_request_input_tokens" if request_inputs else "missing",
            "exchange_count": exchanges,
            "request_input_tokens": {
                "mean": sum(request_inputs) / len(request_inputs) if request_inputs else None,
                "p95": percentile(request_inputs, 0.95),
            },
            "peak_request_input_tokens": max(request_inputs) if request_inputs else None,
        },
        "latency": {
            "episode_wall_s": wall_s,
            "agent_turn_s": {"p50": percentile(latencies, 0.5), "p95": percentile(latencies, 0.95)},
        },
        "known_partial_totals": {field: totals[field] for field in fields},
        "complete_by_field": complete,
    }


def termination_of(source: Source) -> tuple[str, str]:
    """(viewer state, termination text) without inferring task success."""
    report = source.trial_report
    returncode = source.launch_status.get("returncode")
    if report.get("termination"):
        return "completed", str(report["termination"])
    if source.host_stop:
        return "stopped", "host_stop: " + short_json(source.host_stop.get("reason") or source.host_stop, 200)
    if report.get("error"):
        last = [line for line in str(report["error"]).strip().splitlines() if line.strip()]
        return "faulted", "worker_error: " + (last[-1].strip()[:200] if last else "unknown")
    if source.has_trial_report:
        return "faulted", "trial_report_without_termination"
    status = source.trial_status
    detail = f"launcher returncode {returncode}" if returncode is not None else "launcher status unknown"
    if status:
        detail += f"; last trial-status {status.get('state')} round {status.get('round')}"
    return "incomplete", f"no_trial_report ({detail})"


def export_run(source: Source, run_root: Path, *, experiment: str, config_name: str | None,
               seed: Any, evidence_tier: str, force_copy: bool, review_video: bool) -> dict[str, Any]:
    run_id = run_root.name
    if run_root.exists():
        if not (run_root / MARKER).is_file():
            raise ExportError(f"{run_root} exists but was not written by this exporter; refusing to replace it")
        shutil.rmtree(run_root)  # unlinks names only; hard-linked source data is untouched
    run_root.mkdir(parents=True)
    writer = Writer(run_root, force_copy=force_copy)
    notes: list[str] = []

    # ---- observations and the join to the harness's own policy-state steps ----
    ordered = source.ordered_observations()
    sequence_of = {
        name: (source.packets[name].get("sequence") if isinstance(source.packets[name].get("sequence"), int) else position)
        for position, name in enumerate(ordered)
    }
    exported_cameras: dict[str, dict[str, dict[str, Any]]] = {}

    def cameras_for(observation_id: str | None) -> dict[str, dict[str, Any]]:
        if not observation_id or observation_id not in source.packets:
            return {}
        if observation_id not in exported_cameras:
            references: dict[str, dict[str, Any]] = {}
            for camera, path in sorted(source.camera_files(observation_id).items()):
                reference = writer.link(
                    path, f"observations/{slug(observation_id)}/{slug(camera)}/rgb{path.suffix.lower()}",
                )
                if reference:
                    references[camera] = reference
            exported_cameras[observation_id] = references
        return exported_cameras[observation_id]

    source_steps: dict[int, dict[str, Any]] = {}
    manifest_steps = source.policy_manifest.get("steps")
    for record in manifest_steps if isinstance(manifest_steps, list) else []:
        if not isinstance(record, dict) or not isinstance(record.get("step"), int):
            continue
        relative = record.get("path")
        path = (source.dir / relative) if isinstance(relative, str) else None
        state = read_object(path) if path and path.is_file() else {}
        if state:
            source_steps[record["step"]] = state
    observation_by_sequence = {sequence: name for name, sequence in sequence_of.items()}
    rewritten_states: dict[int, str] = {}
    for step, state in sorted(source_steps.items()):
        public_id = observation_by_sequence.get(step)
        references = cameras_for(public_id)
        cameras = state.get("cameras") if isinstance(state.get("cameras"), dict) else {}
        for camera, value in cameras.items():
            files = value.get("files") if isinstance(value, dict) else None
            if not isinstance(files, dict):
                continue
            original = files.get("rgb_lossless_png")
            reference = references.get(camera)
            if reference:
                files["rgb_lossless_png"] = {
                    **reference,
                    "export_note": "path rewritten to the policy-visible public JPEG inside this export; "
                                   "the key name is kept only because the viewer reads it",
                    "recorded_reference": original,
                }
            elif isinstance(original, dict):
                files["rgb_lossless_png"] = {"path": None, "export_note": "no exportable image", "recorded_reference": original}
        state["viewer_export"] = {
            "schema": EXPORT_SCHEMA,
            "joined_public_observation_id": public_id,
            "join": "public packet.sequence == policy-state step",
            "note": "Copy of the harness policy-state step; only rgb paths were rewritten. "
                    "Depth/calibration references still name private-observations files that are not exported.",
        }
        relative = f"generic-policy-state/steps/step-{step:04d}.json"
        writer.json(relative, state)
        rewritten_states[step] = relative

    # ---- rounds ----
    indexes = sorted(set(source.calls) | set(source.history))
    total = len(indexes)
    state, termination = termination_of(source)
    history_actions: set[str] = set()
    for entry in source.history.values():
        for tool in entry.get("tool_results") or []:
            action = action_of(tool.get("result")) if isinstance(tool, dict) else None
            if action:
                history_actions.add(action["action_id"])
    consumed_events: set[int] = set()
    rounds: list[dict[str, Any]] = []
    for index in indexes:
        call = source.calls.get(index) or {}
        entry = source.history.get(index)
        output = call.get("output") if isinstance(call.get("output"), dict) else {}
        message = call.get("message") if isinstance(call.get("message"), dict) else None
        if message is None and index < len(source.token_usage) and isinstance(source.token_usage[index], dict):
            message = source.token_usage[index]
        recovered = entry is None
        if entry is not None:
            tools = [
                {"name": str(tool.get("name")), "arguments": tool.get("arguments"), "result": tool.get("result")}
                for tool in entry.get("tool_results") or [] if isinstance(tool, dict)
            ]
            report = entry.get("report") if isinstance(entry.get("report"), dict) else output.get("report")
        else:
            tools = recover_tools(source, index, call, consumed_events, history_actions)
            report = output.get("report")
        timing = message.get("call_timing") if isinstance(message, dict) and isinstance(message.get("call_timing"), dict) else {}
        rounds.append({
            "index": index, "tools": tools, "report": report if isinstance(report, dict) else None,
            "message": message, "recovered": recovered,
            "started": iso_to_unix(timing.get("started_at")), "finished": iso_to_unix(timing.get("finished_at")),
            "timing": timing,
        })
    decisions = sum(1 for item in rounds for tool in item["tools"] if action_of(tool["result"]))
    refused = sum(
        1 for item in rounds for tool in item["tools"]
        if isinstance(tool["result"], dict) and str(tool["result"].get("error", "")).startswith("tool_refused")
    )
    model_calls = source.trial_report.get("model_calls")
    if not isinstance(model_calls, int) or isinstance(model_calls, bool):
        model_calls = len(source.calls)
    meta = {
        "seed": seed, "termination": termination, "state": state, "model_calls": model_calls,
        "decisions": decisions,
    }

    main_camera = None
    for step_state in source_steps.values():
        if isinstance(step_state.get("main_camera"), str):
            main_camera = step_state["main_camera"]
            break
    instruction = source.task_instruction.get("instruction")
    if not instruction:
        instruction = next((s.get("task_instruction") for s in source_steps.values() if s.get("task_instruction")), None)
    max_calls = source.request.get("max_model_calls")

    events: list[dict[str, Any]] = []
    agent_events: list[dict[str, Any]] = []
    state_records: list[dict[str, Any]] = []
    bound_actions: set[str] = set()
    receipt_links: dict[str, dict[str, Any]] = {}
    timestamps: list[float] = []
    latencies: list[float] = []
    counters = Counter()

    def agent(kind: str, **fields: Any) -> dict[str, Any]:
        record = {"type": kind, "seq": len(agent_events), "event_id": f"export-agent-{len(agent_events):06d}", **fields}
        agent_events.append(record)
        return record

    current = ordered[0] if ordered else None
    previous_had_action = False
    for position, item in enumerate(rounds):
        index = item["index"]
        observation_id = current
        references = cameras_for(observation_id)
        packet = source.packets.get(observation_id or "", {})
        if main_camera is None and references:
            main_camera = "head" if "head" in references else sorted(references)[0]
        source_step = sequence_of.get(observation_id) if observation_id else None
        source_state = source_steps.get(source_step, {}) if isinstance(source_step, int) else {}
        packet_cameras = packet.get("cameras") if isinstance(packet.get("cameras"), dict) else {}
        cameras: dict[str, Any] = {}
        for camera, reference in references.items():
            described = packet_cameras.get(camera) if isinstance(packet_cameras.get(camera), dict) else {}
            size = described.get("native_size") if isinstance(described.get("native_size"), list) else [None, None]
            cameras[camera] = {
                "width": size[0] if len(size) == 2 else None, "height": size[1] if len(size) == 2 else None,
                "rgb_encoding": described.get("rgb_encoding"),
                "files": {"rgb_lossless_png": {
                    **reference,
                    "export_note": "policy-visible public image (JPEG quality 75 unless stated); the key name "
                                   "is the one the viewer reads and does not assert PNG/lossless",
                }},
            }
        remaining = {
            "model_calls_including_this_round": (max_calls - index) if isinstance(max_calls, int) else None,
            "native_control_ticks": packet.get("remaining_native_control_ticks"),
        }
        state_document = {
            "schema": "robodojo-generic.viewer-export.policy-state.v1",
            "step": index, "generic_round": index, "run_id": run_id,
            "cause": "initial" if position == 0 else (
                "after_action" if previous_had_action else "no_world_action_in_previous_round"),
            "task_instruction": instruction,
            "main_camera": main_camera,
            "observation": {
                "id": observation_id, "sequence": packet.get("sequence"),
                "captured_unix_s": packet.get("captured_unix_s"),
                "simulation_seconds": packet.get("simulation_seconds"),
                "project_seconds": packet.get("project_seconds"),
            },
            "cameras": cameras,
            "proprioception": packet.get("proprioception"),
            "remaining_budget": remaining,
            "source_policy_state": {
                "step": source_step if source_state else None,
                "observation_id": (source_state.get("observation") or {}).get("id") if source_state else None,
                "cause": source_state.get("cause") if source_state else None,
                "exported_copy": rewritten_states.get(source_step) if isinstance(source_step, int) else None,
                "join": "public packet.sequence == policy-state step",
            },
            "viewer_export": {
                "schema": EXPORT_SCHEMA,
                "note": "Synthesized per model round. The images are the public observation that was current "
                        "when this round's model call started; whether the model opened each file is not recorded.",
            },
        }
        state_path = f"policy-state/steps/step-{index:04d}.json"
        target = writer.json(state_path, state_document)
        state_records.append({
            "step": index, "path": state_path, "sha256": sha256_file(target),
            "observation_id": observation_id, "generic_round": index,
        })

        started, finished = item["started"], item["finished"]
        timestamps.extend(value for value in (started, finished, number(packet.get("captured_unix_s"))) if value is not None)
        if started is not None and finished is not None:
            latencies.append(finished - started)
        call_id = f"round-{index:04d}"
        events.append({
            "type": "observation",
            "observation_id": observation_id or f"{call_id}-no-public-observation",
            "policy_state": {"step": index}, "generic_round": index, "unix_s": started,
            "observation_captured_unix_s": packet.get("captured_unix_s"),
            "context": {"main_camera": main_camera, "remaining_budget": remaining},
        })
        text = step_text(source, meta, position, total, item["report"], item["tools"],
                         generic_round=index, recovered=item["recovered"], observation_id=observation_id)
        message = item["message"] if isinstance(item["message"], dict) else {}
        agent("provider_request", model_call_id=call_id, observation_step=index, unix_s=started,
              payload={"provider_protocol": "codex-cli via generic harness", "model": source.model,
                       "reasoning_effort": message.get("reasoning_effort"),
                       "service_tier": message.get("service_tier")})
        response = agent(
            "provider_response", model_call_id=call_id, observation_step=index, unix_s=finished,
            visibility="recorded_model_output",
            payload={
                "message": {"role": "assistant", "content": text, "reasoning_content": None},
                "usage": usage_of(message),
                "finish_reason": item["timing"].get("status"),
                "content_projection": "structured report rendered as text by ora_viewer_export; "
                                      "footer after the marker line is exporter-added run context",
                "generic_raw_message_content": message.get("content"),
                "generic_call_timing": item["timing"] or None,
            },
        )
        clock = finished

        def stamp(recorded: Any = None) -> tuple[float | None, str]:
            """Recorded time when known; otherwise an order-preserving placeholder, labelled as such."""
            nonlocal clock
            value = number(recorded)
            if value is not None and (clock is None or value >= clock):
                clock = value
                return value, "recorded"
            if clock is None:
                return None, "not_recorded"
            clock += 0.001
            return clock, "order_placeholder_after_model_call_finished (tool time not recorded)"

        step_bound = False
        had_action = False
        for ordinal, tool in enumerate(item["tools"]):
            name, arguments, result = tool["name"], tool["arguments"], tool["result"]
            tool_call_id = f"r{index:04d}-t{ordinal:02d}"
            ok = tool_ok(result)
            action = action_of(result)
            action_result = action.get("result") if action and isinstance(action.get("result"), dict) else {}
            counters["tools"] += 1
            counters["tool_errors"] += not ok
            proposed_at, proposed_basis = stamp()
            proposal = agent(
                "tool_call_proposed", model_call_id=call_id, tool_call_id=tool_call_id,
                observation_step=index, unix_s=proposed_at, unix_s_basis=proposed_basis,
                causal_parent_id=response["event_id"],
                payload={"name": name, "arguments": arguments,
                         "effect": "world_mutation" if action else "read_or_compute"},
            )
            result_at, result_basis = stamp(action_result.get("finished_unix_s") if action else None)
            if isinstance(result, dict) and number(result.get("tool_finished_unix_s")) is not None and result_basis != "recorded":
                result_at, result_basis = stamp(result.get("tool_finished_unix_s"))
            if result_at is not None and result_basis == "recorded":
                timestamps.append(result_at)
            result_file = writer.json(f"tool-results/{call_id}-t{ordinal:02d}-{slug(name)}.json", result)
            artifact = {
                "path": result_file.relative_to(run_root).as_posix(), "sha256": sha256_file(result_file),
                "bytes": result_file.stat().st_size, "media_type": "application/json",
            }
            runtime_event = {
                "type": "tool_result" if ok else "tool_error", "tool": name, "arguments": arguments,
                "result": result, "tool_call_id": tool_call_id, "generic_round": index,
                "unix_s": result_at, "unix_s_basis": result_basis,
            }
            if not ok:
                runtime_event["error"] = result
            if tool.get("recovered"):
                runtime_event["recovered_without_public_history"] = True
            receipt_ref = None
            if action and action["action_id"] in source.receipts:
                receipt_path, _receipt = source.receipts[action["action_id"]]
                receipt_ref = receipt_links.get(action["action_id"]) or writer.link(
                    receipt_path, f"receipts/{receipt_path.name}")
                if receipt_ref:
                    receipt_links[action["action_id"]] = receipt_ref
                    runtime_event["execution_receipt_ref"] = receipt_ref
            events.append(runtime_event)
            agent("tool_result", model_call_id=call_id, tool_call_id=tool_call_id, observation_step=index,
                  unix_s=result_at, unix_s_basis=result_basis, causal_parent_id=proposal["event_id"],
                  visibility="policy_visible", artifact_ref=artifact, payload={"name": name, "ok": ok})

            # Images this tool returned to the policy: previews it published, and a new observation.
            images: list[dict[str, Any]] = []
            previews = result.get("public_previews") if isinstance(result, dict) else None
            for preview in previews if isinstance(previews, list) else []:
                path = source.public_file(preview.get("path") if isinstance(preview, dict) else None)
                if path is None:
                    counters["tool_previews_missing"] += 1
                    continue
                relative = path.relative_to(source.public.resolve()).as_posix()
                reference = writer.link(path, "/".join(slug(part) for part in relative.split("/")))
                if reference:
                    images.append({**reference, "role": "tool_public_preview",
                                   "recorded_reference": preview})
            produced = returned_observation(result)
            if produced and produced in source.packets and produced != observation_id and (
                    action or (isinstance(result, dict) and "packet" in result)):
                for camera, reference in cameras_for(produced).items():
                    images.append({**reference, "role": "returned_observation", "camera": camera,
                                   "observation_id": produced})
            for image in images:
                counters["tool_images"] += 1
                agent("tool_image", model_call_id=call_id, tool_call_id=tool_call_id, observation_step=index,
                      unix_s=result_at, unix_s_basis=result_basis, visibility="policy_visible",
                      artifact_ref={key: image[key] for key in ("path", "sha256", "bytes", "media_type") if key in image},
                      payload={key: value for key, value in image.items()
                               if key in {"role", "camera", "observation_id"}})

            if action:
                had_action = True
                action_id = action["action_id"]
                counters["actions"] += 1
                if not step_bound and action_id not in bound_actions:
                    step_bound = True
                    bound_actions.add(action_id)
                    public_action = {"action_id": action_id, "action": name, "arguments": arguments}
                    submitted_at = number(action_result.get("started_unix_s"))
                    events.append({"type": "action_submitted", "action": public_action,
                                   "tool_call_id": tool_call_id, "generic_round": index,
                                   "unix_s": submitted_at if submitted_at is not None else result_at})
                    if action_id in source.receipts:
                        record = {
                            "receipt": source.receipts[action_id][1],
                            "path": receipt_ref["path"] if receipt_ref else None,
                            "source": "generic harness receipts/ (environment execution record)",
                        }
                    elif isinstance(source.action_results.get(action_id, {}).get("result"), dict):
                        record = {"receipt": source.action_results[action_id]["result"],
                                  "source": "generic harness action-results/ (latest queryable state)"}
                    elif action_result:
                        record = {"receipt": action_result, "source": "tool-time public action_result"}
                    else:
                        latest = source.action_results.get(action_id, action)
                        record = {"receipt": {
                            "action_id": action_id, "action": name, "status": latest.get("state"),
                            "terminal": latest.get("terminal"), "error": latest.get("error"),
                            "export_note": "no execution receipt was recorded for this action",
                        }, "source": "action state only"}
                    events.append({"type": "motion_receipt", "record": record,
                                   "tool_call_id": tool_call_id, "generic_round": index, "unix_s": result_at})
                    counters["bound_actions"] += 1
                    agent("action_proposed", model_call_id=call_id, tool_call_id=tool_call_id,
                          observation_step=index, unix_s=result_at, unix_s_basis=result_basis,
                          visibility="control_only", payload={"action_id": action_id, "name": name})
                    agent("environment_receipt", model_call_id=call_id, tool_call_id=tool_call_id,
                          observation_step=index, unix_s=result_at, unix_s_basis=result_basis,
                          visibility="control_only", payload={"action_id": action_id})
                else:
                    counters["unbound_actions"] += 1
            if produced and produced in source.packets and (
                    current is None or sequence_of[produced] >= sequence_of.get(current, -1)):
                current = produced
        previous_had_action = had_action

    if counters["unbound_actions"]:
        notes.append(f"{counters['unbound_actions']} physical action(s) share a model round with an earlier "
                     "action; they appear as tool cards (with results) but not as the step's Runtime action.")
    if counters["tool_previews_missing"]:
        notes.append(f"{counters['tool_previews_missing']} tool preview image(s) referenced by results were not found.")
    if not rounds:
        notes.append("No model round was recorded; the run page has no steps.")
    if rounds and not ordered:
        notes.append("No public observations were recorded; steps have no images.")
    referenced = {record["observation_id"] for record in state_records} | set(exported_cameras)
    unreferenced = [name for name in ordered if name not in referenced]
    if unreferenced:
        notes.append(f"{len(unreferenced)} public observation(s) are not referenced by any round and were not exported.")

    # ---- run-level files ----
    for step_time in (number(result.get("finished_unix_s")) for _path, result in source.receipts.values()):
        if step_time is not None:
            timestamps.append(step_time)
    started_unix = min(timestamps) if timestamps else None
    finished_unix = max(timestamps) if timestamps else None
    wall = finished_unix - started_unix if started_unix is not None and finished_unix is not None else None
    try:
        launch_created = (source.dir / "request.json").stat().st_mtime
    except OSError:
        launch_created = started_unix
    fingerprint = source.dir / "source-fingerprint.json"
    fingerprint_sha = sha256_file(fingerprint) if fingerprint.is_file() else None
    robot, model = source.robot, source.model
    descriptor = config_name or "/".join([
        robot or "robot-unrecorded", model or "model-unrecorded",
        f"backends-{source.config.get('model_backends', 'unrecorded')}"
        + ("+scene-truth" if source.config.get("privileged_scene_info") else ""),
    ])
    writer.json("plan.json", {
        "schema": "robodojo-generic.viewer-export.plan.v1",
        "experiment": experiment, "config": descriptor,
        "milestone": f"generic-harness/{source.request.get('mode') or source.trial_report.get('mode') or 'mode-unrecorded'}",
        "task": source.task, "seed": seed, "evidence_tier": evidence_tier,
        "runtime": {
            "kind": "robodojo_generic", "main_camera": main_camera or "head", "robot": robot,
            "layout_id": source.config.get("layout_id"),
            **{key: source.config[key] for key in PERCEPTION_KEYS if key in source.config},
        },
        "policy": {
            "kind": "codex-cli-generic-harness", "model": model or "—",
            "effort": source.request.get("effort"), "speed": source.request.get("speed"),
            "max_model_calls": max_calls,
        },
        "source": {
            "commit": fingerprint_sha[:12] if fingerprint_sha else "unknown",
            "commit_meaning": "first 12 hex of sha256(source-fingerprint.json) of the generic harness; not a git commit",
            "source_fingerprint_sha256": fingerprint_sha,
        },
        "generic_harness": {
            "official_benchmark": False,
            "source_run": str(source.dir), "formal_id": source.dir.name,
            "request": source.request, "toolset": source.tool_names,
        },
    })
    summary = {
        "state": state, "official_success": None, "termination": termination,
        "official_success_note": "null by design: generic-harness runs are not official benchmark results",
    }
    writer.json("status.json", summary)
    writer.json("result.json", {
        **summary,
        "started_unix_s": started_unix, "finished_unix_s": finished_unix, "wall_duration_s": wall,
        "decisions": decisions, "refused_proposals": refused, "model_calls": model_calls,
        "time_basis": "min/max of recorded model-call, observation and action timestamps",
        "launcher": source.launch_status or None,
        "harness_checks_passed": source.trial_report.get("passed"),
        "unofficial_offline_evaluation": source.offline or None,
    })
    writer.json("launch.json", {"created_unix_s": launch_created,
                                "created_basis": "mtime of the source request.json"})
    if source.offline:
        writer.json("evaluation.json", {
            "schema": "robodojo-generic.viewer-export.evaluation.v1",
            "status": "unofficial: original_reward=" + json.dumps(source.offline.get("original_reward"))
                      + ", final_condition=" + json.dumps(source.offline.get("original_final_task_condition")),
            "official_success": None,
            "offline_evaluation": source.offline,
            "note": "Offline read of the original RoboDojo reward by the generic harness. Not an ORA "
                    "evaluation, not sealed, never 'valid'.",
        })
    writer.json("runtime-metrics.json", runtime_metrics(
        run_id, [item["message"] for item in rounds], wall, latencies))
    writer.jsonl("events.jsonl", events)
    writer.jsonl("agent-events.jsonl", agent_events)
    writer.json("policy-state/manifest.json", {
        "schema": "robodojo-generic.viewer-export.policy-state-manifest.v1",
        "run_id": run_id, "finalized": True, "steps": state_records,
        "note": "One synthesized state per generic model round (not per harness observation).",
        "source_manifest": {key: source.policy_manifest.get(key) for key in ("schema", "run_id", "manifest_sha256")
                            if key in source.policy_manifest} or None,
    })
    for name in SOURCE_COPIES:
        writer.link(source.dir / name, f"source/{name}", digest=False)
    videos: list[str] = []
    if review_video:
        try:
            names = sorted(os.listdir(source.dir / "review-video"))
        except OSError:
            names = []
        for name in names:
            if name.endswith((".mp4", ".json")):
                reference = writer.link(source.dir / "review-video" / name, f"review-video/{name}", digest=False)
                if reference and name.endswith(".mp4"):
                    videos.append(reference["path"])
    image_count = sum(len(value) for value in exported_cameras.values())
    report = {
        "schema": EXPORT_SCHEMA, "exporter_version": EXPORTER_VERSION,
        "run_id": run_id, "experiment": experiment, "config": descriptor,
        "source_run": str(source.dir), "exported_unix_s": time.time(),
        "official_success": None, "sealed": False,
        "counts": {
            "rounds": len(rounds), "rounds_without_public_history": sum(item["recovered"] for item in rounds),
            "observations_exported": len([value for value in exported_cameras.values() if value]),
            "observation_images": image_count, "tool_images": counters["tool_images"],
            "tools": counters["tools"], "tool_errors": counters["tool_errors"],
            "physical_actions": counters["actions"], "actions_bound_to_steps": counters["bound_actions"],
            "receipts_linked": len(receipt_links), "source_policy_state_steps": len(rewritten_states),
        },
        "review_videos": videos,
        "storage": dict(writer.stats),
        "notes": notes,
    }
    writer.json(MARKER, report)
    report["storage"] = dict(writer.stats)
    return report


# --------------------------------------------------------------------------- planning / CLI

def plan_jobs(args: argparse.Namespace) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    if args.manifest:
        manifest = read_json(Path(args.manifest))
        if not isinstance(manifest, dict):
            raise ExportError(f"manifest is not a JSON object: {args.manifest}")
        generic_root = Path(args.generic_root)
        for config_name, entries in manifest.items():
            if args.only_config and config_name not in args.only_config:
                continue
            for entry in entries if isinstance(entries, list) else []:
                if not isinstance(entry, dict) or not entry.get("task") or not entry.get("run"):
                    continue
                jobs.append({
                    "run_dir": generic_root / str(entry["task"]) / str(entry["run"]),
                    "experiment": slug(args.experiment or config_name),
                    "config": str(config_name), "seed": entry.get("seed"),
                })
    for run_dir in args.run_dirs:
        jobs.append({"run_dir": Path(run_dir), "experiment": slug(args.experiment or "generic-harness"),
                     "config": args.config, "seed": args.seed})
    if args.limit:
        jobs = jobs[: args.limit]
    return jobs


def assign_run_ids(jobs: list[dict[str, Any]], workspace: Path) -> None:
    """<task>-s<seed>-<formal-id>, made unique across the whole workspace deterministically."""
    for job in jobs:
        source = job.get("source")
        task = source.task if source else job["run_dir"].parent.name
        seed = job["seed"] if job["seed"] is not None else (source.seed if source else None)
        job["seed"] = seed
        job["base_id"] = slug(f"{task}-s{seed if seed is not None else 'NA'}-{job['run_dir'].name}")
    planned = Counter(job["base_id"] for job in jobs)
    used: dict[str, tuple[str, str]] = {}
    for job in jobs:
        run_id = job["base_id"]
        elsewhere = [
            path for path in workspace.glob(f"*/runs/{run_id}")
            if path.parent.parent.name != job["experiment"]
        ]
        if planned[run_id] > 1 or elsewhere:
            run_id = f"{run_id}.{job['experiment']}"
        if run_id in used:
            run_id = f"{run_id}.{slug(job['config'] or 'config')}"
        if run_id in used:
            raise ExportError(f"cannot derive a unique run id for {job['run_dir']} ({run_id})")
        used[run_id] = (job["experiment"], str(job["run_dir"]))
        job["run_id"] = run_id


def check_workspace(workspace: Path) -> None:
    absolute, mount = os.path.abspath(workspace), os.path.abspath(DATA_MOUNT)
    if absolute == mount or absolute.startswith(mount + os.sep):
        # .isaac-test-data is only a mount entry; never create data there when the container is absent.
        if not os.path.ismount(DATA_MOUNT):
            raise ExportError(
                f"{DATA_MOUNT} is not mounted (run `python3 work/isaac_storage.py`); refusing to write to the system disk"
            )
    workspace.mkdir(parents=True, exist_ok=True)
    probe = workspace / f".write-probe-{os.getpid()}"
    try:
        probe.write_text("")
        probe.unlink()
    except OSError as error:
        raise ExportError(f"workspace is not writable: {workspace}: {error}") from error


def write_index(workspace: Path) -> None:
    rows = []
    for marker in sorted(workspace.glob(f"*/runs/*/{MARKER}")):
        value = read_object(marker)
        rows.append({
            "experiment": marker.parent.parent.parent.name, "run_id": marker.parent.name,
            "source_run": value.get("source_run"), "config": value.get("config"),
            "exported_unix_s": value.get("exported_unix_s"),
        })
    target = workspace / "export-index.json"
    temporary = workspace / f".export-index.{os.getpid()}.tmp"
    temporary.write_text(json.dumps({"schema": EXPORT_SCHEMA, "runs": rows}, ensure_ascii=False, indent=1) + "\n",
                         encoding="utf-8")
    os.replace(temporary, target)


def verify_with_viewer(workspace: Path, run_ids: list[str], ora_root: Path, *, http: bool) -> bool:
    """Run the viewer's own registry / trajectory / process compilers on exported runs (no server)."""
    sys.dont_write_bytecode = True  # the ORA checkout is read-only for this tool: no __pycache__ writes
    sys.path.insert(0, str(ora_root))
    try:
        from viewer.pricing import estimate_run_cost
        from viewer.process_timeline import compile_process_timeline
        from viewer.registry import discover_run_roots, registry, visible_runs
        from viewer.trajectory import compile_raw_trajectory, compile_trajectory
    except Exception as error:  # the viewer needs ORA's own interpreter
        print(f"VERIFY-SKIP\tcannot import the viewer ({type(error).__name__}: {error}); "
              f"run with {ora_root}/.venv/bin/python", flush=True)
        return False
    workspace = workspace.resolve()
    roots = list(discover_run_roots([workspace]))
    registrations = {run.run_id: run for run in registry(roots, inspect_video=False)}
    listed = {view: {run.run_id for run in visible_runs(registrations.values(), view=view)}
              for view in ("formal", "attempts", "all")}
    healthy = True
    for run_id in run_ids:
        registration = registrations.get(run_id)
        if registration is None:
            print(f"VERIFY-FAIL\t{run_id}\tnot discovered by viewer.registry")
            healthy = False
            continue
        root = registration.root
        try:
            trajectory = compile_trajectory(root)
            process = compile_process_timeline(root, trajectory)
            raw = compile_raw_trajectory(root)
            cost = estimate_run_cost(root)
        except Exception as error:
            print(f"VERIFY-FAIL\t{run_id}\t{type(error).__name__}: {error}")
            healthy = False
            continue
        steps = trajectory["steps"]
        images = [image for step in steps for image in step["images"]]
        unresolved = [
            image["path"] for step in steps for image in step["images"] + step["after_images"]
            if not (root / image["path"]).resolve().is_relative_to(root) or not (root / image["path"]).is_file()
        ]
        expected_steps = read_object(root / MARKER).get("counts", {}).get("rounds")
        problems = []
        if len(steps) != expected_steps:
            problems.append(f"steps {len(steps)} != rounds {expected_steps}")
        if unresolved:
            problems.append(f"{len(unresolved)} unresolved images")
        if registration.official_success is not None or registration.sealed or registration.category == "formal":
            problems.append("run must be unsealed, unscored and non-formal")
        if run_id in listed["formal"] or run_id not in listed["all"]:
            problems.append("unexpected registry view membership")
        if process["issues"]:
            problems.append(f"{len(process['issues'])} process issues")
        if process["unmapped_events"]:
            problems.append(f"{len(process['unmapped_events'])} unmapped agent events")
        block_issues = Counter(issue for event in process["events"] for issue in event.get("issues") or [])
        if block_issues:
            problems.append(f"process block issues {dict(block_issues)}")
        healthy = healthy and not problems
        print("\t".join([
            "VERIFY-OK" if not problems else "VERIFY-FAIL", run_id,
            f"category={registration.category}", f"state={registration.state}",
            f"official_success={registration.official_success}", f"evaluation={registration.evaluation!r}",
            f"views=attempts:{run_id in listed['attempts']},all:{run_id in listed['all']},formal:{run_id in listed['formal']}",
            f"steps={len(steps)}", f"steps_with_images={sum(bool(step['images']) for step in steps)}",
            f"images={len(images)} (rgb {sum(image.get('kind') == 'rgb' for image in images)}, "
            f"tool {sum(image.get('kind') == 'tool_image' for image in images)}) unresolved={len(unresolved)}",
            f"steps_with_model_text={sum(any(call.get('messages') for call in step['model_calls']) for step in steps)}",
            f"tools={sum(len(step['tools']) for step in steps)}",
            f"actions={sum(bool(step['action']) for step in steps)}",
            f"receipts={sum(bool(step['receipt']) for step in steps)}",
            f"process_events={len(process['events'])} native_responses={process['coverage']['native_responses']}",
            f"raw_events={len(raw['events'])}", f"cost={cost.get('status')}",
            *problems,
        ]), flush=True)
    if http:
        import viewer.app as viewer_app

        viewer_app.app.config["VIEWER_OUTPUT_ROOTS"] = [workspace]
        try:
            client = viewer_app.app.test_client()
            urls = ["/?view=all", "/?view=attempts", "/?view=formal"]
            for run_id in run_ids:
                registration = registrations.get(run_id)
                if registration is None:
                    continue
                trajectory = compile_trajectory(registration.root)
                first = next((image["path"] for step in trajectory["steps"] for image in step["images"]), None)
                urls += [f"/run/{run_id}", f"/api/run/{run_id}/trajectory", f"/api/run/{run_id}/process",
                         f"/api/run/{run_id}/cost", f"/run/{run_id}/trajectory/raw", f"/run/{run_id}/raw",
                         f"/experiment/{registration.experiment}/runs",
                         f"/run/{run_id}/composition", f"/api/run/{run_id}/presentation-video"]
                if first:
                    urls.append(f"/artifact/{run_id}/{first}")
            seen: set[str] = set()
            for url in urls:
                if url in seen:
                    continue
                seen.add(url)
                response = client.get(url)
                listed_ok = ""
                if url.startswith("/?view="):
                    body = response.get_data(as_text=True)
                    listed_ok = f"\truns_listed={sum(f'/run/{run_id}' in body for run_id in run_ids)}/{len(run_ids)}"
                print(f"HTTP\t{response.status_code}\t{url}\t{len(response.data)} bytes{listed_ok}", flush=True)
                expected_other = url.endswith(("/composition", "/presentation-video"))
                if response.status_code != 200 and not expected_other:
                    healthy = False
        finally:
            viewer_app.app.config.pop("VIEWER_OUTPUT_ROOTS", None)
    return healthy


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export generic-harness runs into the ORA run-viewer layout (derived, unsealed, unscored).")
    parser.add_argument("run_dirs", nargs="*", help="generic run directories, e.g. .../generic/deposit_coin/formal-c4a33c1f")
    parser.add_argument("--manifest", help="JSON {config_name: [{task, seed, run}]}; runs live at <generic-root>/<task>/<run>")
    parser.add_argument("--generic-root", default=str(DEFAULT_GENERIC_ROOT), help="root of generic runs for --manifest")
    parser.add_argument("--only-config", action="append", default=[], help="with --manifest: export only this config (repeatable)")
    parser.add_argument("--limit", type=int, default=0, help="export at most N runs (for a quick trial)")
    parser.add_argument("--workspace", default=str(DEFAULT_WORKSPACE), help="export workspace (viewer --outputs-root)")
    parser.add_argument("--experiment", help="experiment directory/name; default: manifest config name, or generic-harness")
    parser.add_argument("--config", help="config label for RUN_DIR arguments (default: robot/model/backends)")
    parser.add_argument("--seed", help="seed label for RUN_DIR arguments (default: native_environment_seed)")
    parser.add_argument("--evidence-tier", default="behavioral",
                        help="plan.evidence_tier (default behavioral → viewer tab 'Behavioral'; never 'Formal' without a seal)")
    parser.add_argument("--copy", action="store_true", help="copy instead of hard-linking images and evidence")
    parser.add_argument("--no-review-video", action="store_true", help="do not link review-video/*.mp4 into the export")
    parser.add_argument("--verify-with-viewer", action="store_true",
                        help="after exporting, run the viewer's registry/trajectory/process compilers (needs ORA/.venv python)")
    parser.add_argument("--verify-http", action="store_true",
                        help="with --verify-with-viewer: also GET the pages through Flask's in-process test client")
    parser.add_argument("--ora-root", default=str(DEFAULT_ORA_ROOT), help="ORA checkout providing the viewer (read-only)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.run_dirs and not args.manifest:
        build_parser().error("give RUN_DIR arguments and/or --manifest")
    workspace = Path(args.workspace).expanduser()
    try:
        check_workspace(workspace)
        jobs = plan_jobs(args)
    except ExportError as error:
        print(f"ERROR\t{error}", file=sys.stderr)
        return 2
    workspace = workspace.resolve()
    failures = 0
    ready: list[dict[str, Any]] = []
    for job in jobs:
        try:
            source = Source(job["run_dir"])
            if source.dir == workspace or source.dir.is_relative_to(workspace) or workspace.is_relative_to(source.dir):
                raise ExportError("source run and export workspace overlap")
            job["source"] = source
            ready.append(job)
        except ExportError as error:
            failures += 1
            print(f"FAIL\t{job['run_dir']}\t{error}", flush=True)
    try:
        assign_run_ids(ready, workspace)
    except ExportError as error:
        print(f"ERROR\t{error}", file=sys.stderr)
        return 2
    exported: list[str] = []
    totals = Counter()
    for job in ready:
        run_root = workspace / job["experiment"] / "runs" / job["run_id"]
        try:
            report = export_run(
                job["source"], run_root, experiment=job["experiment"], config_name=job["config"],
                seed=job["seed"], evidence_tier=args.evidence_tier, force_copy=args.copy,
                review_video=not args.no_review_video,
            )
        except Exception as error:  # one unreadable run must not stop a batch
            failures += 1
            print(f"FAIL\t{job['run_dir']}\t{type(error).__name__}: {error}", flush=True)
            continue
        exported.append(job["run_id"])
        counts, storage = report["counts"], report["storage"]
        totals.update(storage)
        new_bytes = storage.get("written_bytes", 0) + storage.get("copy_bytes", 0)
        print("\t".join([
            "OK", job["experiment"], job["run_id"],
            f"rounds={counts['rounds']}", f"obs_images={counts['observation_images']}",
            f"tool_images={counts['tool_images']}", f"tools={counts['tools']}",
            f"actions={counts['physical_actions']}",
            f"new={new_bytes / 1e6:.2f}MB", f"hardlinked={storage.get('hardlink_bytes', 0) / 1e6:.2f}MB",
            *(f"note: {note}" for note in report["notes"]),
        ]), flush=True)
    write_index(workspace)
    print(f"DONE\texported={len(exported)} failed={failures}\tworkspace={workspace}\t"
          f"new={(totals['written_bytes'] + totals['copy_bytes']) / 1e6:.2f}MB "
          f"hardlinked={totals['hardlink_bytes'] / 1e6:.2f}MB", flush=True)
    print(f"VIEW\tcd {args.ora_root} && .venv/bin/python -m viewer.app --outputs-root '{workspace}' "
          f"--host 127.0.0.1 --port 5012   # then open http://127.0.0.1:5012/?view=all", flush=True)
    healthy = True
    if args.verify_with_viewer and exported:
        healthy = verify_with_viewer(workspace, exported, Path(args.ora_root).resolve(), http=args.verify_http)
    return 0 if not failures and healthy else 1


if __name__ == "__main__":
    raise SystemExit(main())
