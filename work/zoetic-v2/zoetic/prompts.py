"""Prompt builder and strict 10-field JSON output schema for Zoetic v2 (M02/M03).

Enforces zero thinking-time disclosure, zero scoring/arms-home leakage in sensor_only and
spatial_open modes, clean_mode operational-advice stripping, dynamic spatial guidance,
experience-card index with non-restrictive exploration notice, and prefix-stable round inputs.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .protocol import CONTROL_PERIOD_S, RunConfig

EXPLORATION_DECLARATION = (
    "A way of doing a step that is not in these records has not been tried here; "
    "it is not ruled out. If you do a step in another way, it is recorded like any other."
)
DEPTH_TOOL_NAMES = ("depth_query",)

REPORT_FIELD_SPECS: tuple[tuple[str, str], ...] = (
    ("observation", "Factual observations from current cameras, depth, and proprioception, citing observation IDs."),
    ("judgement", "Concise summary of the current physical state and plan status."),
    ("uncertainty", "Unmeasured or uncertain quantities and sensor limitations."),
    ("needed_information", "Specific sensor measurements or checks still needed."),
    ("next_action", "Concrete action(s) requested in this round."),
    ("verification", "Measurable physical criterion to check in the next round."),
    ("previous_result", "Outcome of the previous round's actions citing action/observation IDs, or 'none' in round 0."),
    ("target", "The object or place this step acts on, in a few words."),
    ("target_state", "Its state now, as far as this round's observation shows (where it is relative to the robot or to other objects, held or not, upright or not). Write unknown for what you cannot tell."),
    ("previous_step_check", "Whether the verification criterion you wrote last round was met: met, partly, not_met or cannot_tell, followed by the observation or action IDs you base it on. Write none in the first round."),
)
REPORT_FIELDS: tuple[str, ...] = tuple(name for name, _ in REPORT_FIELD_SPECS)

_BASE_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "report": {
            "type": "object",
            "properties": {name: {"type": "string", "description": desc} for name, desc in REPORT_FIELD_SPECS},
            "required": list(REPORT_FIELDS),
            "additionalProperties": False,
        },
        "tool_calls": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "arguments": {"type": "string"}},
                "required": ["name", "arguments"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["report", "tool_calls"],
    "additionalProperties": False,
}


def output_schema() -> dict[str, Any]:
    """Return a fresh copy of the strict 10-field report + tool_calls JSON Schema."""
    return copy.deepcopy(_BASE_OUTPUT_SCHEMA)


def parse_tool_call_entry(entry: Any) -> tuple[str, str | None, str | None]:
    """Validate one tool_calls item (`{'name': str, 'arguments': JSON str}`)."""
    if not isinstance(entry, dict) or set(entry.keys()) != {"name", "arguments"}:
        return "(malformed)", None, "a tool call must be an object with exact keys 'name' and 'arguments'"
    name, arguments = entry.get("name"), entry.get("arguments")
    if not isinstance(name, str) or not name.strip():
        return "(malformed)", None, "tool call 'name' must be a non-empty string"
    if not isinstance(arguments, str):
        return name, None, "tool call 'arguments' must be a JSON-encoded string ('{}' when empty)"
    return name, arguments, None


def validate_turn_output(payload: Any) -> tuple[bool, str | None]:
    """Validate a parsed JSON object against the strict 10-field turn contract."""
    if not isinstance(payload, dict) or set(payload.keys()) != {"report", "tool_calls"}:
        return False, "turn output must be a JSON object with exact keys 'report' and 'tool_calls'"
    report, calls = payload.get("report"), payload.get("tool_calls")
    if not isinstance(report, dict) or set(report.keys()) != set(REPORT_FIELDS):
        return False, f"report must contain exact 10 fields: {list(REPORT_FIELDS)}"
    for key in REPORT_FIELDS:
        if not isinstance(report.get(key), str):
            return False, f"report.{key} must be a string"
    if not isinstance(calls, list):
        return False, "tool_calls must be a JSON list"
    for idx, entry in enumerate(calls):
        _, _, err = parse_tool_call_entry(entry)
        if err is not None:
            return False, f"tool_calls[{idx}]: {err}"
    return True, None


def _format_tool_list(names: Sequence[str]) -> str:
    quoted = [f"`{n}`" for n in names]
    return quoted[0] if len(quoted) == 1 else ", ".join(quoted[:-1]) + " and " + quoted[-1]


def spatial_guidance_block(config: RunConfig, offered_tool_names: Sequence[str] = ()) -> str | None:
    """Build the dynamic spatial guidance paragraph ('off' | 'pointer' | 'first')."""
    if config.spatial_guidance == "off":
        return None
    if config.spatial_guidance not in ("first", "pointer"):
        raise ValueError(f"Unsupported spatial_guidance={config.spatial_guidance!r}")
    offered = set(offered_tool_names)
    sources = [
        "Camera images and calibration: `/public/observations/latest.json` names the current observation folder; "
        "each of `head`, `left_wrist` and `right_wrist` in it has `rgb.jpg`, and each camera's intrinsics and pose "
        "are in its `calibration.json`."
    ]
    if config.depth_enabled:
        d_tools = [n for n in DEPTH_TOOL_NAMES if n in offered]
        line = "Depth (metres, per pixel): `depth.npz` (key `depth`) next to each camera's image"
        if d_tools:
            s_pl, v_pl = ("" if len(d_tools) == 1 else "s"), ("s" if len(d_tools) == 1 else "")
            line += f"; the tool{s_pl} {_format_tool_list(d_tools)} return{v_pl} 3D points from it"
        sources.append(line + ".")
    if config.info_mode in ("spatial_open", "full_feasibility") or "scene_read" in offered:
        sources.append("Object poses and sizes from the simulator: the tool `scene_read`.")
    if config.info_mode == "full_feasibility" or "scene_read_all" in offered:
        sources.append("Complete scene meshes, physics parameters and task files: `scene_read_all` (`/public/task/scene_read_all`).")
    sources.append("The robot itself: joint and gripper readings under `proprioception` in `packet.json`; URDF and meshes in `/public/robot`.")
    sources.append("Results of your earlier actions: `previous_tool_results` in each prompt and `/public/history`.")
    header = (
        "Spatial information first. Every time you read an observation or analyse the situation, start from the "
        "spatial facts before deciding anything else: where each relevant object is, its size and orientation, "
        "where the robot's grippers are, what surrounds the target and what is in the way, and the coordinates "
        "you will move to. Get these from the sources listed below, and base each movement on values you obtained "
        "after the robot last moved. In your report, state which values you used and where they came from.\n"
        "Sources available in this run:"
        if config.spatial_guidance == "first"
        else "Where spatial information is. The following sources give positions, sizes, geometry and coordinates "
        "in this run. Look at them when you need them."
    )
    return header + "\n" + "\n".join(f"* {line}" for line in sources)


def experience_cards_block(experience_cards_dir: str | Path | None) -> str | None:
    """Build `/experience` directory index + user-mandated non-restrictive exploration statement."""
    if not experience_cards_dir:
        return None
    root = Path(experience_cards_dir)
    entries = [f"/experience/{p.relative_to(root).as_posix()}" for p in sorted(root.rglob("*")) if p.is_file() and not p.name.startswith(".")] if root.is_dir() else []
    listing = ", ".join(f"`{e}`" for e in entries) if entries else "`/experience/`"
    return (
        f"Experience records from prior runs are mounted read-only under `/experience` (files: {listing}). "
        f"Counts in those files record how many times an approach was seen in prior runs, not a ranking or requirement. {EXPLORATION_DECLARATION}"
    )


def build_system_prompt(config: RunConfig, task_instruction: str, *, offered_tool_names: Sequence[str] = ()) -> str:
    """Build deterministic system instructions (100% identical across all rounds of a run)."""
    robot_label = "B601 6-DoF arms" if config.robot == "b601" else "ARX X5 arms"
    req_limit = 60 if config.model.startswith("deepseek") else 24
    depth_line = (
        "Each camera folder includes `depth.npz` (float32 optical-axis Z in metres under key `depth`; load with `allow_pickle=False`)."
        if config.depth_enabled
        else "Depth cameras are disabled in this run; only RGB images, camera calibration, and robot proprioception are provided."
    )
    lines = [
        f"You control two simulated {robot_label} in an isolated workspace.",
        f"TASK: {task_instruction.strip()}",
        "Observation pointer `/public/observations/latest.json` gives `obs_id` and `packet_path` (`/public/observations/<obs_id>/packet.json`), which indexes `head`, `left_wrist`, and `right_wrist` native 640x480 RGB JPEG quality 75 (`rgb.jpg`) and `calibration.json` (the full `packet.json` is also supplied as `latest_observation` in each round prompt). " + depth_line,
        "Robot URDF and link meshes are read-only in `/public/robot`. Write your own scripts or derived data in `/work` and notes in `/memory`.",
    ]
    if config.include_skills_lib:
        lines.append("Transparent, readable Python helper functions are provided in `/lib/skills.py` inside the sandbox; you may inspect `/lib/skills.py`, copy and modify helpers in `/work`, or write new methods directly.")
    lines += [
        f"Physics advances only during executed robot actions (1 control tick = {CONTROL_PERIOD_S} s) and pauses while waiting for your reply. "
        f"No new round starts after {config.max_rounds} rounds. Inside one round you have at most {req_limit} model requests; robot tools are requested only via `tool_calls` in your final JSON reply.",
    ]
    if config.dual_arm_tools:
        lines.append(
            "Each arm can be commanded individually (non-commanded arm holds its active target), or left/right arms can move on shared control ticks via `move_line_dual`, `move_joints_dual`, and `run_sync` (with `sync_arrival=true` scaling shorter paths to finish together, and `stop_policy='independent_latch'` default vs `'coupled_stop'` stopping both arms together on planning truncation, guard, or stall); `kinematics_check_dual` pre-checks synchronized trajectories, and `gripper` (`targets_width_m`) drives both grippers together (do not mix `gripper` with arm motion inside one `run_sync` call)."
        )
    receipt_line = (
        "Every action returns a numeric receipt (with `per_arm` breakdown for multi-arm calls) reporting measured or estimated physical quantities and their source without hidden pass/fail tolerances. `finish_episode` records your completion declaration only."
        if config.dual_arm_tools
        else "Every action returns a flat numeric receipt reporting measured or estimated physical quantities and their source without hidden pass/fail tolerances. `finish_episode` records your completion declaration only."
    )
    lines.append(receipt_line)
    if not config.clean_mode:
        lines.append("Verify physical object motion, grasp stability, and placement stability from post-action camera observations and measured receipts rather than command submission alone.")
    if config.info_mode == "full_feasibility":
        lines.append("`scene_read_all` exports the scene USD, object meshes, physics properties, and task source files (including completion conditions for this feasibility test) to `/public/task/scene_read_all/`.")
    if config.mode == "smoke":
        sensor_target = "all three depth arrays" if config.depth_enabled else "all three RGB images and calibration files"
        lines.append(f"This run is an interface smoke check: inspect {sensor_target} and the robot URDF, request `observe`, `run_python`, and one empty-arm move of at most 5 mm, then call `finish_episode`.")
    for extra in (spatial_guidance_block(config, offered_tool_names), experience_cards_block(config.experience_cards_dir)):
        if extra:
            lines.append(extra)
    if config.single_run_memory:
        lines.append("This task run uses one continuous conversation across rounds: round 0 supplies `available_tools`, and later rounds omit unchanged tool definitions so the conversation prefix stays identical.")
    lines.append("Return a single JSON object matching the schema (`report` with all 10 string fields: " + ", ".join(REPORT_FIELDS) + "; and `tool_calls` where each `arguments` is a JSON-encoded string).")
    return "\n\n".join(lines)


def build_run_status(config: RunConfig, *, round_idx: int, ticks_used: int, ticks_allowed: int | None) -> dict[str, Any]:
    """Build per-round budget status without disclosing policy/thinking time seconds."""
    return {
        "round": int(round_idx), "rounds_allowed": int(config.max_rounds),
        "rounds_left_after_this": max(0, int(config.max_rounds) - 1 - int(round_idx)),
        "native_control_ticks_used": int(ticks_used),
        "native_control_ticks_allowed": None if ticks_allowed is None else int(ticks_allowed),
        "note": f"no new round starts after the round limit; one tick is {CONTROL_PERIOD_S} s of simulation",
    }


def build_round_inputs(
    config: RunConfig, *, task_instruction: str, round_idx: int, latest_observation: Mapping[str, Any],
    previous_tool_results: Sequence[Mapping[str, Any]], available_tools: Sequence[Mapping[str, Any]],
    ticks_used: int, ticks_allowed: int | None = None, earlier_rounds: Sequence[Mapping[str, Any]] = (),
    image_paths: Sequence[Path] = (), conversation_continued: bool = False, conversation_restarted: bool = False,
) -> tuple[str, str, list[Path]]:
    """Build `(system_prompt, user_prompt_json, image_paths)` for one analysis-execution round."""
    tool_names = [str(t["name"]) for t in available_tools if isinstance(t, Mapping) and "name" in t]
    system_prompt = build_system_prompt(config, task_instruction, offered_tool_names=tool_names)
    packet: dict[str, Any] = {
        "round": int(round_idx),
        "run_status": build_run_status(config, round_idx=round_idx, ticks_used=ticks_used, ticks_allowed=ticks_allowed),
        "latest_observation": dict(latest_observation),
        "previous_tool_results": list(previous_tool_results),
    }
    if config.single_run_memory and round_idx > 0 and conversation_continued and not conversation_restarted:
        packet["unchanged"] = "system instructions, task, and available_tools from round 0 remain in effect"
    else:
        packet["available_tools"] = list(available_tools)
        if round_idx > 0 and (not config.single_run_memory or conversation_restarted):
            packet["earlier_rounds"] = list(earlier_rounds)
        if conversation_restarted:
            packet["conversation_restarted"] = "the earlier conversation of this task run could not be continued; prior rounds are summarised in earlier_rounds and under /public/history"
    return system_prompt, json.dumps(packet, ensure_ascii=False, sort_keys=True), [Path(p) for p in image_paths]
