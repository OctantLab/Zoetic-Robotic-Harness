"""Core immutable contracts, flat receipts, Pairwise lock, and backend protocols for Zoetic v2.

Pure Python stdlib only: zero simulator, ORA, or GPU imports.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Protocol, Sequence, runtime_checkable

RunMode = Literal["qualification", "formal", "smoke", "acceptance", "settle_check"]
InfoMode = Literal["sensor_only", "spatial_open", "full_feasibility"]
SpatialGuidance = Literal["off", "pointer", "first"]
PolicyKind = Literal["codex_cli", "agy_cli", "kimi_cli", "local_http"]
AgyAuthMode = Literal["api_key", "subscription"]
TablePlaneMode = Literal["declared", "depth_estimate"]
AdmissionMode = Literal["open", "boundary", "strict"]

CONTROL_PERIOD_S = 0.04
PHYSICS_STEP_S = 0.004
PHYSICS_STEPS_PER_TICK = 10
DECLARED_TABLE_TOP_Z_M = 0.765
DECLARED_TABLE_THICKNESS_M = 0.050

ALLOWED_CLI_MODELS = (
    "gpt-6.2-astra",
    "gpt-6-astra",
    "gpt-6.1-terra",
    "gpt-6.1-sol",
    "deepseek-v4-pro",
    "deepseek-flash",
    "MiniMax-M4",
)
ALLOWED_AGY_MODELS = (
    "gemini-4-carbon",
    "gemini-4-neon",
)
ALLOWED_AGY_SUBSCRIPTION_MODELS = (
    "gemini-4-neon-high",
    "gemini-4-neon-xhigh",
    "gemini-4-neon-medium",
    "gemini-4-neon-low",
    "gemini-4-carbon-high",
    "gemini-4-carbon-medium",
    "gemini-4-carbon-low",
    "gemini-4-hydrogen-high",
    "gemini-4-hydrogen-xhigh",
    "gemini-4-hydrogen-medium",
    "gemini-4-hydrogen-low",
    "claude-opus-5-5-high",
    "claude-opus-5-5-medium",
    "claude-opus-5-5-low",
    "claude-sonnet-5-5-high",
    "claude-sonnet-5-5-medium",
    "claude-sonnet-5-5-low",
)


@dataclass(frozen=True)
class RunConfig:
    """Single immutable configuration contract for one task run (zero legacy compatibility flags)."""

    task: str
    mode: RunMode = "formal"
    eval_seed: int = 0
    layout_id: int = 10
    robot: Literal["b601", "arx_x5"] = "b601"
    info_mode: InfoMode = "sensor_only"
    policy_kind: PolicyKind = "codex_cli"
    agy_auth: AgyAuthMode = "api_key"
    model: str = "gpt-6.2-astra"
    speed: Literal["standard", "fast"] = "standard"
    local_endpoint: str | None = None
    clean_mode: bool = True
    include_skills_lib: bool = False
    single_run_memory: bool = True
    experience_cards_dir: str | None = None
    egg_events_only: bool = False
    egg_noise_calibration: str | None = None
    spatial_guidance: SpatialGuidance = "off"
    depth_enabled: bool = True
    physics_device: Literal["cpu", "cuda:0"] = "cpu"
    table_plane_mode: TablePlaneMode = "declared"
    max_rounds: int = 40
    run_all_rounds: bool = False
    policy_time_limit_s: int | None = 3600
    task_time_limit_ticks: int | None = None
    elbow_clearance_min_m: float = 0.0
    inter_arm_clearance_min_m: float = 0.0050
    parallel: bool = True
    record_video: bool = True
    experience_records: bool = True
    dual_arm_tools: bool = True

    admission_mode: AdmissionMode = "open"
    collection_batch: str | None = None
    qualification_proof: str | None = None

    @property
    def direct_start(self) -> bool:
        return self.mode in ("formal", "smoke")

    def validated(self) -> "RunConfig":
        """Validate invariants and apply explicit user-mandated rules."""
        if self.mode not in ("formal", "smoke", "qualification", "acceptance", "settle_check"):
            raise ValueError(f"Unsupported run mode {self.mode!r}")
        if self.egg_events_only and (self.task != 'fill_egg_holder' or self.mode not in ('formal', 'smoke') or self.egg_noise_calibration):
            raise ValueError('--egg-events-only requires formal/smoke fill_egg_holder without calibration')
        if not self.task.isidentifier():
            raise ValueError("task must be a RoboDojo task identifier")
        if self.info_mode not in ("sensor_only", "spatial_open", "full_feasibility"):
            raise ValueError(f"Unsupported information mode {self.info_mode!r}")
        if self.policy_kind not in ("codex_cli", "agy_cli", "kimi_cli", "local_http"):
            raise ValueError(f"Unsupported policy kind {self.policy_kind!r}")
        if self.agy_auth not in ("api_key", "subscription"):
            raise ValueError(f"Unsupported agy_auth {self.agy_auth!r}")
        if self.policy_kind != "agy_cli" and self.agy_auth != "api_key":
            raise ValueError("agy_auth='subscription' requires policy_kind='agy_cli'")
        if self.admission_mode not in ("open", "boundary", "strict"):
            raise ValueError(f"Unsupported admission_mode {self.admission_mode!r}")
        if self.eval_seed not in (0, 1, 2):
            raise ValueError(f"eval_seed must be 0, 1, or 2; got {self.eval_seed}")
        if self.layout_id < 0:
            raise ValueError(f"layout_id must be >= 0; got {self.layout_id}")
        if self.max_rounds < 1 or self.max_rounds > 100:
            raise ValueError(f"max_rounds must be in 1..100; got {self.max_rounds}")
        if self.policy_kind == "codex_cli":
            if self.model not in ALLOWED_CLI_MODELS:
                raise ValueError(f"Unsupported CLI model {self.model!r}")
            if self.model.startswith("deepseek") and self.speed != "standard":
                raise ValueError("deepseek models only support speed='standard'")
            if self.model == "MiniMax-M4" and self.speed != "standard":
                raise ValueError("MiniMax-M4 requires standard speed")
        elif self.policy_kind == "kimi_cli":
            if self.model != "k3.2-flash" or self.speed != "standard":
                raise ValueError("kimi_cli requires k3.2-flash at standard speed")
        elif self.policy_kind == "agy_cli":
            if self.agy_auth == "api_key":
                if self.model not in ALLOWED_AGY_MODELS:
                    raise ValueError(f"Unsupported agy CLI model {self.model!r} for agy_auth='api_key'")
            elif self.model not in ALLOWED_AGY_SUBSCRIPTION_MODELS:
                raise ValueError(f"Unsupported agy CLI model {self.model!r} for agy_auth='subscription'")
            if self.speed != "standard":
                raise ValueError("agy_cli models only support speed='standard'")
        elif self.policy_kind == "local_http":
            if not self.local_endpoint:
                raise ValueError("local_http policy requires local_endpoint (loopback URL)")
        if self.table_plane_mode == "depth_estimate":
            if self.info_mode != "sensor_only" or not self.depth_enabled:
                raise ValueError("table_plane_mode='depth_estimate' requires sensor_only mode with depth_enabled=True")

        calls_model = self.mode in ("formal", "smoke")
        sg = self.spatial_guidance
        # User rule (2026-11-17): runs opening spatial coordinates always carry spatial guidance (default 'first')
        if calls_model and self.info_mode in ("spatial_open", "full_feasibility") and sg == "off":
            sg = "first"

        pol_limit = None if self.run_all_rounds else self.policy_time_limit_s
        if pol_limit is not None and not (60 <= pol_limit <= 7200):
            raise ValueError("policy_time_limit_s must be between 60 and 7200 seconds (or None)")
        task_ticks = None if self.run_all_rounds else self.task_time_limit_ticks

        if sg != self.spatial_guidance or pol_limit != self.policy_time_limit_s or task_ticks != self.task_time_limit_ticks:
            data = asdict(self)
            data.update(spatial_guidance=sg, policy_time_limit_s=pol_limit, task_time_limit_ticks=task_ticks)
            return RunConfig(**data)
        return self

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ActionReceipt:
    """Single canonical flat receipt for every robot action.

    Reports exact measured or estimated physical quantities and their source,
    with ZERO hidden threshold verdicts ('within 10mm', 'enough', etc.).
    """

    action_id: str
    tool: str
    arm: str
    stop_reason: Literal[
        "completed_trajectory",
        "fingers_stopped_before_target",
        "stalled",
        "stopped_with_partner",
        "self_clearance_guard",
        "inter_arm_guard",
        "workspace_bounds",
        "ik_infeasible",
        "tick_budget",
        "opponent_finished",
        "noop",
        "failed",
    ]
    planned_path_kind: Literal["cartesian_line", "joint_interpolation", "gripper", "hold", "opponent", "none"]
    ticks_executed: int
    sim_seconds: float
    physics_step_start: int
    physics_step_end: int
    position_error_m: float | None = None
    max_line_deviation_m: float | None = None
    orientation_error_rad: float | None = None
    finger_gap_m: float | None = None
    finger_target_sum_m: float | None = None
    finger_excess_over_target_m: float | None = None
    per_arm_gripper: dict[str, dict[str, Any]] | None = None
    min_self_clearance_m: float | None = None
    closest_link_pair: tuple[str, str] | None = None
    min_inter_arm_clearance_m: float | None = None
    closest_inter_arm_pair: tuple[str, str] | None = None
    clearance_source: str | None = None
    peak_joint_effort_nm: float | None = None
    measured_pose_xyz_xyzw: list[float] | None = None
    measured_joints_rad: list[float] | None = None
    measurement_source: str = "robot_joint_encoders_and_urdf_fk"
    stop_policy: str | None = None
    per_arm: dict[str, dict[str, Any]] | None = None
    detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        if self.closest_link_pair is not None:
            out["closest_link_pair"] = list(self.closest_link_pair)
        if self.closest_inter_arm_pair is not None:
            out["closest_inter_arm_pair"] = list(self.closest_inter_arm_pair)
        return out


@dataclass(frozen=True)
class EvalReadout:
    """Mandatory four-way offline evaluation readout written at run close."""

    original_reward: float | None
    original_score: float | None
    met_within_original_tick_limit: bool | None
    original_ticks_used: int
    original_ticks_limit: int | None
    unmet_original_conditions: list[str]
    without_arms_home_passed: bool | None
    arms_home_was_only_blocker: bool | None
    without_arms_home_unmet: list[str]
    physical_verification_passed: bool | None
    max_mesh_penetration_mm: float | None
    open_gripper_support_ratio: float | None
    physical_findings: list[str]
    model_declared_finished: bool
    model_final_self_check: dict[str, Any] | None
    self_check_matches_physical: bool | None
    physical_evidence: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class PairwiseLockViolation(ValueError):
    """Raised when a comparison suite mixes confounding factors (e.g., CPU vs CUDA physics)."""


def verify_pairwise_suite(
    configs: Sequence[RunConfig],
    *,
    vary_axis: str,
    layout_hashes: Mapping[tuple[str, int, int], str] | None = None,
    git_commit: str | None = None,
) -> dict[str, Any]:
    """Ensure paired runs per (task, eval_seed, layout_id) match on every axis except `vary_axis`."""
    if not configs:
        raise PairwiseLockViolation("Pairwise suite is empty")
    valid_axes = {
        "info_mode",
        "clean_mode",
        "include_skills_lib",
        "single_run_memory",
        "experience_cards_dir",
        "spatial_guidance",
        "depth_enabled",
        "model",
        "policy_kind",
        "robot",
        "dual_arm_tools",
    }
    if vary_axis not in valid_axes:
        raise PairwiseLockViolation(f"vary_axis {vary_axis!r} not in allowed single-factor axes {sorted(valid_axes)}")

    by_cell: dict[tuple[str, int, int], list[RunConfig]] = {}
    for cfg in configs:
        c = cfg.validated()
        by_cell.setdefault((c.task, c.eval_seed, c.layout_id), []).append(c)

    expected_values = None
    for cell, group in by_cell.items():
        if len(group) < 2:
            raise PairwiseLockViolation(f"Cell {cell} requires at least two distinct {vary_axis} settings")
        values = frozenset(getattr(c, vary_axis) for c in group)
        if len(values) != len(group):
            raise PairwiseLockViolation(f"Cell {cell} has duplicate {vary_axis} settings; verify each repetition separately")
        if expected_values is not None and values != expected_values:
            raise PairwiseLockViolation(f"Cell {cell} is missing a comparison arm or contains an unexpected arm")
        expected_values = values
        ref = group[0].as_dict()
        for other in group[1:]:
            changed = {k for k,v in other.as_dict().items() if ref[k] != v}
            # Opening coordinates also enables the mandatory default guidance. Only
            # this prescribed transition is a component of the information treatment.
            if vary_axis == "info_mode":
                if all(c.spatial_guidance == ("off" if c.info_mode == "sensor_only" else "first") for c in group):
                    changed.discard("spatial_guidance")
            # Proofs of different treatments have different receipt paths by design.
            # Admission verifies each receipt independently before the real launch.
            if bool(ref["qualification_proof"]) == bool(other.qualification_proof):
                changed.discard("qualification_proof")
            changed.discard(vary_axis)
            if changed:
                raise PairwiseLockViolation(f"Cell {cell} mixes confounding fields {sorted(changed)}")
        if layout_hashes is not None:
            digest = layout_hashes.get(cell)
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
                raise PairwiseLockViolation(f"Missing or invalid layout SHA-256 for cell {cell}")

    return {
        "verified": True,
        "vary_axis": vary_axis,
        "cells": len(by_cell),
        "total_runs": len(configs),
        "git_commit": git_commit,
        "layout_hashes_verified": layout_hashes is not None,
        "layout_sha256": {f"{task}/{seed}/{layout}": layout_hashes[(task, seed, layout)]
                          for task, seed, layout in by_cell} if layout_hashes is not None else {},
    }


@runtime_checkable
class RobotBackend(Protocol):
    """Narrow hardware-agnostic interface shared by SimRobodojoBackend and RealB601Backend."""

    def capabilities(self) -> frozenset[str]: ...
    def read_proprio(self) -> dict[str, Any]: ...
    def capture_rgbd(self, *, include_depth: bool = True) -> dict[str, Any]: ...
    def stream_joint_path(
        self,
        arm: str,
        waypoints_q: Sequence[Sequence[float]],
        *,
        planned_path_kind: Literal["cartesian_line", "joint_interpolation"] = "cartesian_line",
        target_pose_xyz_xyzw: Sequence[float] | None = None,
        line_start_xyz: Sequence[float] | None = None,
        line_end_xyz: Sequence[float] | None = None,
        min_self_clearance_m: float | None = None,
        closest_link_pair: tuple[str, str] | None = None,
        min_inter_arm_clearance_m: float | None = None,
        max_ticks: int = 500,
    ) -> ActionReceipt: ...
    def stream_multi_joint_paths(
        self,
        arm_waypoints_q: Mapping[str, Sequence[Sequence[float]]],
        *,
        planned_path_kinds: Mapping[str, Literal["cartesian_line", "joint_interpolation"]] | None = None,
        target_poses_xyz_xyzw: Mapping[str, Sequence[float]] | None = None,
        line_starts_xyz: Mapping[str, Sequence[float]] | None = None,
        line_ends_xyz: Mapping[str, Sequence[float]] | None = None,
        min_self_clearance_m: Mapping[str, float] | None = None,
        closest_link_pairs: Mapping[str, tuple[str, str]] | None = None,
        min_inter_arm_clearance_m: float | None = None,
        closest_inter_arm_pair: tuple[str, str] | None = None,
        stop_policy: Literal["coupled_stop", "independent_latch"] = "independent_latch",
        max_ticks: int = 500,
        kinematics: Any | None = None,
        inter_arm_min_m: float = 0.005,
        table_top_z_m: float | None = 0.765,
    ) -> ActionReceipt: ...
    def drive_gripper(self, targets_width_m: Mapping[str, float], *, max_ticks: int = 25) -> ActionReceipt: ...
    def hold_steps(self, ticks: int) -> ActionReceipt: ...
    def step_opponent_turn(self, max_ticks: int = 250) -> ActionReceipt: ...
    def clock(self) -> dict[str, float | int]: ...
    def budget(self) -> dict[str, int | None]: ...
    def task_instruction(self) -> str: ...
    def close(self) -> None: ...


@runtime_checkable
class SimInspector(Protocol):
    """Host-private simulator face. Never passed into the policy sandbox or sensor-only tools."""

    def scene_read(self) -> dict[str, Any]: ...
    def scene_export_all(self, dest_dir: Path) -> dict[str, Any]: ...
    def evaluate_four_way(
        self,
        *,
        model_declared_finished: bool,
        model_final_self_check: dict[str, Any] | None = None,
    ) -> EvalReadout: ...
    def flush_recordings(self) -> dict[str, Any]: ...
