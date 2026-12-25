"""End-to-end tests for Zoetic v2 runner, pairwise queue, 8-item experience extractor, viewer, and CLI."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import types
from typing import Any, Mapping, Sequence

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from zoetic.__main__ import main as cli_main
from zoetic.protocol import (
    ActionReceipt,
    EvalReadout,
    PairwiseLockViolation,
    RobotBackend,
    RunConfig,
    SimInspector,
)
from zoetic.runner import execute_run, run_pairwise_queue
from zoetic.storage import RunDB, write_json_atomic


class FakeRobotBackend:
    """In-memory RobotBackend implementing the full hardware-agnostic protocol."""

    def __init__(self, task: str) -> None:
        self.task = task
        self.ticks = 0
        self.physics_step = 0
        self.capture_count = 0
        self.closed = False
        self.poses: dict[str, list[float]] = {
            "left": [-0.25, 0.15, 0.88, 0.0, 1.0, 0.0, 0.0],
            "right": [0.25, 0.15, 0.88, 0.0, 1.0, 0.0, 0.0],
        }
        self.finger_gap: dict[str, float] = {"left": 0.04, "right": 0.04}
        self.joints: dict[str, list[float]] = {
            "left": [0.0, -0.4, 0.8, 0.0, 0.4, 0.0],
            "right": [0.0, -0.4, 0.8, 0.0, 0.4, 0.0],
        }

    def capabilities(self) -> frozenset[str]:
        return frozenset({"dual_arm", "rgbd", "gripper"})

    def read_proprio(self) -> dict[str, Any]:
        return {
            "end_effectors": {
                arm: {
                    "pose_xyz_xyzw": list(self.poses[arm]),
                    "joints_rad": list(self.joints[arm]),
                    "finger_gap_m": self.finger_gap[arm],
                }
                for arm in ("left", "right")
            }
        }

    def capture_rgbd(self, *, include_depth: bool = True) -> dict[str, Any]:
        self.capture_count += 1
        return {
            "obs_id": f"obs-{self.capture_count:04d}",
            "include_depth": include_depth,
            "cameras": {"top": {"width": 640, "height": 480}, "wrist_left": {"width": 640, "height": 480}},
        }

    def stream_joint_path(
        self,
        arm: str,
        waypoints_q: Sequence[Sequence[float]],
        *,
        planned_path_kind: str = "cartesian_line",
        target_pose_xyz_xyzw: Sequence[float] | None = None,
        line_start_xyz: Sequence[float] | None = None,
        line_end_xyz: Sequence[float] | None = None,
        min_self_clearance_m: float | None = None,
        closest_link_pair: tuple[str, str] | None = None,
        min_inter_arm_clearance_m: float | None = None,
        max_ticks: int = 500,
    ) -> ActionReceipt:
        start_step = self.physics_step
        ticks = min(10, max_ticks)
        self.ticks += ticks
        self.physics_step += ticks * 10
        if target_pose_xyz_xyzw is not None:
            self.poses[arm] = [float(x) for x in target_pose_xyz_xyzw]
        return ActionReceipt(
            action_id=f"act-{self.ticks}",
            tool="move_line",
            arm=arm,
            stop_reason="completed_trajectory",
            planned_path_kind=planned_path_kind,  # type: ignore[arg-type]
            ticks_executed=ticks,
            sim_seconds=round(ticks * 0.04, 4),
            physics_step_start=start_step,
            physics_step_end=self.physics_step,
            position_error_m=0.0012,
            max_line_deviation_m=0.0008,
            orientation_error_rad=0.003,
            min_self_clearance_m=min_self_clearance_m if min_self_clearance_m is not None else 0.015,
            closest_link_pair=closest_link_pair or ("link3", "link5"),
            min_inter_arm_clearance_m=min_inter_arm_clearance_m if min_inter_arm_clearance_m is not None else 0.12,
            peak_joint_effort_nm=4.5,
            measured_pose_xyz_xyzw=list(self.poses[arm]),
            measured_joints_rad=list(self.joints[arm]),
        )

    def stream_multi_joint_paths(
        self,
        arm_waypoints_q: Mapping[str, Sequence[Sequence[float]]],
        *,
        planned_path_kinds: Mapping[str, str] | None = None,
        target_poses_xyz_xyzw: Mapping[str, Sequence[float]] | None = None,
        line_starts_xyz: Mapping[str, Sequence[float]] | None = None,
        line_ends_xyz: Mapping[str, Sequence[float]] | None = None,
        min_self_clearance_m: Mapping[str, float] | None = None,
        closest_link_pairs: Mapping[str, tuple[str, str]] | None = None,
        min_inter_arm_clearance_m: float | None = None,
        closest_inter_arm_pair: tuple[str, str] | None = None,
        stop_policy: str = "independent_latch",
        max_ticks: int = 500,
    ) -> ActionReceipt:
        start_step = self.physics_step
        arms = sorted(arm_waypoints_q)
        ticks = min(10, max_ticks)
        self.ticks += ticks
        self.physics_step += ticks * 10
        per_arm: dict[str, dict[str, Any]] = {}
        for a in arms:
            if target_poses_xyz_xyzw and a in target_poses_xyz_xyzw:
                self.poses[a] = [float(x) for x in target_poses_xyz_xyzw[a]]
            per_arm[a] = {
                "arm": a,
                "planned_path_kind": (planned_path_kinds or {}).get(a, "cartesian_line"),
                "stop_reason": "completed_trajectory",
                "ticks_executed": ticks,
                "position_error_m": 0.001,
                "measured_pose_xyz_xyzw": list(self.poses[a]),
                "measured_joints_rad": list(self.joints[a]),
            }
        return ActionReceipt(
            action_id=f"act-{self.ticks}",
            tool="stream_multi_joint_paths",
            arm=arms[0] if len(arms) == 1 else "both",
            stop_reason="completed_trajectory",
            planned_path_kind="cartesian_line",
            ticks_executed=ticks,
            sim_seconds=round(ticks * 0.04, 4),
            physics_step_start=start_step,
            physics_step_end=self.physics_step,
            min_inter_arm_clearance_m=min_inter_arm_clearance_m if min_inter_arm_clearance_m is not None else 0.12,
            closest_inter_arm_pair=closest_inter_arm_pair,
            peak_joint_effort_nm=4.5,
            stop_policy=stop_policy,
            per_arm=per_arm,
        )

    def drive_gripper(self, targets_width_m: Mapping[str, float], *, max_ticks: int = 25) -> ActionReceipt:
        start_step = self.physics_step
        ticks = min(5, max_ticks)
        self.ticks += ticks
        self.physics_step += ticks * 10
        arm = next(iter(targets_width_m))
        target_w = float(targets_width_m[arm])
        self.finger_gap[arm] = target_w
        return ActionReceipt(
            action_id=f"grip-{self.ticks}",
            tool="gripper",
            arm=arm,
            stop_reason="completed_trajectory",
            planned_path_kind="gripper",
            ticks_executed=ticks,
            sim_seconds=round(ticks * 0.04, 4),
            physics_step_start=start_step,
            physics_step_end=self.physics_step,
            finger_gap_m=target_w,
            finger_target_sum_m=target_w,
            finger_excess_over_target_m=0.0,
            measured_pose_xyz_xyzw=list(self.poses[arm]),
        )

    def hold_steps(self, ticks: int) -> ActionReceipt:
        start_step = self.physics_step
        self.ticks += ticks
        self.physics_step += ticks * 10
        return ActionReceipt(
            action_id=f"hold-{self.ticks}",
            tool="hold",
            arm="both",
            stop_reason="completed_trajectory",
            planned_path_kind="hold",
            ticks_executed=ticks,
            sim_seconds=round(ticks * 0.04, 4),
            physics_step_start=start_step,
            physics_step_end=self.physics_step,
        )

    def step_opponent_turn(self, max_ticks: int = 250) -> ActionReceipt:
        return self.hold_steps(1)

    def clock(self) -> dict[str, float | int]:
        return {"ticks": self.ticks, "sim_seconds": round(self.ticks * 0.04, 4), "physics_step": self.physics_step}

    def budget(self) -> dict[str, int | None]:
        return {"ticks_used": self.ticks, "ticks_allowed": None}

    def task_instruction(self) -> str:
        return f"Complete task {self.task} safely without penetration."

    def close(self) -> None:
        self.closed = True


class FakeSimInspector:
    """In-memory host-private SimInspector returning deterministic four-way evaluation."""

    def __init__(self, run_dir: Path, *, physical_ok: bool = False) -> None:
        self.run_dir = run_dir
        self.physical_ok = physical_ok
        self.flushed = False
        self.scene_read_calls = 0

    def scene_read(self) -> dict[str, Any]:
        self.scene_read_calls += 1
        return {"objects": [{"label": "coin", "position_m": [0.0, 0.2, 0.78]}]}

    def scene_export_all(self, dest_dir: Path) -> dict[str, Any]:
        return {"exported": True, "dest": str(dest_dir)}

    def evaluate_four_way(
        self,
        *,
        model_declared_finished: bool,
        model_final_self_check: dict[str, Any] | None = None,
    ) -> EvalReadout:
        findings = (
            []
            if self.physical_ok
            else [
                "mesh penetration 4.7 mm between target_object and table_surface",
                "open_gripper_support_ratio 0.12 below stable support regime",
            ]
        )
        return EvalReadout(
            original_reward=0.5,
            original_score=0.0,
            met_within_original_tick_limit=False,
            original_ticks_used=35,
            original_ticks_limit=200,
            unmet_original_conditions=["all_robot_back_to_origin", "coin_inside_slot"],
            without_arms_home_passed=False,
            arms_home_was_only_blocker=False,
            without_arms_home_unmet=["coin_inside_slot"],
            physical_verification_passed=self.physical_ok,
            max_mesh_penetration_mm=0.0 if self.physical_ok else 4.7,
            open_gripper_support_ratio=1.0 if self.physical_ok else 0.12,
            physical_findings=findings,
            model_declared_finished=model_declared_finished,
            model_final_self_check=model_final_self_check,
            self_check_matches_physical=(self.physical_ok if model_declared_finished else None),
        )

    def flush_recordings(self) -> dict[str, Any]:
        self.flushed = True
        video_path = self.run_dir / "videos/review.mp4"
        video_path.parent.mkdir(parents=True, exist_ok=True)
        video_path.write_bytes(b"fake-mp4-header")
        return {"video": str(video_path)}


class FakePolicyDriver:
    """Deterministic multi-round PolicyDriver testing JSON parsing, exceptions, and finish confirmation."""

    def __init__(self, config: RunConfig, run_dir: Path, db: RunDB) -> None:
        self.config = config
        self.run_dir = run_dir
        self.db = db
        self.seen_statuses: list[dict[str, Any]] = []
        self.seen_feedback: list[list[dict[str, Any]]] = []
        self.seen_obs_ids: list[str] = []

    def has_active_conversation(self):
        return False

    def close(self):
        pass

    def run_round(self, *, round_idx, system_prompt, user_prompt, image_paths, rebuild_on_restart):
        from zoetic.agent_host import PolicyTurnResult
        from zoetic.prompts import REPORT_FIELDS
        packet = json.loads(user_prompt)
        self.seen_statuses.append(packet["run_status"])
        self.seen_feedback.append(packet["previous_tool_results"])
        self.seen_obs_ids.append(packet["latest_observation"]["obs_id"])
        legacy = self._round(round_idx)
        fields = {key: legacy["report"].get(key, "unknown") for key in REPORT_FIELDS}
        calls = legacy["tool_calls"]
        for call in calls:
            if not isinstance(call["arguments"], str):
                call["arguments"] = json.dumps(call["arguments"])
        return PolicyTurnResult(round_idx, {"report": fields, "tool_calls": calls}, "", legacy["model_own_s"],
                                legacy["reply_wait_s"], 0.0, False, False)

    def _round(self, round_idx):
        usage = (
            {"input_tokens": 1200, "cached_tokens": 400, "output_tokens": 150, "reasoning_tokens": 20}
            if round_idx == 0
            else {"input_tokens": None, "cached_tokens": None, "output_tokens": None, "reasoning_tokens": None}
        )
        self.db.record_model_request(
            round_idx=round_idx,
            provider=self.config.policy_kind,
            model=self.config.model,
            http_status=200,
            duration_s=1.25,
            usage=usage,
            req_bytes=b'{"round":' + str(round_idx).encode() + b"}",
            resp_bytes=b'{"ok":true}',
        )

        if self.config.mode == "smoke":
            return {
                "report": {
                    "observation": "物体在桌面坐标 [-0.25, 0.15, 0.88] 附近",
                    "target": "安全完成抓取验证",
                    "next_action": "移动到 x=-0.25, y=0.15, z=0.90 后抓取",
                    "target_state": "夹爪稳定闭合",
                },
                "tool_calls": [
                    {"name": "move_line", "arguments": {"arm": "left", "position_m": [-0.25, 0.15, 0.90]}},
                    {"name": "finish_episode", "arguments": {"summary": "done"}},
                ],
                "model_own_s": 0.8,
                "reply_wait_s": 0.9,
                "valid_json": True,
                "error": None,
            }

        if round_idx == 0:
            return {
                "report": {
                    "observation": "目标靠近 [0.12, -0.34, 0.85]",
                    "target": "移动并调整夹爪",
                    "next_action": "直线接近并张开夹爪",
                    "target_state": "夹爪处于目标上方",
                    "previous_result": "初始状态",
                },
                "tool_calls": [
                    {"name": "move_line", "arguments": {"arm": "left", "position_m": [-0.20, 0.18, 0.91]}},
                    {"name": "gripper", "arguments": '{"arm": "left", "width_m": 0.06}'},
                    {"name": "move_line", "arguments": "{bad-json-here"},
                    {"name": "robot_state", "arguments": {}},
                ],
                "model_own_s": 1.5,
                "reply_wait_s": 1.6,
                "valid_json": True,
                "error": None,
            }
        if round_idx == 1:
            return {
                "report": {
                    "observation": "准备尝试异常路径并测试结束拦截",
                    "target": "测试异常后不得直接结束",
                    "next_action": "触发异常后调用 finish_episode",
                },
                "tool_calls": [
                    {"name": "raise_test_error", "arguments": {}},
                    {"name": "finish_episode", "arguments": {"summary": "premature"}},
                    {"name": "robot_state", "arguments": {}},
                ],
                "model_own_s": 1.1,
                "reply_wait_s": 1.2,
                "valid_json": True,
                "error": None,
            }
        return {
            "report": {
                "observation": "已核对状态",
                "target": "确认状态后结束本次任务运行",
                "next_action": "声明任务结束",
                "target_state": "completed", "previous_step_check": "met",
            },
            "tool_calls": [{"name": "finish_episode", "arguments": {"summary": "confirmed"}}],
            "model_own_s": 0.7,
            "reply_wait_s": 0.8,
            "valid_json": True,
            "error": None,
        }


@pytest.fixture()
def stub_colleague_modules(monkeypatch: pytest.MonkeyPatch):
    """Provide clean in-memory RobotKinematics & ToolBox bridged to FakeRobotBackend."""

    class FakeKinematics:
        def __init__(self, robot: str) -> None:
            self.robot = robot

    class FakeToolBox:
        def __init__(self, config: RunConfig, run_dir: Path, db: RunDB, backend: RobotBackend, kin: Any, *, inspector: Any = None) -> None:
            self.config = config
            self.run_dir = run_dir
            self.db = db
            self.backend = backend
            self.kin = kin
            self.inspector = inspector
            self._latest_obs: dict[str, Any] | None = None
            self._finish_declared = False

        def ensure_fresh_observation(self) -> dict[str, Any]:
            if self._latest_obs is None:
                self._latest_obs = self.backend.capture_rgbd(include_depth=self.config.depth_enabled)
            return self._latest_obs

        def definitions(self) -> list[dict[str, Any]]:
            return [
                {"name": "robot_state", "parameters": {"type": "object", "properties": {}}},
                {"name": "kinematics_check", "parameters": {"type": "object", "properties": {"arm": {}, "position_m": {}}}},
                {"name": "project_camera", "parameters": {"type": "object", "properties": {"camera": {}, "points_world": {}}}},
                {"name": "move_line", "parameters": {"type": "object", "properties": {"arm": {}, "position_m": {}}}},
                {"name": "gripper", "parameters": {"type": "object", "properties": {"arm": {}, "width_m": {}}}},
                {"name": "finish_episode", "parameters": {"type": "object", "properties": {"summary": {}}}},
            ]

        def invoke(self, name: str, args_dict: dict[str, Any], *, round_idx: int = 0) -> dict[str, Any]:
            if name == "robot_state":
                return self.backend.read_proprio()
            if name == "kinematics_check":
                return {"reachable": True, "arm": args_dict.get("arm", "left"), "position_m": args_dict.get("position_m")}
            if name == "project_camera":
                return {"camera": args_dict.get("camera", "top"), "pixels": [[320.0, 240.0]]}
            if name == "move_line":
                arm = str(args_dict.get("arm", "left"))
                pos = list(args_dict.get("position_m") or args_dict.get("target_xyz") or [0.0, 0.2, 0.9])
                rcpt = self.backend.stream_joint_path(arm, [[0.0] * 6], target_pose_xyz_xyzw=pos + [0.0, 1.0, 0.0, 0.0])
                self.db.record_action(round_idx, rcpt.as_dict())
                self._latest_obs = None  # invalidate observation only after physical motion
                return {"ok": True, "receipt": rcpt.as_dict()}
            if name == "gripper":
                arm = str(args_dict.get("arm", "left"))
                width = float(args_dict.get("width_m", 0.05))
                rcpt = self.backend.drive_gripper({arm: width})
                self.db.record_action(round_idx, rcpt.as_dict())
                self._latest_obs = None
                return {"ok": True, "receipt": rcpt.as_dict()}
            if name == "raise_test_error":
                raise RuntimeError("simulated tool failure")
            if name == "finish_episode":
                self._finish_declared = True
                return {"ok": True, "finished": True}
            raise ValueError(f"Unknown tool: {name}")

        def finish_declared(self) -> bool:
            return self._finish_declared

    kin_mod = types.ModuleType("zoetic.kinematics")
    kin_mod.RobotKinematics = FakeKinematics  # type: ignore[attr-defined]
    tools_mod = types.ModuleType("zoetic.tools")
    tools_mod.ToolBox = FakeToolBox  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "zoetic.kinematics", kin_mod)
    monkeypatch.setitem(sys.modules, "zoetic.tools", tools_mod)


def test_acceptance_and_settle_check(tmp_path: Path, stub_colleague_modules: Any) -> None:
    insp_holder: list[FakeSimInspector] = []
    backend_holder: list[FakeRobotBackend] = []

    def make_backend(cfg: RunConfig, run_dir: Path, db: RunDB):
        b = FakeRobotBackend(cfg.task)
        i = FakeSimInspector(run_dir, physical_ok=True)
        backend_holder.append(b)
        insp_holder.append(i)
        return b, i, {"scene": "fake"}

    acc_cfg = RunConfig(task="deposit_coin", mode="acceptance", info_mode="sensor_only")
    acc_summary = execute_run(acc_cfg, backend_factory=make_backend, base_data_root=tmp_path)
    assert acc_summary["stop_reason"] == "acceptance_passed"
    assert acc_summary["acceptance_results"]["passed"] is True
    assert insp_holder[0].scene_read_calls == 0
    assert insp_holder[0].flushed is True
    assert backend_holder[0].closed is True
    assert Path(acc_summary["viewer"]["report_md"]).is_file()
    assert Path(acc_summary["viewer"]["replay_html"]).is_file()

    settle_cfg = RunConfig(task="deposit_coin", mode="settle_check")
    settle_summary = execute_run(settle_cfg, backend_factory=make_backend, base_data_root=tmp_path)
    assert settle_summary["stop_reason"] == "settle_check_complete"


def test_formal_and_smoke_end_to_end(tmp_path: Path, stub_colleague_modules: Any, monkeypatch) -> None:
    monkeypatch.setattr("zoetic.admission.require_qualification", lambda cfg: {"fixture": True})
    cards_dir = tmp_path / "cards"
    cards_dir.mkdir()
    (cards_dir / "grasp.md").write_text("card content", encoding="utf-8")

    drivers: list[FakePolicyDriver] = []
    backends: list[FakeRobotBackend] = []

    def make_backend(cfg: RunConfig, run_dir: Path, db: RunDB):
        b = FakeRobotBackend(cfg.task)
        i = FakeSimInspector(run_dir, physical_ok=False)
        backends.append(b)
        return b, i, {"scene": "fake"}

    def make_driver(cfg: RunConfig, run_dir: Path, db: RunDB):
        d = FakePolicyDriver(cfg, run_dir, db)
        drivers.append(d)
        return d

    smoke_cfg = RunConfig(
        task="deposit_coin",
        mode="smoke",
        max_rounds=5,
        experience_cards_dir=str(cards_dir),
    )
    smoke_res = execute_run(smoke_cfg, backend_factory=make_backend, driver_factory=make_driver, base_data_root=tmp_path)
    assert smoke_res["stop_reason"] == "model_declared_finished"
    assert smoke_res["rounds_executed"] == 1
    assert backends[0].capture_count == 1  # lazy observation: captured once for round 0

    formal_cfg = RunConfig(
        task="deposit_coin",
        mode="formal",
        info_mode="sensor_only",
        max_rounds=6,
        experience_cards_dir=str(cards_dir),
    )
    formal_res = execute_run(formal_cfg, backend_factory=make_backend, driver_factory=make_driver, base_data_root=tmp_path)
    assert formal_res["stop_reason"] == "model_declared_finished"
    assert formal_res["rounds_executed"] == 3  # Round 1 finish_episode blocked by prior exception reminder
    assert backends[1].capture_count == 2  # Lazy observation: re-captures after R0 motion, reuses obs on R2 after R1 no-motion
    assert drivers[1].seen_obs_ids == ["obs-0001", "obs-0002", "obs-0002"]

    # Verify thinking seconds never leaked into run_status
    for st in drivers[1].seen_statuses:
        assert "policy_time_limit_s" not in st
        assert "model_own_s" not in st
        assert "rounds_left_after_this" in st

    # Verify Round 0 malformed JSON did not prevent Round 0's 4th tool call (robot_state) from running
    assert len(drivers[1].seen_feedback[1]) == 4
    assert drivers[1].seen_feedback[1][2]["ok"] is False
    assert drivers[1].seen_feedback[1][3]["ok"] is True

    # Verify Round 1 exception + finish_episode produced reminder, while 3rd call (robot_state) still ran (no interrupt_round)
    r1_fb = drivers[1].seen_feedback[2]
    assert len(r1_fb) == 3
    assert r1_fb[0]["ok"] is False
    assert r1_fb[1]["error"] == "earlier_tool_incomplete" or r1_fb[1]["error"] == "pending_tool_calls"
    assert r1_fb[2]["ok"] is True

    run_dir = Path(formal_res["run_dir"])
    assert (run_dir / "summary.json").is_file()
    report_md = (run_dir / "report.md").read_text(encoding="utf-8")
    replay_html = (run_dir / "replay.html").read_text(encoding="utf-8")

    # Mandatory four-way evaluation + physical_verification_passed=False & findings forcibly printed
    for text in (report_md, replay_html):
        assert "原版评分与时限" in text
        assert "去回原位读法" in text
        assert "物理穿透毫米数与承托比例" in text
        assert "模型自评对照" in text
        assert "False" in text
        assert "4.7" in text
        assert "0.12" in text
        assert "mesh penetration 4.7 mm between target_object and table_surface" in text
        assert "videos/review.mp4" in text
        assert "真值" not in text

    # Unknown tokens preserved (never faked as 0)
    assert formal_res["token_summary"]["has_unknown_tokens"] is True
    assert "未知" in report_md

    # Verify RunDB contents & 8-item coordinate-free experience records
    db = RunDB(run_dir / "run.db")
    try:
        assert db.get_meta("experience_cards_manifest")["file_count"] == 1
        exp_rows = db.conn.execute("SELECT round_idx, record_json FROM experience_records ORDER BY round_idx").fetchall()
        assert len(exp_rows) == 3
        expected_keys = {
            "situation",
            "task_goal",
            "subtask",
            "target_state",
            "constraints",
            "motion_strategy",
            "execution_method",
            "observed_outcome",
        }
        for _, raw in exp_rows:
            rec = json.loads(raw)
            assert expected_keys <= set(rec.keys())
            joined = json.dumps(rec, ensure_ascii=False)
            assert "0.12" not in joined
            assert "-0.34" not in joined
            assert "-0.25" not in joined
            assert "0.85" not in joined
    finally:
        db.close()

    # Verify CLI inspect-db against this run.db
    assert cli_main(["inspect-db", str(run_dir / "run.db"), "--section", "eval"]) == 0


def test_cli_dry_run_and_verify_suite(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "zoetic",
            "run",
            "--task",
            "deposit_coin",
            "--mode",
            "formal",
            "--info-mode",
            "spatial_open",
            "--dry-run",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["dry_run"] is True
    assert payload["validated_config"]["spatial_guidance"] == "first"

    suite_file = tmp_path / "suite.json"
    write_json_atomic(
        suite_file,
        [
            RunConfig(task="deposit_coin", eval_seed=0, layout_id=10, info_mode="sensor_only").as_dict(),
            RunConfig(task="deposit_coin", eval_seed=0, layout_id=10, info_mode="spatial_open").as_dict(),
        ],
    )
    assert cli_main(["verify-suite", "--suite-json", str(suite_file), "--vary-axis", "info_mode"]) == 0


def test_run_pairwise_queue_gates_on_running_without_sleep(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    c1 = RunConfig(task="deposit_coin", eval_seed=0, layout_id=10, info_mode="sensor_only")
    c2 = RunConfig(task="deposit_coin", eval_seed=0, layout_id=10, info_mode="spatial_open")

    bad_c2 = RunConfig(task="deposit_coin", eval_seed=0, layout_id=10, info_mode="spatial_open", physics_device="cuda:0")
    with pytest.raises(PairwiseLockViolation):
        run_pairwise_queue([c1, bad_c2], vary_axis="info_mode", base_data_root=tmp_path)

    class FastFakePopen:
        def __init__(self, cmd: list[str], *, env: dict[str, str], **kwargs: Any) -> None:
            self._polls = 0
            ready_file = Path(env["ZOETIC_READY_FILE"])
            write_json_atomic(ready_file, {"state": "running", "pid": 12345})

        def poll(self) -> int | None:
            self._polls += 1
            return 0 if self._polls >= 2 else None

        def communicate(self) -> tuple[str, str]:
            return ('{"ok": true}', "")

    monkeypatch.setattr(subprocess, "Popen", FastFakePopen)
    res = run_pairwise_queue([c1, c2], vary_axis="info_mode", max_parallel=2, base_data_root=tmp_path)
    assert res["all_succeeded"] is True
    assert res["suite"]["cells"] == 1
    assert len(res["workers"]) == 2
