"""Comprehensive simulator-free unit tests for M04/M05/M08 (`kinematics.py`, `tools.py`, `sandbox_skills/skills.py`)."""
from __future__ import annotations

from pathlib import Path
import shutil
import sys
from typing import Any, Literal, Mapping, Sequence
import uuid

_ZOETIC_ROOT = str(Path(__file__).resolve().parents[1])
if _ZOETIC_ROOT not in sys.path:
    sys.path.insert(0, _ZOETIC_ROOT)

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from zoetic.kinematics import (
    RobotKinematics,
    estimate_table_plane_from_depth,
    sat_convex_signed_distance,
)
from zoetic.protocol import (
    CONTROL_PERIOD_S,
    DECLARED_TABLE_TOP_Z_M,
    PHYSICS_STEPS_PER_TICK,
    ActionReceipt,
    EvalReadout,
    RobotBackend,
    RunConfig,
    SimInspector,
)
from zoetic.sandbox_skills import (
    approach_and_grasp,
    gentle_place,
    linear_carry,
    triangulate_rays,
)
from zoetic.storage import ZOETIC_V2_DATA_ROOT, RunDB, verify_test_storage
from zoetic.tools import ToolBox


class FakeMemoryBackend:
    """In-memory RobotBackend implementation for deterministic kinematics & tool-layer testing."""

    def __init__(
        self,
        kin: RobotKinematics,
        *,
        caps: Sequence[str] = ("depth_camera", "scripted_opponent"),
        object_width_m: float = 0.024,
        large_blob_kb: int = 0,
    ) -> None:
        self.kin = kin
        self._caps = frozenset(caps)
        self.object_width_m = object_width_m
        self.large_blob_kb = large_blob_kb

        self.joints: dict[str, list[float]] = {
            "left": [0.0, -1.0, -1.2, 0.0, 0.0, 0.0][: kin.dof],
            "right": [0.0, -1.0, -1.2, 0.0, 0.0, 0.0][: kin.dof],
        }
        self.fingers: dict[str, list[float]] = {"left": [0.05, 0.05], "right": [0.05, 0.05]}
        self.finger_targets: dict[str, float] = {"left": 0.10, "right": 0.10}
        self.ticks = 0
        self.physics_step = 0
        self.capture_calls = 0
        self.last_streamed_waypoints: dict[str, list[list[float]]] = {}

        # Pinhole 640x480 camera looking straight down at the table from (0, 0, 1.565)
        self.intrinsic = np.array([[520.0, 0.0, 320.0], [0.0, 520.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        # Camera +X = world +X, Camera +Y = world -Y, Camera +Z = world -Z (looking down)
        self.head_cam2world = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, -1.0, 1.565],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        # Oblique wrist camera looking toward (0, 0, 0.765) from (-0.30, -0.20, 1.165)
        z_dir = np.array([0.30, 0.20, -0.40], dtype=np.float64)
        z_dir /= np.linalg.norm(z_dir)
        x_dir = np.cross(z_dir, np.array([0.0, 0.0, 1.0]))
        x_dir /= np.linalg.norm(x_dir)
        y_dir = np.cross(z_dir, x_dir)
        self.wrist_cam2world = np.eye(4, dtype=np.float64)
        self.wrist_cam2world[:3, 0] = x_dir
        self.wrist_cam2world[:3, 1] = y_dir
        self.wrist_cam2world[:3, 2] = z_dir
        self.wrist_cam2world[:3, 3] = np.array([-0.30, -0.20, 1.165])

    def capabilities(self) -> frozenset[str]:
        return self._caps

    def read_proprio(self) -> dict[str, Any]:
        ee: dict[str, Any] = {}
        for arm in ("left", "right"):
            fk = self.kin.fk(arm, self.joints[arm])
            gap = sum(self.fingers[arm])
            tgt = self.finger_targets[arm]
            ee[arm] = {
                "joints_rad": list(self.joints[arm]),
                "joint_velocities_rad_s": [0.0] * self.kin.dof,
                "joint_efforts_nm": [1.2] * self.kin.dof,
                "pose_xyz_xyzw": fk["pose_xyz_xyzw"],
                "finger_positions_m": list(self.fingers[arm]),
                "finger_gap_m": gap,
                "finger_target_sum_m": tgt,
                "finger_excess_over_target_m": gap - tgt,
            }
        out: dict[str, Any] = {"end_effectors": ee}
        if self.large_blob_kb > 0:
            out["diagnostic_trace"] = "Z" * (self.large_blob_kb * 1024)
        return out

    def capture_rgbd(self, *, include_depth: bool = True) -> dict[str, Any]:
        self.capture_calls += 1
        rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        rgb[..., 1] = 120
        # Flat table at z = 0.765 -> optical depth from z=1.565 is 0.800 m everywhere, with one NaN pixel
        depth_head = np.full((480, 640), 0.800, dtype=np.float32)
        depth_head[0, 0] = np.nan
        # Place a synthetic 4 cm tall block at center pixels [220:260, 300:340] (z_world = 0.805 -> depth = 0.760)
        depth_head[220:260, 300:340] = 0.760

        cams: dict[str, Any] = {}
        for cname, c2w in (("head", self.head_cam2world), ("left_wrist", self.wrist_cam2world), ("right_wrist", self.wrist_cam2world)):
            entry: dict[str, Any] = {
                "rgb": rgb.copy(),
                "intrinsic_3x3": self.intrinsic.copy(),
                "cam2world_4x4": c2w.copy(),
            }
            if include_depth:
                entry["depth_m"] = depth_head.copy()
            cams[cname] = entry
        return {"cameras": cams}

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
    ) -> ActionReceipt:
        wps = [[float(v) for v in q] for q in waypoints_q]
        self.last_streamed_waypoints[arm] = wps
        n_ticks = min(max_ticks, max(1, len(wps) - 1))
        step_start = self.physics_step
        self.ticks += n_ticks
        self.physics_step += n_ticks * PHYSICS_STEPS_PER_TICK
        self.joints[arm] = list(wps[min(len(wps) - 1, max_ticks)])
        meas_pose = self.kin.fk(arm, self.joints[arm])["pose_xyz_xyzw"]

        pos_err = 0.0
        ori_err = 0.0
        if target_pose_xyz_xyzw is not None:
            pos_err = float(np.linalg.norm(np.asarray(target_pose_xyz_xyzw[:3]) - np.asarray(meas_pose[:3])))
            r_err = Rotation.from_quat(target_pose_xyz_xyzw[3:7]) * Rotation.from_quat(meas_pose[3:7]).inv()
            ori_err = float(np.linalg.norm(r_err.as_rotvec()))

        max_dev = 0.0
        if line_start_xyz is not None and line_end_xyz is not None:
            a = np.asarray(line_start_xyz, dtype=np.float64)
            b = np.asarray(line_end_xyz, dtype=np.float64)
            ab = b - a
            denom = float(ab @ ab)
            for q in wps:
                p = np.asarray(self.kin.fk(arm, q)["pose_xyz_xyzw"][:3], dtype=np.float64)
                t = 0.0 if denom < 1e-12 else max(0.0, min(1.0, float((p - a) @ ab) / denom))
                max_dev = max(max_dev, float(np.linalg.norm(p - (a + t * ab))))

        fgap = sum(self.fingers[arm])
        ftgt = self.finger_targets[arm]
        return ActionReceipt(
            action_id=f"sim-move-{uuid.uuid4().hex[:8]}",
            tool="stream_joint_path",
            arm=arm,
            stop_reason="completed_trajectory" if len(wps) - 1 <= max_ticks else "tick_budget",
            planned_path_kind=planned_path_kind,
            ticks_executed=n_ticks,
            sim_seconds=round(n_ticks * CONTROL_PERIOD_S, 4),
            physics_step_start=step_start,
            physics_step_end=self.physics_step,
            position_error_m=round(pos_err, 6),
            max_line_deviation_m=round(max_dev, 6),
            orientation_error_rad=round(ori_err, 6),
            finger_gap_m=round(fgap, 6),
            finger_target_sum_m=round(ftgt, 6),
            finger_excess_over_target_m=round(fgap - ftgt, 6),
            min_self_clearance_m=min_self_clearance_m,
            closest_link_pair=closest_link_pair,
            min_inter_arm_clearance_m=min_inter_arm_clearance_m,
            peak_joint_effort_nm=2.5,
            measured_pose_xyz_xyzw=meas_pose,
            measured_joints_rad=list(self.joints[arm]),
        )

    def drive_gripper(self, targets_width_m: Mapping[str, float], *, max_ticks: int = 25) -> ActionReceipt:
        step_start = self.physics_step
        n_ticks = min(5, max_ticks)
        self.ticks += n_ticks
        self.physics_step += n_ticks * PHYSICS_STEPS_PER_TICK
        arm = next(iter(targets_width_m))
        for side, tgt in targets_width_m.items():
            self.finger_targets[side] = float(tgt)
            # Simulate grasping an object of `object_width_m` when commanded narrower than object_width_m
            actual_gap = max(self.object_width_m, float(tgt)) if float(tgt) < self.object_width_m else float(tgt)
            self.fingers[side] = [0.5 * actual_gap, 0.5 * actual_gap]
        fgap = sum(self.fingers[arm])
        ftgt = self.finger_targets[arm]
        return ActionReceipt(
            action_id=f"sim-grip-{uuid.uuid4().hex[:8]}",
            tool="gripper",
            arm=arm,
            stop_reason="stalled" if fgap > ftgt + 1e-4 else "completed_trajectory",
            planned_path_kind="gripper",
            ticks_executed=n_ticks,
            sim_seconds=round(n_ticks * CONTROL_PERIOD_S, 4),
            physics_step_start=step_start,
            physics_step_end=self.physics_step,
            finger_gap_m=round(fgap, 6),
            finger_target_sum_m=round(ftgt, 6),
            finger_excess_over_target_m=round(fgap - ftgt, 6),
            measured_pose_xyz_xyzw=self.kin.fk(arm, self.joints[arm])["pose_xyz_xyzw"],
            measured_joints_rad=list(self.joints[arm]),
        )

    def hold_steps(self, ticks: int) -> ActionReceipt:
        step_start = self.physics_step
        self.ticks += ticks
        self.physics_step += ticks * PHYSICS_STEPS_PER_TICK
        return ActionReceipt(
            action_id=f"sim-hold-{uuid.uuid4().hex[:8]}",
            tool="wait_ticks",
            arm="both",
            stop_reason="completed_trajectory",
            planned_path_kind="hold",
            ticks_executed=ticks,
            sim_seconds=round(ticks * CONTROL_PERIOD_S, 4),
            physics_step_start=step_start,
            physics_step_end=self.physics_step,
        )

    def step_opponent_turn(self, max_ticks: int = 250) -> ActionReceipt:
        step_start = self.physics_step
        used = min(20, max_ticks)
        self.ticks += used
        self.physics_step += used * PHYSICS_STEPS_PER_TICK
        return ActionReceipt(
            action_id=f"sim-opp-{uuid.uuid4().hex[:8]}",
            tool="step_opponent",
            arm="none",
            stop_reason="opponent_finished",
            planned_path_kind="opponent",
            ticks_executed=used,
            sim_seconds=round(used * CONTROL_PERIOD_S, 4),
            physics_step_start=step_start,
            physics_step_end=self.physics_step,
        )

    def clock(self) -> dict[str, float | int]:
        return {"ticks": self.ticks, "sim_seconds": round(self.ticks * CONTROL_PERIOD_S, 4), "physics_step": self.physics_step}

    def budget(self) -> dict[str, int | None]:
        return {"ticks_used": self.ticks, "ticks_allowed": 400}

    def task_instruction(self) -> str:
        return "Pick up the test block and place it in the target zone."

    def close(self) -> None:
        pass


class FakeSimInspector:
    def scene_read(self) -> dict[str, Any]:
        return {"objects": {"block_0": {"pose_xyz_xyzw": [0.0, 0.0, 0.785, 0.0, 0.0, 0.0, 1.0], "size_m": [0.04, 0.04, 0.04]}}}

    def scene_export_all(self, dest_dir: Path) -> dict[str, Any]:
        dest_dir.mkdir(parents=True, exist_ok=True)
        (dest_dir / "scene_manifest.json").write_text('{"exported": true}\n', encoding="utf-8")
        return {"dest_dir": str(dest_dir), "files": ["scene_manifest.json"]}

    def evaluate_four_way(self, *, model_declared_finished: bool, model_final_self_check: dict[str, Any] | None = None) -> EvalReadout:
        return EvalReadout(
            original_reward=1.0,
            original_score=1.0,
            met_within_original_tick_limit=True,
            original_ticks_used=10,
            original_ticks_limit=400,
            unmet_original_conditions=[],
            without_arms_home_passed=True,
            arms_home_was_only_blocker=False,
            without_arms_home_unmet=[],
            physical_verification_passed=True,
            max_mesh_penetration_mm=0.0,
            open_gripper_support_ratio=1.0,
            physical_findings=[],
            model_declared_finished=model_declared_finished,
            model_final_self_check=model_final_self_check,
            self_check_matches_physical=True,
        )

    def flush_recordings(self) -> dict[str, Any]:
        return {"videos": []}


@pytest.fixture()
def test_workspace() -> Path:
    verify_test_storage()
    root = ZOETIC_V2_DATA_ROOT / f"_unit_test_b1_{uuid.uuid4().hex[:8]}"
    root.mkdir(parents=True, exist_ok=True)
    yield root
    shutil.rmtree(root, ignore_errors=True)


def test_zero_ora_or_simulator_imports() -> None:
    forbidden = ("ora", "robodojo_generic", "isaacsim", "isaaclab", "omni", "pxr")
    loaded = [m for m in sys.modules if m.split(".")[0] in forbidden]
    assert loaded == [], f"Forbidden legacy/simulator modules imported: {loaded}"


def test_b601_and_arx_x5_fk_ik_roundtrip_submillimeter() -> None:
    kin = RobotKinematics("b601")
    assert kin.dof == 6
    rng = np.random.default_rng(42)
    lo, hi = kin.joint_limits[:, 0], kin.joint_limits[:, 1]

    for arm in ("left", "right"):
        for _ in range(20):
            q_true = rng.uniform(lo + 0.15 * (hi - lo), hi - 0.15 * (hi - lo))
            fk_res = kin.fk(arm, q_true)
            pose = fk_res["pose_xyz_xyzw"]
            assert len(pose) == 7
            assert "gripper_end" in fk_res["link_frames"]
            # Perturb seed by up to 0.20 rad per joint
            q_seed = np.clip(q_true + rng.uniform(-0.20, 0.20, size=6), lo, hi)
            ik_res = kin.solve_ik(arm, pose[:3], pose[3:], q_seed)
            assert ik_res["feasible"] is True
            assert ik_res["pos_error_m"] < 1e-3, f"FK->IK pos error >= 1mm: {ik_res['pos_error_m']}"
            assert ik_res["ori_error_rad"] < 1e-2

            fk_check = kin.fk(arm, ik_res["joints_rad"])["pose_xyz_xyzw"]
            pos_diff = float(np.linalg.norm(np.asarray(fk_check[:3]) - np.asarray(pose[:3])))
            assert pos_diff < 1e-3

    # Verify ARX X5 URDF also loads and solves FK->IK < 1 mm
    kin_x5 = RobotKinematics("arx_x5")
    q_x5 = [0.1, 0.7, 0.9, -0.2, 0.3, -0.4]
    fk_x5 = kin_x5.fk("left", q_x5)["pose_xyz_xyzw"]
    ik_x5 = kin_x5.solve_ik("left", fk_x5[:3], fk_x5[3:], [0.0, 0.8, 0.8, 0.0, 0.0, 0.0])
    assert ik_x5["feasible"] is True
    assert ik_x5["pos_error_m"] < 1e-3


def test_b601_link3_link5_stl_clearance_and_plan_line_guards() -> None:
    kin = RobotKinematics("b601")
    home_q = [0.0, -1.0, -1.2, 0.0, 0.0, 0.0]
    clr = kin.clearance(home_q, home_q, table_top_z_m=DECLARED_TABLE_TOP_Z_M)
    # At home, link3-link5 STL hull signed distance is ~2.58 mm (> 0.3 mm elbow guard)
    assert clr["left_pair"] == ("link3", "link5")
    assert 0.001 < clr["left_self_m"] < 0.010
    assert clr["inter_arm_m"] > 0.20
    assert clr["min_table_clearance_m"] is not None and clr["min_table_clearance_m"] > 0.05

    # Also verify pure-NumPy SAT fallback agrees on disjoint positive separation at home
    frames_home = kin._compute_all_link_matrices("left", home_q)
    d_sat = sat_convex_signed_distance(
        kin._model.convex_hulls["link3"],
        frames_home["link3"],
        kin._model.convex_hulls["link5"],
        frames_home["link5"],
    )
    assert d_sat > 0.0005

    # Plan a valid 8 cm Cartesian straight line
    p0 = kin.fk("left", home_q)["pose_xyz_xyzw"]
    plan_ok = kin.plan_line(
        "left",
        home_q,
        home_q,
        [p0[0] + 0.04, p0[1] + 0.05, p0[2] - 0.03],
        p0[3:],
        speed_scale=0.8,
        open_jaws=True,
    )
    assert plan_ok["feasible"] is True
    assert plan_ok["planned_fraction"] == pytest.approx(1.0)
    assert plan_ok["stop_reason"] == "completed_trajectory"
    diffs = np.abs(np.diff(np.asarray(plan_ok["waypoints_q"]), axis=0))
    assert float(diffs.max()) <= 0.05 * 0.8 + 1e-7

    # Unreachable target 3 metres away stops cleanly with partial fraction and valid waypoints
    plan_far = kin.plan_line("left", home_q, home_q, [0.0, 3.0, 2.0], p0[3:])
    assert plan_far["feasible"] is False
    assert 0.0 <= plan_far["planned_fraction"] < 1.0
    assert plan_far["stop_reason"] in ("ik_infeasible", "self_clearance_guard", "workspace_bounds")

    # Open-jaw 180-deg flip recovery when joint6 limit blocks direct wrist orientation
    q_near_j6_limit = [0.0, -1.0, -1.2, 0.0, 0.5, 2.95]
    p_lim = kin.fk("left", q_near_j6_limit)["pose_xyz_xyzw"]
    # Rotate +30 deg about local +X so unwrapped joint6 would exceed +3.14 rad, whereas 180-deg flip lands near -0.49 rad
    r_blocked = Rotation.from_quat(p_lim[3:]) * Rotation.from_rotvec([-0.45, 0.0, 0.0])
    plan_no_flip = kin.plan_line("left", q_near_j6_limit, home_q, p_lim[:3], r_blocked.as_quat(), open_jaws=False)
    plan_with_flip = kin.plan_line("left", q_near_j6_limit, home_q, p_lim[:3], r_blocked.as_quat(), open_jaws=True)
    assert plan_with_flip["planned_fraction"] >= plan_no_flip["planned_fraction"]


def test_depth_table_plane_estimator() -> None:
    kin = RobotKinematics("b601")
    backend = FakeMemoryBackend(kin)
    rgbd = backend.capture_rgbd(include_depth=True)["cameras"]["head"]
    est = estimate_table_plane_from_depth(
        rgbd["depth_m"],
        rgbd["intrinsic_3x3"],
        rgbd["cam2world_4x4"],
        expected_z=DECLARED_TABLE_TOP_Z_M,
    )
    assert est["table_top_z_m"] == pytest.approx(0.765, abs=1e-3)
    assert est["inlier_fraction"] > 0.80


def test_no_depth_withdraws_depth_query_keeps_project_camera(test_workspace: Path) -> None:
    kin = RobotKinematics("b601")
    backend = FakeMemoryBackend(kin, caps=("depth_camera",))
    cfg = RunConfig(task="deposit_coin", depth_enabled=False).validated()
    run_dir = test_workspace / "run_no_depth"
    db = RunDB(run_dir / "run.db")
    try:
        tools = ToolBox(cfg, run_dir, db, backend, kin, inspector=FakeSimInspector())
        offered = {d["name"] for d in tools.definitions()}
        assert "project_camera" in offered
        assert "depth_query" not in offered
        assert "scene_read" not in offered
        # Verify zero blackbox composite scaffolds exist
        for forbidden_composite in ("place_and_release", "carry_to", "grasp_and_verify"):
            assert forbidden_composite not in offered

        with pytest.raises(PermissionError, match="depth_query"):
            tools.invoke("depth_query", {"camera": "head", "pixel_uv": [320, 240]})

        obs = tools.ensure_fresh_observation()
        assert obs["depth_enabled"] is False
        assert obs["cameras"]["head"]["depth_path"] is None
        assert not list(run_dir.rglob("*.npz"))

        # project_camera works accurately in --no-depth mode
        proj = tools.invoke(
            "project_camera",
            {
                "camera": "head",
                "points_world": [[0.10, -0.05, 0.765]],
                "pixels_uv": [[385.0, 272.5]],
                "plane_z_m": 0.765,
            },
        )
        pt_proj = proj["projected_points"][0]
        assert pt_proj["in_image"] is True
        assert pt_proj["pixel_uv"] == pytest.approx([385.0, 272.5], abs=1e-2)
        ray_hit = proj["rays"][0]["plane_hit_world_m"]
        assert ray_hit == pytest.approx([0.10, -0.05, 0.765], abs=1e-4)
    finally:
        db.close()


def test_lazy_observation_publish_and_rotate_ee_signed_direction(test_workspace: Path) -> None:
    kin = RobotKinematics("b601")
    backend = FakeMemoryBackend(kin)
    cfg = RunConfig(task="stack_blocks", depth_enabled=True, info_mode="full_feasibility").validated()
    run_dir = test_workspace / "run_lazy"
    db = RunDB(run_dir / "run.db")
    try:
        tools = ToolBox(cfg, run_dir, db, backend, kin, inspector=FakeSimInspector())
        offered = {d["name"] for d in tools.definitions()}
        assert {"depth_query", "scene_read", "scene_read_all", "step_opponent"}.issubset(offered)

        assert backend.capture_calls == 0
        obs1 = tools.ensure_fresh_observation()
        assert backend.capture_calls == 1
        # Calling ensure_fresh_observation again with no physical action must NOT re-render
        obs1_again = tools.ensure_fresh_observation()
        assert backend.capture_calls == 1
        assert obs1_again["obs_id"] == obs1["obs_id"]

        # Verify lossless float32 depth.npz preserves exact NaN and values
        npz_path = run_dir / obs1["cameras"]["head"]["depth_path"].lstrip("/")
        with np.load(npz_path, allow_pickle=False) as loaded:
            d_arr = loaded["depth"]
            assert d_arr.dtype == np.float32
            assert np.isnan(d_arr[0, 0])
            assert float(d_arr[240, 320]) == pytest.approx(0.760, abs=1e-6)

        # Verify depth_query unprojects synthetic block top to z_world = 0.805 m
        dq = tools.invoke("depth_query", {"camera": "head", "bbox_uv": [305, 225, 335, 255]})
        assert dq["valid_pixels"] > 800
        assert dq["centroid_world_m"] == pytest.approx([0.0, 0.0, 0.805], abs=2e-3)
        assert dq["plane_normal_world"][2] == pytest.approx(1.0, abs=1e-3)

        # Execute 4 consecutive physical actions -> 0 intermediate renders!
        pose0 = tools.invoke("robot_state", {})["end_effectors"]["left"]["pose_xyz_xyzw"]
        r1 = tools.invoke("move_line", {"arm": "left", "pose_xyz_xyzw": [pose0[0], pose0[1] + 0.02, pose0[2], *pose0[3:]]}, round_idx=0)
        r2 = tools.invoke("gripper", {"arm": "left", "width_m": "close"}, round_idx=0)
        r3 = tools.invoke("wait_ticks", {"ticks": 4}, round_idx=0)
        r4 = tools.invoke("step_opponent", {"max_ticks": 30}, round_idx=0)
        assert backend.capture_calls == 1
        assert r1["stop_reason"] == "completed_trajectory"
        assert r2["finger_gap_m"] == pytest.approx(0.024)
        assert r2["finger_target_sum_m"] == pytest.approx(0.0)
        assert r2["finger_excess_over_target_m"] == pytest.approx(0.024)
        assert r3["ticks_executed"] == 4
        assert r4["stop_reason"] == "opponent_finished"

        # Next round boundary triggers exactly 1 new observation
        obs2 = tools.ensure_fresh_observation()
        assert backend.capture_calls == 2
        assert obs2["obs_id"] != obs1["obs_id"]

        # Verify rotate_ee +180 deg vs -180 deg preserves opposite joint6 travel directions!
        home = [0.0, -1.0, -1.2, 0.0, 0.0, 0.0]
        tools.invoke("move_joints", {"arm": "left", "target_joints_rad": home}, round_idx=1)
        tools.invoke("rotate_ee", {"arm": "left", "angle_deg": 180.0, "axis": "approach"}, round_idx=1)
        q_pos = backend.joints["left"][5]
        tools.invoke("move_joints", {"arm": "left", "target_joints_rad": home}, round_idx=1)
        tools.invoke("rotate_ee", {"arm": "left", "angle_deg": -180.0, "axis": "approach"}, round_idx=1)
        q_neg = backend.joints["left"][5]
        assert q_pos * q_neg < -2.0, f"+180 and -180 failed to turn opposite ways: {q_pos} vs {q_neg}"
    finally:
        db.close()


def test_run_python_large_payload_zero_deadlock_and_skills(test_workspace: Path) -> None:
    kin = RobotKinematics("b601")
    # Backend returns > 160 KiB payload on every robot_state call to stress-test bidirectional >128 KiB framing
    backend = FakeMemoryBackend(kin, large_blob_kb=160)
    cfg = RunConfig(task="deposit_coin").validated()
    run_dir = test_workspace / "run_py"
    db = RunDB(run_dir / "run.db")
    try:
        tools = ToolBox(cfg, run_dir, db, backend, kin, inspector=FakeSimInspector())
        script = """
import skills

st = tools.robot_state()
assert len(st["diagnostic_trace"]) == 160 * 1024
pose = st["end_effectors"]["left"]["pose_xyz_xyzw"]
xyz, quat = pose[:3], pose[3:]

grasp_out = skills.approach_and_grasp(
    tools,
    arm="left",
    pregrasp_xyz=[xyz[0], xyz[1] + 0.02, xyz[2]],
    grasp_xyz=[xyz[0], xyz[1] + 0.02, xyz[2] - 0.02],
    orientation_xyzw=quat,
    open_width_m=0.08,
    close_width_m=0.0,
    lift_xyz=[xyz[0], xyz[1] + 0.02, xyz[2] + 0.02],
    settle_ticks=3,
)
carry_out = skills.linear_carry(
    tools,
    arm="left",
    waypoints_xyz=[[xyz[0] + 0.03, xyz[1] + 0.02, xyz[2] + 0.02]],
    orientation_xyzw=quat,
)
place_out = skills.gentle_place(
    tools,
    arm="left",
    preplace_xyz=[xyz[0] + 0.03, xyz[1] + 0.02, xyz[2] + 0.01],
    place_xyz=[xyz[0] + 0.03, xyz[1] + 0.02, xyz[2] - 0.01],
    retreat_xyz=[xyz[0] + 0.03, xyz[1] + 0.02, xyz[2] + 0.03],
    orientation_xyzw=quat,
    release_width_m=0.08,
    settle_ticks=2,
)

# Emit > 150 KiB on stdout AND return > 180 KiB in RESULT simultaneously
print("S" * (150 * 1024))
RESULT = {
    "big_return": "R" * (180 * 1024),
    "grasp_excess_m": grasp_out["final_finger_excess_m"],
    "lift_z_delta_m": grasp_out["lift_z_delta_m"],
    "carry_segments": carry_out["segments_executed"],
    "release_gap_m": place_out["release_finger_gap_m"],
}
"""
        py_res = tools.invoke("run_python", {"code": script, "timeout_s": 25.0}, round_idx=0)
        assert py_res["ok"] is True, f"run_python failed: {py_res}"
        assert len(py_res["stdout"]) >= 150 * 1024
        assert len(py_res["result"]["big_return"]) == 180 * 1024
        assert py_res["result"]["grasp_excess_m"] == pytest.approx(0.024)
        assert py_res["result"]["lift_z_delta_m"] == pytest.approx(0.04, abs=2e-3)
        assert py_res["result"]["carry_segments"] == 1
        assert py_res["result"]["release_gap_m"] == pytest.approx(0.08)
        # Zero hidden renders happened during the entire multi-step run_python skill execution!
        assert backend.capture_calls == 0

        # Direct test of triangulate_rays from two calibrated RGB cameras (head + left_wrist)
        target_pt = [0.05, -0.04, 0.81]
        p_head = tools.invoke("project_camera", {"camera": "head", "points_world": [target_pt]})["projected_points"][0]["pixel_uv"]
        p_wrist = tools.invoke("project_camera", {"camera": "left_wrist", "points_world": [target_pt]})["projected_points"][0]["pixel_uv"]
        r_head = tools.invoke("project_camera", {"camera": "head", "pixels_uv": [p_head]})["rays"][0]
        r_wrist = tools.invoke("project_camera", {"camera": "left_wrist", "pixels_uv": [p_wrist]})["rays"][0]
        tri = triangulate_rays(
            [r_head["ray_origin_world_m"], r_wrist["ray_origin_world_m"]],
            [r_head["ray_dir_world"], r_wrist["ray_dir_world"]],
        )
        assert tri["solvable"] is True
        assert tri["point_world_m"] == pytest.approx(target_pt, abs=1e-3)
        assert tri["max_ray_miss_m"] < 1e-3

        fin = tools.invoke("finish_episode", {"summary": "done"}, round_idx=0)
        assert fin["declared_finished"] is True
        assert tools.finish_declared() is True
        assert (run_dir / "public/control/policy-finish.json").is_file()

        # Verify 80-call cap inside run_python
        cap_res = tools.invoke("run_python", {"code": "for _ in range(85):\n    tools.robot_state()\n"})
        assert cap_res["ok"] is False
        assert cap_res["tool_calls_made"] == 80
        assert "80" in (cap_res["error"] or "")
    finally:
        db.close()


def test_direct_skills_and_runner_acceptance_integration(test_workspace: Path) -> None:
    from zoetic.runner import execute_run

    cfg = RunConfig(task="deposit_coin", mode="acceptance")
    summary = execute_run(
        cfg,
        backend_factory=lambda c, _rdir, _db: (
            FakeMemoryBackend(RobotKinematics(c.robot)),
            FakeSimInspector(),
            {"backend": "FakeMemoryBackend"},
        ),
        base_data_root=test_workspace,
    )
    assert summary["stop_reason"] == "acceptance_passed"
    assert summary["acceptance_results"]["passed"] is True
    # Also ensure direct Python invocation of skills works against ToolBox
    kin = RobotKinematics("b601")
    backend = FakeMemoryBackend(kin)
    db = RunDB(test_workspace / "direct_skills.db")
    try:
        tb = ToolBox(cfg.validated(), test_workspace / "direct_skills", db, backend, kin)
        p = tb.invoke("robot_state", {})["end_effectors"]["right"]["pose_xyz_xyzw"]
        out = approach_and_grasp(
            tb,
            arm="right",
            pregrasp_xyz=p[:3],
            grasp_xyz=p[:3],
            orientation_xyzw=p[3:],
            open_width_m=0.06,
            close_width_m=0.0,
            settle_ticks=1,
        )
        assert len(out["receipts"]) == 5
        out_c = linear_carry(tb, arm="right", waypoints_xyz=[p[:3]], orientation_xyzw=p[3:])
        assert out_c["segments_executed"] == 1
        out_p = gentle_place(
            tb,
            arm="right",
            preplace_xyz=p[:3],
            place_xyz=p[:3],
            retreat_xyz=p[:3],
            orientation_xyzw=p[3:],
            release_width_m=0.06,
            settle_ticks=1,
        )
        assert out_p["release_finger_gap_m"] == pytest.approx(0.06)
    finally:
        db.close()
