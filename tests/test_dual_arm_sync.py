"""Offline verification of Option A dual-arm synchronous control & M08 inter-arm upgrades."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from zoetic.kinematics import RobotKinematics, _hppfcl
from zoetic.prompts import build_system_prompt
from zoetic.protocol import RunConfig
from zoetic.sim_robodojo import SimRobodojoBackend
from zoetic.storage import RunDB
from zoetic.tools import ToolBox
from zoetic import viewer

from tests.test_kinematics_and_tools import FakeMemoryBackend, FakeSimInspector, test_workspace  # noqa: F401


def _make_tools(test_workspace: Path, name: str = "dual_test"):
    kin = RobotKinematics("b601")
    backend = FakeMemoryBackend(kin)
    cfg = RunConfig(task="play_stacking_toy", depth_enabled=True, clean_mode=True).validated()
    run_dir = test_workspace / name
    db = RunDB(run_dir / "run.db")
    tools = ToolBox(cfg, run_dir, db, backend, kin, inspector=FakeSimInspector())
    return kin, backend, cfg, run_dir, db, tools


def test_move_line_dual_moves_both_arms_on_same_ticks_and_preserves_cartesian_line(test_workspace: Path) -> None:
    kin, backend, _cfg, _run_dir, db, tools = _make_tools(test_workspace, "line_dual")
    try:
        st0 = tools.invoke("robot_state", {})["end_effectors"]
        p_l0 = list(st0["left"]["pose_xyz_xyzw"])
        p_r0 = list(st0["right"]["pose_xyz_xyzw"])
        tgt_l = [p_l0[0] - 0.03, p_l0[1] - 0.02, p_l0[2] - 0.04]
        tgt_r = [p_r0[0] + 0.03, p_r0[1] - 0.02, p_r0[2] - 0.05]

        chk = tools.invoke("kinematics_check_dual", {
            "targets": {
                "left": {"target_xyz": tgt_l, "orientation_xyzw": p_l0[3:]},
                "right": {"target_xyz": tgt_r, "orientation_xyzw": p_r0[3:]},
            },
            "sync_arrival": True,
        })
        assert chk["feasible"] is True
        assert chk["total_motion_ticks"] > 0
        assert chk["per_arm"]["left"]["feasible"] is True
        assert chk["per_arm"]["right"]["feasible"] is True

        rcpt = tools.invoke("move_line_dual", {
            "targets": {
                "left": {"target_xyz": tgt_l, "orientation_xyzw": p_l0[3:]},
                "right": {"target_xyz": tgt_r, "orientation_xyzw": p_r0[3:]},
            },
            "sync_arrival": True,
        }, round_idx=0)
        assert rcpt["tool"] == "move_line_dual"
        assert rcpt["arm"] == "both"
        assert rcpt["stop_reason"] == "completed_trajectory"
        assert rcpt["ticks_executed"] > 0
        assert rcpt["per_arm"]["left"]["ticks_executed"] == rcpt["ticks_executed"]
        assert rcpt["per_arm"]["right"]["ticks_executed"] == rcpt["ticks_executed"]
        assert rcpt["per_arm"]["left"]["max_line_deviation_m"] < 0.002
        assert rcpt["per_arm"]["right"]["max_line_deviation_m"] < 0.002
        assert rcpt["per_arm"]["left"]["position_error_m"] < 0.002
        assert rcpt["per_arm"]["right"]["position_error_m"] < 0.002

        act = viewer.summarize_arm_activity([rcpt])
        assert act["dual_arm_motion_ticks"] == rcpt["ticks_executed"]
        assert act["dual_arm_overlap_ratio"] == pytest.approx(1.0)
    finally:
        db.close()


def test_run_sync_mixed_tools_and_run_python_ergonomics(test_workspace: Path) -> None:
    kin, backend, _cfg, run_dir, db, tools = _make_tools(test_workspace, "run_sync_mixed")
    try:
        st0 = tools.invoke("robot_state", {})["end_effectors"]
        p_l0 = list(st0["left"]["pose_xyz_xyzw"])
        q_r0 = list(st0["right"]["joints_rad"])
        q_r1 = [q_r0[0] - 0.12, q_r0[1], q_r0[2], q_r0[3], q_r0[4], q_r0[5]]

        # Inside run_python: mix tuple syntax for run_sync + gripper + kinematics_check_dual + move_joints_dual
        py = tools.invoke("run_python", {"code": f"""
chk = kinematics_check_dual(targets={{
    "left": {{"target_xyz": [{p_l0[0]-0.02:.4f}, {p_l0[1]:.4f}, {p_l0[2]-0.03:.4f}]}},
    "right": {{"target_joints_rad": {q_r1!r}}},
}})
assert chk["feasible"] is True
r1 = run_sync(
    left=("move_line", {{"target_xyz": [{p_l0[0]-0.02:.4f}, {p_l0[1]:.4f}, {p_l0[2]-0.03:.4f}]}}),
    right=("move_joints", {{"target_joints_rad": {q_r1!r}}}),
    stop_policy="independent_latch",
)
r_grip = run_sync(commands={{
    "left": {{"tool": "gripper", "width_m": "close"}},
    "right": {{"tool": "gripper", "width_m": 0.08}},
}})
r_mix_err = None
try:
    run_sync(commands={{"left": {{"tool": "gripper", "width_m": "open"}}, "right": {{"tool": "move_joints", "target_joints_rad": {q_r0!r}}}}})
except Exception as exc:
    r_mix_err = str(exc)
r_back = move_joints_dual(targets={{"left": {st0["left"]["joints_rad"]!r}, "right": {q_r0!r}}})
RESULT = {{"r1_arm": r1["arm"], "r1_ticks": r1["ticks_executed"], "grip_arm": r_grip["arm"], "mix_err": r_mix_err, "back_stop": r_back["stop_reason"]}}
"""}, round_idx=0)
        assert py["ok"] is True, py
        res = py["result"]
        assert res["r1_arm"] == "both" and res["r1_ticks"] > 0
        assert res["grip_arm"] == "both"
        assert "cannot mix 'gripper'" in (res["mix_err"] or "")
        assert res["back_stop"] == "completed_trajectory"

        # Check viewer.generate_run_report captures dual-arm activity
        vpaths = viewer.generate_run_report(run_dir, db)
        assert "双臂同步运动重叠 ticks" in Path(vpaths["report_md"]).read_text(encoding="utf-8")
        assert "Dual-Arm Activity Timeline" in Path(vpaths["replay_html"]).read_text(encoding="utf-8")
    finally:
        db.close()


def test_coupled_stop_vs_independent_latch_on_mid_motion_stall(test_workspace: Path) -> None:
    kin, backend, _cfg, _run_dir, db, tools = _make_tools(test_workspace, "stop_policies")
    try:
        st0 = tools.invoke("robot_state", {})["end_effectors"]
        q_l0 = list(st0["left"]["joints_rad"])
        q_r0 = list(st0["right"]["joints_rad"])
        q_l_tgt = [q_l0[0] + 0.35, q_l0[1], q_l0[2], q_l0[3], q_l0[4], q_l0[5]]
        q_r_tgt = [q_r0[0] - 0.35, q_r0[1], q_r0[2], q_r0[3], q_r0[4], q_r0[5]]

        # Hook left arm stall at tick 2 -> coupled_stop must latch BOTH arms
        backend.stall_hook = ("left", 2)
        rc_coupled = tools.invoke("move_joints_dual", {
            "targets": {"left": q_l_tgt, "right": q_r_tgt},
            "stop_policy": "coupled_stop",
        }, round_idx=0)
        assert rc_coupled["stop_reason"] == "stalled"
        assert rc_coupled["stop_policy"] == "coupled_stop"
        assert rc_coupled["per_arm"]["left"]["stop_reason"] == "stalled"
        assert rc_coupled["per_arm"]["right"]["stop_reason"] == "stopped_with_partner"
        assert rc_coupled["ticks_executed"] == 3  # stopped immediately on tick idx 2 (3rd tick)

        # Reset and test independent_latch -> left latches at tick 2, right finishes all ticks
        backend.joints["left"] = list(q_l0)
        backend.joints["right"] = list(q_r0)
        backend.stall_hook = ("left", 2)
        rc_ind = tools.invoke("move_joints_dual", {
            "targets": {"left": q_l_tgt, "right": q_r_tgt},
            "stop_policy": "independent_latch",
        }, round_idx=1)
        assert rc_ind["stop_reason"] == "stalled"
        assert rc_ind["per_arm"]["left"]["stop_reason"] == "stalled"
        assert rc_ind["per_arm"]["left"]["ticks_executed"] == 2
        assert rc_ind["per_arm"]["right"]["stop_reason"] == "completed_trajectory"
        assert rc_ind["per_arm"]["right"]["position_error_m"] < 1e-4
    finally:
        db.close()


def test_crossing_path_inter_arm_guard_and_m08_bvh_fingers_and_escape(test_workspace: Path) -> None:
    kin = RobotKinematics("b601")
    seed = [0.0, -1.0, -1.2, 0.0, 0.0, 0.0]
    q_down_x = [-0.5, 0.5, 0.5, 0.5]
    q_down_y = [-0.70710678, 0.0, 0.70710678, 0.0]

    # 1. Closed fingers vs 10 cm default open fingers in inter-arm clearance:
    # With right gripper lower than left (z=0.82 vs 0.90), open left jaws (-0.018 m) collide while closed (+0.016 m) clear.
    ql_sol = kin.solve_ik("left", [-0.075, -0.10, 0.90], q_down_x, seed)
    sr_sol = kin.solve_ik("right", [0.075, -0.10, 0.82], q_down_x, seed)
    assert ql_sol["feasible"] and sr_sol["feasible"]
    c_open = kin.clearance(kin.pack_arm_q(ql_sol["joints_rad"], 0.05), kin.pack_arm_q(sr_sol["joints_rad"], 0.05))
    c_closed = kin.clearance(kin.pack_arm_q(ql_sol["joints_rad"], 0.0), kin.pack_arm_q(sr_sol["joints_rad"], 0.0))
    assert c_open["inter_arm_m"] < 0.005
    assert c_closed["inter_arm_m"] > 0.005
    assert c_closed["inter_arm_m"] > c_open["inter_arm_m"] + 0.02

    if _hppfcl is not None:
        # Confirm BVH narrow-phase is active when close: at dx=0.080 (down_y), sphere broad-phase says < 0 while STL BVH says > +0.004 m
        ql_close = kin.solve_ik("left", [-0.080, -0.10, 0.88], q_down_y, seed)["joints_rad"]
        qr_close = kin.solve_ik("right", [0.080, -0.10, 0.88], q_down_y, seed)["joints_rad"]
        _, ls = kin._arm_world_geometry("left", kin.pack_arm_q(ql_close, 0.0))
        _, rs = kin._arm_world_geometry("right", kin.pack_arm_q(qr_close, 0.0))
        from scipy.spatial.distance import cdist
        raw_sphere = min(float(np.min(cdist(ls[la][0], rs[rb][0]) - (ls[la][1][:, None] + rs[rb][1][None, :]))) for la in ls for rb in rs)
        clr_exact = kin.clearance(kin.pack_arm_q(ql_close, 0.0), kin.pack_arm_q(qr_close, 0.0))
        assert clr_exact["inter_arm_m"] > raw_sphere + 0.002

    # 2. Test inter_arm_guard escaping branch: start < 5 mm apart -> moving outward succeeds, moving inward blocked!
    ql_near = ql_sol["joints_rad"]
    qr_near = sr_sol["joints_rad"]
    retreat = kin.plan_line("left", ql_near, qr_near, [-0.12, -0.10, 0.90], q_down_x, finger_q=[0.05, 0.05], other_finger_q=[0.05, 0.05])
    assert retreat["stop_reason"] == "completed_trajectory" and retreat["planned_fraction"] == pytest.approx(1.0)
    inward = kin.plan_line("left", ql_near, qr_near, [-0.025, -0.10, 0.90], q_down_x, finger_q=[0.05, 0.05], other_finger_q=[0.05, 0.05])
    assert inward["stop_reason"] == "inter_arm_guard"

    # 3. ToolBox crossing check via kinematics_check_dual + move_line_dual catches dynamic crossing
    _kin, _b, _c, _rd, db, tools = _make_tools(test_workspace, "crossing")
    try:
        cross_chk = tools.invoke("kinematics_check_dual", {
            "targets": {
                "left": {"target_xyz": [0.01, -0.15, 0.90], "orientation_xyzw": q_down_x},
                "right": {"target_xyz": [-0.01, -0.15, 0.90], "orientation_xyzw": q_down_x},
            }
        })
        assert cross_chk["feasible"] is False
        assert cross_chk["stop_reason"] == "inter_arm_guard"
        assert cross_chk["min_inter_arm_clearance_m"] < 0.005
        assert len(cross_chk["closest_inter_arm_pair"]) == 2
    finally:
        db.close()


def test_real_backend_stream_multi_joint_paths_steps_both_arms_simultaneously() -> None:
    commanded: list[dict[str, list[float]]] = []
    q_l = [0.0, -1.0, -1.2, 0.0, 0.0, 0.0]
    q_r = [0.0, -1.0, -1.2, 0.0, 0.0, 0.0]

    backend = object.__new__(SimRobodojoBackend)
    backend._action_seq = 0
    backend._cfg = RunConfig("play_stacking_toy", task_time_limit_ticks=None)
    robot_l = SimpleNamespace(arm_name="left_arm", arm_joint_indices=list(range(6)))
    robot_r = SimpleNamespace(arm_name="right_arm", arm_joint_indices=list(range(6)))
    backend._robots = {"left": robot_l, "right": robot_r}
    sim_inner = SimpleNamespace(current_time_step_index=0)
    rm = SimpleNamespace(process_name=lambda n: n)
    backend._env = SimpleNamespace(sim=SimpleNamespace(sim=sim_inner), robot_manager=rm, take_action_cnt=[0])

    def step_tick(cmd):
        commanded.append({k: list(v["position"]) for k, v in cmd.items()})
        sim_inner.current_time_step_index += 10
        backend._env.take_action_cnt[0] += 1
        if "left_arm" in cmd:
            for i in range(6):
                q_l[i] = float(cmd["left_arm"]["position"][i])
        if "right_arm" in cmd:
            for i in range(6):
                q_r[i] = float(cmd["right_arm"]["position"][i])

    backend._step_control_tick = step_tick
    backend._peak_effort_nm = lambda arm: 2.0
    backend._maybe_video_frame = lambda *, force=False: None
    backend.read_proprio = lambda: {
        "end_effectors": {
            "left": {"pose_xyz_xyzw": [-0.25, -0.1, 0.90, 0.0, 1.0, 0.0, 0.0], "joints_rad": list(q_l), "finger_gap_m": 0.08},
            "right": {"pose_xyz_xyzw": [0.25, -0.1, 0.90, 0.0, 1.0, 0.0, 0.0], "joints_rad": list(q_r), "finger_gap_m": 0.08},
        },
        "measurement_source": "simulator_link_pose_and_joint_encoders",
    }

    rcpt = backend.stream_multi_joint_paths(
        {
            "left": [[0.0, -1.0, -1.2, 0.0, 0.0, 0.0], [0.05, -1.0, -1.2, 0.0, 0.0, 0.0], [0.10, -1.0, -1.2, 0.0, 0.0, 0.0]],
            "right": [[0.0, -1.0, -1.2, 0.0, 0.0, 0.0], [-0.05, -1.0, -1.2, 0.0, 0.0, 0.0]],
        },
        stop_policy="independent_latch",
    )
    assert rcpt.arm == "both"
    assert rcpt.stop_reason == "completed_trajectory"
    assert "left_arm" in commanded[0] and "right_arm" in commanded[0]
    assert commanded[0]["left_arm"][0] == pytest.approx(0.05)
    assert commanded[0]["right_arm"][0] == pytest.approx(-0.05)
    # On tick 2, right arm holds its final pose while left finishes
    assert commanded[1]["left_arm"][0] == pytest.approx(0.10)
    assert commanded[1]["right_arm"][0] == pytest.approx(-0.05)
    assert rcpt.per_arm["left"]["ticks_executed"] == 2
    assert rcpt.per_arm["right"]["ticks_executed"] == 1


def test_prompts_and_tool_specs_disclose_dual_arm_tools(test_workspace: Path) -> None:
    p_on = build_system_prompt(RunConfig(task="play_stacking_toy", dual_arm_tools=True), "Stack toys.")
    assert "move_line_dual" in p_on and "move_joints_dual" in p_on and "run_sync" in p_on and "kinematics_check_dual" in p_on

    p_off = build_system_prompt(RunConfig(task="play_stacking_toy", dual_arm_tools=False), "Stack toys.")
    for name in ("move_line_dual", "move_joints_dual", "run_sync", "kinematics_check_dual"):
        assert name not in p_off

    from zoetic.protocol import verify_pairwise_suite
    ver = verify_pairwise_suite([
        RunConfig(task="play_stacking_toy", dual_arm_tools=True),
        RunConfig(task="play_stacking_toy", dual_arm_tools=False),
    ], vary_axis="dual_arm_tools")
    assert ver["verified"] is True

    kin = RobotKinematics("b601")
    cfg_off = RunConfig(task="play_stacking_toy", dual_arm_tools=False).validated()
    db = RunDB(test_workspace / "disabled_tools.db")
    try:
        tools = ToolBox(cfg_off, test_workspace / "disabled_tools", db, FakeMemoryBackend(kin), kin, inspector=FakeSimInspector())
        offered = {d["name"] for d in tools.definitions()}
        assert not (offered & {"move_line_dual", "move_joints_dual", "kinematics_check_dual", "run_sync"})
        with pytest.raises(PermissionError):
            tools.invoke("move_line_dual", {"targets": {"left": {"target_xyz": [-0.2, -0.1, 0.9]}}})
    finally:
        db.close()


def _make_stub_sim_backend(*, q_l_init=None, q_r_init=None, freeze_left_after_ticks: int | None = None, kin=None):
    commanded: list[dict[str, list[float]]] = []
    q_l = list(q_l_init or [0.0, -1.0, -1.2, 0.0, 0.0, 0.0])
    q_r = list(q_r_init or [0.0, -1.0, -1.2, 0.0, 0.0, 0.0])
    ticks_seen = [0]

    backend = object.__new__(SimRobodojoBackend)
    backend._action_seq = 0
    backend._cfg = RunConfig("play_stacking_toy", task_time_limit_ticks=None)
    robot_l = SimpleNamespace(arm_name="left_arm", arm_joint_indices=list(range(6)))
    robot_r = SimpleNamespace(arm_name="right_arm", arm_joint_indices=list(range(6)))
    backend._robots = {"left": robot_l, "right": robot_r}
    sim_inner = SimpleNamespace(current_time_step_index=0)
    rm = SimpleNamespace(process_name=lambda n: n)
    backend._env = SimpleNamespace(sim=SimpleNamespace(sim=sim_inner), robot_manager=rm, take_action_cnt=[0])

    def step_tick(cmd):
        commanded.append({k: list(v["position"]) for k, v in cmd.items()})
        sim_inner.current_time_step_index += 10
        backend._env.take_action_cnt[0] += 1
        ticks_seen[0] += 1
        if "left_arm" in cmd and (freeze_left_after_ticks is None or ticks_seen[0] <= freeze_left_after_ticks):
            for i in range(6):
                q_l[i] = float(cmd["left_arm"]["position"][i])
        if "right_arm" in cmd:
            for i in range(6):
                q_r[i] = float(cmd["right_arm"]["position"][i])

    def _pose_of(arm, q):
        if kin is not None:
            return kin.fk(arm, q)["pose_xyz_xyzw"]
        return [-0.25 if arm == "left" else 0.25, -0.1, 0.90, 0.0, 1.0, 0.0, 0.0]

    backend._step_control_tick = step_tick
    backend._peak_effort_nm = lambda arm: 2.0
    backend._maybe_video_frame = lambda *, force=False: None
    backend.read_proprio = lambda: {
        "end_effectors": {
            "left": {"pose_xyz_xyzw": _pose_of("left", q_l), "joints_rad": list(q_l), "finger_gap_m": 0.08, "finger_positions_m": [0.04, 0.04]},
            "right": {"pose_xyz_xyzw": _pose_of("right", q_r), "joints_rad": list(q_r), "finger_gap_m": 0.08, "finger_positions_m": [0.04, 0.04]},
        },
        "measurement_source": "simulator_link_pose_and_joint_encoders",
    }
    return backend, commanded, q_l, q_r


def test_real_backend_coupled_stop_latches_holds_and_short_move_stall_detection() -> None:
    # 1. Coupled stop on frozen left encoder: must send hold tick at latched_q (0 residual push) and label partner stopped_with_partner
    backend, commanded, q_l, q_r = _make_stub_sim_backend(freeze_left_after_ticks=0)
    wps_l = [[0.02 * i, -1.0, -1.2, 0.0, 0.0, 0.0] for i in range(15)]
    wps_r = [[-0.02 * i, -1.0, -1.2, 0.0, 0.0, 0.0] for i in range(15)]
    rcpt = backend.stream_multi_joint_paths({"left": wps_l, "right": wps_r}, stop_policy="coupled_stop")
    assert rcpt.stop_reason == "stalled"
    assert rcpt.per_arm["left"]["stop_reason"] == "stalled"
    assert rcpt.per_arm["right"]["stop_reason"] == "stopped_with_partner"
    # Final commanded position on BOTH arms must match actual measured q_l / q_r (hold target written!)
    assert commanded[-1]["left_arm"] == pytest.approx(q_l)
    assert commanded[-1]["right_arm"] == pytest.approx(q_r)

    # 2. Short-range frozen-arm motion (< 6 ticks) must still detect stall during settle rather than returning completed_trajectory
    backend_s, cmd_s, q_ls, q_rs = _make_stub_sim_backend(freeze_left_after_ticks=0)
    short_l = [[0.0, -1.0, -1.2, 0.0, 0.0, 0.0], [0.05, -1.0, -1.2, 0.0, 0.0, 0.0], [0.10, -1.0, -1.2, 0.0, 0.0, 0.0]]
    short_r = [[0.0, -1.0, -1.2, 0.0, 0.0, 0.0], [-0.05, -1.0, -1.2, 0.0, 0.0, 0.0], [-0.10, -1.0, -1.2, 0.0, 0.0, 0.0]]
    rc_short = backend_s.stream_multi_joint_paths({"left": short_l, "right": short_r}, stop_policy="coupled_stop")
    assert rc_short.stop_reason == "stalled"
    assert rc_short.per_arm["left"]["stop_reason"] == "stalled"
    assert rc_short.per_arm["right"]["stop_reason"] == "stopped_with_partner"
    assert cmd_s[-1]["left_arm"] == pytest.approx(q_ls)
    assert cmd_s[-1]["right_arm"] == pytest.approx(q_rs)


def test_real_backend_independent_latch_rescreens_remaining_path_when_yielding_arm_stalls() -> None:
    kin = RobotKinematics("b601")
    seed = [0.0, -1.0, -1.2, 0.0, 0.0, 0.0]
    q_down_x = [-0.5, 0.5, 0.5, 0.5]

    # Case A: left starts near center-left (-0.06, -0.15, 0.90) intending to yield outward to -0.28,
    # while right moves inward from +0.26 to +0.02 (which is ONLY safe if left yields out of the way!).
    # Freeze left after tick 0 -> right's remaining path MUST be blocked with inter_arm_guard!
    ql_near_center = kin.solve_ik("left", [-0.06, -0.15, 0.90], q_down_x, seed)["joints_rad"]
    qr_start = kin.solve_ik("right", [0.26, -0.15, 0.90], q_down_x, seed)["joints_rad"]
    pl_out = kin.plan_arm_line_only("left", ql_near_center, [-0.28, -0.15, 0.90], q_down_x)
    pr_in = kin.plan_arm_line_only("right", qr_start, [0.02, -0.15, 0.90], q_down_x)

    backend_a, _cmd_a, _ql_a, _qr_a = _make_stub_sim_backend(q_l_init=ql_near_center, q_r_init=qr_start, freeze_left_after_ticks=0, kin=kin)
    rc_a = backend_a.stream_multi_joint_paths(
        {"left": pl_out["waypoints_q"], "right": pr_in["waypoints_q"]},
        stop_policy="independent_latch", kinematics=kin, inter_arm_min_m=0.005,
    )
    assert rc_a.per_arm["left"]["stop_reason"] == "stalled"
    assert rc_a.per_arm["right"]["stop_reason"] == "inter_arm_guard"
    assert rc_a.per_arm["right"]["ticks_executed"] < len(pr_in["waypoints_q"]) - 1

    # Case B: left starts far away (-0.34, -0.15, 0.90) and stalls; right stays on its own side (+0.26 -> +0.16) -> right completes!
    ql_far = kin.solve_ik("left", [-0.34, -0.15, 0.90], q_down_x, seed)["joints_rad"]
    pr_safe = kin.plan_arm_line_only("right", qr_start, [0.16, -0.15, 0.90], q_down_x)
    pl_far = kin.plan_arm_line_only("left", ql_far, [-0.24, -0.15, 0.90], q_down_x)
    backend_b, _cmd_b, _ql_b, _qr_b = _make_stub_sim_backend(q_l_init=ql_far, q_r_init=qr_start, freeze_left_after_ticks=0, kin=kin)
    rc_b = backend_b.stream_multi_joint_paths(
        {"left": pl_far["waypoints_q"], "right": pr_safe["waypoints_q"]},
        stop_policy="independent_latch", kinematics=kin, inter_arm_min_m=0.005,
    )
    assert rc_b.per_arm["left"]["stop_reason"] == "stalled"
    assert rc_b.per_arm["right"]["stop_reason"] == "completed_trajectory"


def test_coupled_stop_planning_truncates_both_first_step_and_mid_path(test_workspace: Path) -> None:
    kin, backend, _cfg, _run_dir, db, tools = _make_tools(test_workspace, "coupled_plan_crop")
    try:
        seed = [0.0, -1.0, -1.2, 0.0, 0.0, 0.0]
        q_down_x = [-0.5, 0.5, 0.5, 0.5]
        # 1. First-step block on left (just at z=0.700 -> trying z=0.680 hits workspace_bounds on step 1!), valid move on right -> coupled_stop must execute 0 ticks for both
        ql_edge = kin.solve_ik("left", [-0.25, -0.10, 0.70], q_down_x, seed)["joints_rad"]
        qr_safe = kin.solve_ik("right", [0.25, -0.10, 0.95], q_down_x, seed)["joints_rad"]
        backend.joints["left"] = list(ql_edge)
        backend.joints["right"] = list(qr_safe)
        rc_zero = tools.invoke("move_line_dual", {
            "targets": {
                "left": {"target_xyz": [-0.25, -0.10, 0.68], "orientation_xyzw": q_down_x},
                "right": {"target_xyz": [0.25, -0.10, 0.88], "orientation_xyzw": q_down_x},
            },
            "stop_policy": "coupled_stop",
        }, round_idx=0)
        assert rc_zero["ticks_executed"] == 0
        assert rc_zero["per_arm"]["left"]["stop_reason"] == "workspace_bounds"
        assert rc_zero["per_arm"]["right"]["stop_reason"] == "stopped_with_partner"
        assert rc_zero["per_arm"]["right"]["planned_fraction"] == 0.0

        # Restore elevated pose & test mid-path (~50%) truncation via both ToolBox move_line_dual (26% IK cutoff) and sync_arrival crop
        tools.invoke("move_line_dual", {
            "targets": {
                "left": {"target_xyz": [-0.25, -0.10, 0.95], "orientation_xyzw": q_down_x},
                "right": {"target_xyz": [0.25, -0.10, 0.95], "orientation_xyzw": q_down_x},
            }
        }, round_idx=0)
        rc_mid = tools.invoke("move_line_dual", {
            "targets": {
                "left": {"target_xyz": [-0.25, -0.10, 2.50], "orientation_xyzw": q_down_x},
                "right": {"target_xyz": [0.25, -0.10, 0.80], "orientation_xyzw": q_down_x},
            },
            "stop_policy": "coupled_stop",
            "sync_arrival": True,
        }, round_idx=0)
        assert rc_mid["per_arm"]["left"]["stop_reason"] == "ik_infeasible"
        assert rc_mid["per_arm"]["right"]["stop_reason"] == "stopped_with_partner"
        assert rc_mid["per_arm"]["right"]["planned_fraction"] == pytest.approx(rc_mid["per_arm"]["left"]["planned_fraction"], abs=0.02)

        # 2. Explicit 50% sync_arrival crop check
        st1 = tools.invoke("robot_state", {})["end_effectors"]
        y_gap_before = st1["right"]["pose_xyz_xyzw"][0] - st1["left"]["pose_xyz_xyzw"][0]
        cur_ql = st1["left"]["joints_rad"]
        cur_qr = st1["right"]["joints_rad"]
        pl_ok = kin.plan_arm_line_only("left", cur_ql, [-0.25, -0.22, 0.95], q_down_x)
        n_full = len(pl_ok["waypoints_q"])
        half = max(2, n_full // 2)
        pl_partial = {**pl_ok, "waypoints_q": pl_ok["waypoints_q"][:half], "planned_fraction": round((half - 1) / (n_full - 1), 6), "stop_reason": "ik_infeasible", "feasible": False}
        pr_full = kin.plan_arm_line_only("right", cur_qr, [0.25, -0.22, 0.95], q_down_x)
        assert pr_full["stop_reason"] == "completed_trajectory"
        scr = kin.screen_synchronized_paths(
            {"left": pl_partial, "right": pr_full},
            {"left": cur_ql, "right": cur_qr},
            sync_arrival=True, stop_policy="coupled_stop",
        )
        assert scr["per_arm_stop_reason"]["left"] == "ik_infeasible"
        assert scr["per_arm_stop_reason"]["right"] == "stopped_with_partner"
        assert abs(scr["per_arm_planned_fraction"]["right"] - pl_partial["planned_fraction"]) < 0.05
        assert y_gap_before > 0.45
    finally:
        db.close()


def test_escape_guard_overlap_safety_and_cross_call_budget(test_workspace: Path) -> None:
    kin = RobotKinematics("b601")
    seed = [0.0, -1.0, -1.2, 0.0, 0.0, 0.0]
    q_down_x = [-0.5, 0.5, 0.5, 0.5]
    # Overlapping start: left=-0.06, right=+0.06 with open jaws (both links deeply overlapped; BVH could be flat -0.0001)
    ql = np.array(kin.solve_ik("left", [-0.06, -0.10, 0.90], q_down_x, seed)["joints_rad"])
    qr = np.array(kin.solve_ik("right", [0.06, -0.10, 0.90], q_down_x, seed)["joints_rad"])
    c0 = kin.clearance(kin.pack_arm_q(ql, 0.05), kin.pack_arm_q(qr, 0.05))
    assert c0["inter_arm_m"] < 0.0
    eg = kin._single_arm_self_clearance  # check _EscapeGuard directly with flat BVH=-0.0001 while sphere shrinks
    from zoetic.kinematics import _EscapeGuard
    g = _EscapeGuard(0.005, -0.0001, ql, start_mono=-0.010)
    ql_deeper = ql.copy()
    ql_deeper[0] += 0.03
    # Flat BVH reading -0.0001 while sphere mono_val worsened (-0.012 < -0.010) MUST be rejected!
    assert g.check(-0.0001, ql_deeper, mono_val=-0.012) is False
    # Equal sphere reading (-0.010) with non-zero motion MUST also be rejected!
    assert g.check(-0.0001, ql_deeper, mono_val=-0.010) is False
    # Strictly separating sphere reading (-0.007 > -0.010) succeeds
    assert g.check(-0.0001, ql_deeper, mono_val=-0.007) is True

    # Cross-call escape budget in ToolBox: starting inside <5 mm guard, two consecutive 0.10 rad escapes must cap at 0.16 rad total!
    _kin, backend, _cfg, _rd, db, tools = _make_tools(test_workspace, "escape_budget")
    try:
        ql_in = kin.solve_ik("left", [-0.075, -0.10, 0.90], q_down_x, seed)["joints_rad"]
        qr_in = kin.solve_ik("right", [0.075, -0.10, 0.82], q_down_x, seed)["joints_rad"]
        backend.joints["left"] = list(ql_in)
        backend.joints["right"] = list(qr_in)
        backend.fingers["left"] = [0.05, 0.05]
        backend.fingers["right"] = [0.05, 0.05]
        tools._enrich_proprio(backend.read_proprio())
        # First outward joint move ~0.12 rad -> allowed, leaves <0.05 rad budget remaining
        ql_step1 = list(ql_in)
        ql_step1[0] += 0.12
        r1 = tools.invoke("move_joints", {"arm": "left", "target_joints_rad": ql_step1}, round_idx=0)
        assert r1["stop_reason"] == "completed_trajectory"
        # Wait: ensure second move while STILL inside < 5 mm guard is capped at 0.16 cumulative!
        if tools._escape_budget_used["inter_arm"] > 0.0:
            ql_step2 = list(ql_step1)
            ql_step2[0] += 0.12
            r2 = tools.invoke("move_joints", {"arm": "left", "target_joints_rad": ql_step2}, round_idx=0)
            assert tools._escape_budget_used["inter_arm"] <= 0.16 + 1e-6
            assert r2["stop_reason"] in ("inter_arm_guard", "completed_trajectory")
    finally:
        db.close()


def test_gripper_opening_inter_arm_guard_and_precheck_parity(test_workspace: Path) -> None:
    kin, backend, _cfg, _rd, db, tools = _make_tools(test_workspace, "grip_guard_parity")
    try:
        seed = [0.0, -1.0, -1.2, 0.0, 0.0, 0.0]
        q_down_x = [-0.5, 0.5, 0.5, 0.5]
        # Pose where closed (+16.2 mm) is clear while open (-17.8 mm) collides!
        ql = kin.solve_ik("left", [-0.075, -0.10, 0.90], q_down_x, seed)["joints_rad"]
        qr = kin.solve_ik("right", [0.075, -0.10, 0.82], q_down_x, seed)["joints_rad"]
        backend.joints["left"] = list(ql)
        backend.joints["right"] = list(qr)
        backend.fingers["left"] = [0.0, 0.0]
        backend.fingers["right"] = [0.0, 0.0]

        backend.object_width_m = 0.0
        g_open = tools.invoke("gripper", {"targets_width_m": {"left": "open", "right": "open"}}, round_idx=0)
        assert g_open["stop_reason"] == "inter_arm_guard"
        assert g_open["closest_inter_arm_pair"] is not None
        # Closing must never be blocked
        g_close = tools.invoke("gripper", {"targets_width_m": {"left": "close", "right": "close"}}, round_idx=0)
        assert g_close["stop_reason"] == "completed_trajectory"

        # Pre-check vs execution parity when open_jaws is omitted (even with open jaws!)
        backend.joints["left"] = [-0.25, -0.10, 0.90] if False else seed
        backend.joints["right"] = seed
        backend.fingers["left"] = [0.05, 0.05]
        backend.fingers["right"] = [0.05, 0.05]
        st = tools.invoke("robot_state", {})["end_effectors"]
        targs = {
            "left": {"target_xyz": [st["left"]["pose_xyz_xyzw"][0] - 0.02, st["left"]["pose_xyz_xyzw"][1], st["left"]["pose_xyz_xyzw"][2] - 0.04], "orientation_xyzw": q_down_x},
            "right": {"target_xyz": [st["right"]["pose_xyz_xyzw"][0] + 0.02, st["right"]["pose_xyz_xyzw"][1], st["right"]["pose_xyz_xyzw"][2] - 0.04], "orientation_xyzw": q_down_x},
        }
        chk = tools.invoke("kinematics_check_dual", {"targets": targs})
        mv = tools.invoke("move_line_dual", {"targets": targs}, round_idx=0)
        assert chk["per_arm"]["left"]["planned_fraction"] == pytest.approx(mv["per_arm"]["left"]["planned_fraction"])
        assert chk["per_arm"]["left"]["jaw_flipped_180"] == mv["per_arm"]["left"]["jaw_flipped_180"] is False
    finally:
        db.close()


def test_viewer_subsegment_timeline_and_active_overlap_ratio() -> None:
    rcpts = [{
        "action_id": "act-0005",
        "tool": "run_sync",
        "arm": "both",
        "ticks_executed": 10,
        "physics_step_start": 100,
        "physics_step_end": 200,
        "per_arm": {
            "left": {"ticks_executed": 5},
            "right": {"ticks_executed": 3},
        },
    }]
    act = viewer.summarize_arm_activity(rcpts)
    assert act["left_motion_ticks"] == 5
    assert act["right_motion_ticks"] == 3
    assert act["dual_arm_motion_ticks"] == 3
    assert act["active_union_motion_ticks"] == 5
    assert act["active_dual_arm_overlap_ratio"] == pytest.approx(0.6)
    assert act["dual_arm_overlap_ratio"] == pytest.approx(0.3)
    assert [(s["ticks"], s["left_state"], s["right_state"]) for s in act["timeline"]] == [
        (3, "Moving", "Moving"),
        (2, "Moving", "Hold/Idle"),
        (5, "Settle/Hold", "Settle/Hold"),
    ]
    svg = viewer._render_arm_timeline_svg(act)
    assert "active_overlap=0.6000" in svg and "Settle/Hold" in svg
