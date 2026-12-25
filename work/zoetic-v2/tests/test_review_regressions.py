"""Independent review & P0-P2 closing regressions for Zoetic v2."""
from dataclasses import replace
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from zoetic.__main__ import main
import zoetic.admission as admission
from zoetic.benchmark import layout_digest, verify_recorded_suite
from zoetic.kinematics import RobotKinematics
import zoetic.native_runtime as native_runtime
from zoetic.prompts import DEPTH_TOOL_NAMES, build_system_prompt, spatial_guidance_block
from zoetic.protocol import PairwiseLockViolation, RunConfig, verify_pairwise_suite
from zoetic.sim_robodojo import FFMPEG_BIN, SimRobodojoBackend, VideoPipeManager, _ffmpeg_env
from zoetic.storage import RunDB, write_atomic, write_json_atomic
from zoetic.tools import ToolBox


def test_comparison_rejects_singletons_duplicates_and_guidance_confound(tmp_path):
    c = RunConfig("deposit_coin", layout_id=33, info_mode="spatial_open")
    for rows in ([c], [c, c], [c, replace(c, layout_id=34)], [c, replace(c, clean_mode=False, spatial_guidance="pointer")]):
        with pytest.raises(PairwiseLockViolation):
            verify_pairwise_suite(rows, vary_axis="clean_mode")
    other = replace(c, clean_mode=False)
    with pytest.raises(PairwiseLockViolation):
        verify_pairwise_suite([c, other], vary_axis="clean_mode", layout_hashes={("deposit_coin", 0, 33): "bad"})
    assert verify_pairwise_suite([c, other], vary_axis="clean_mode")["verified"]
    config = tmp_path / "config.json"
    config.write_text(json.dumps(c.as_dict()))
    assert main(["run", "--config-json", str(config), "--no-depth", "--dry-run"]) == 2


@pytest.mark.parametrize("deltas, expected", [([0.0, 0.0, 0.0], 0), ([0.0, 0.4], 10), ([0.0, 0.04] * 10, 10)])
def test_video_time_ignores_command_boundaries(deltas, expected):
    video = object.__new__(VideoPipeManager)
    video._motion_sim_s = 0.0
    video._frame_counts = {"head": 0}
    video._last_rgb = {}
    video._last_capture_s = {}
    video._time_ranges = {"head": []}
    video.fps = 25
    video._closed = False
    video._procs = {"head": SimpleNamespace(stdin=io.BytesIO())}
    source_sim_s = 3.376
    for dt in deltas:
        source_sim_s += dt
        video.push_frames({"head": np.zeros((2, 2, 3), dtype=np.uint8)}, dt_motion_s=dt, source_sim_s=source_sim_s)
    assert video._frame_counts["head"] == expected
    ranges = video._time_ranges["head"]
    assert sum(r["end_frame_exclusive"] - r["first_frame"] for r in ranges) == expected
    if expected:
        assert ranges[-1]["captured_sim_s"] == source_sim_s


def _make_valid_three_way_suite(tmp_path: Path):
    cell = {"task": "deposit_coin", "eval_seed": 0, "layout_id": 33, "replicate": 1}
    digest = layout_digest("deposit_coin", 0, 33)
    runs = []
    for group in ("a_atomic", "a_legacy_composite", "b_atomic"):
        path = tmp_path / f"formal-{group}"
        path.mkdir()
        runs.append({"arm": group, "replicate": 1, "run_dir": str(path)})
        if group == "b_atomic":
            db = sqlite3.connect(path / "run.db")
            db.execute("create table metadata(key text, value_json text)")
            db.execute("create table rounds(round_idx integer primary key)")
            db.execute("insert into rounds values (0)")
            qdir = tmp_path / "qualification-ok"
            qdir.mkdir()
            core = {"git_commit": "b" * 40, "dirty": False, "model": "gpt-6.2-astra",
                    "robot": "b601", "policy_kind": "codex_cli"}
            fp = {**core, "configuration": {"single_run_memory": True, "depth_enabled": True},
                  "fingerprint_sha256": hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()}
            proof = write_json_atomic(qdir / "qualification-proof.json", {
                "run_id": qdir.name, "passed": True, "fingerprint": fp})
            finish = {"run_id": path.name, "stop_reason": "model_declared_finished"}
            evaluation = {"original_reward": 0.0, "physical_verification_passed": False}
            write_json_atomic(path / "summary.json", {**finish, "rounds_executed": 1, "eval_readout": evaluation})
            write_json_atomic(path / "runtime/state.json", {**finish, "state": "finished"})
            values = dict(
                config=RunConfig("deposit_coin", layout_id=33).as_dict(),
                git_commit="b" * 40,
                layout_sha256=digest,
                run_id=path.name,
                source_clean=True,
                qualification={"run_id": qdir.name, "path": str(proof), "sha256": hashlib.sha256(proof.read_bytes()).hexdigest()},
                run_outcome={"stop_reason": "model_declared_finished", "rounds_executed": 1},
                eval_readout={"original_reward": 0.0, "physical_verification_passed": False},
            )
            db.executemany("insert into metadata values(?,?)", [(k, json.dumps(v)) for k, v in values.items()])
            db.commit()
            db.close()
        else:
            cfg = dict(
                task="deposit_coin", eval_seed=0, layout_id=33, skill_mode=group[2:],
                harness_commit={"dirty": False, "commit": "a" * 40}, model_backends="disabled",
                todos_run_memory_hindsight=False, privileged_scene_info=False, scene_truth_todos=False,
                policy_model="gpt-6.2-astra", robot="b601", physics_device="cpu", clean_prompts=True,
                depth_camera=True, single_run_memory_hindsight=True, table_plane_source="declared",
                policy_time_limit_s=3600, layout_sha256=digest,
                protocol_notes=False, tell_policy_time=False, policy_time_counts="model",
                reach_map_tool=False, thin_object_tools=False, grasp_journal=False,
            )
            request = dict(
                mode="formal", effort="high", speed="standard", max_model_calls=40,
                task_time_limit={"rule": "none"}, policy_time_counts="model",
            )
            trial_report = dict(
                passed=True, harness_checks_passed=True, model_calls=3, model_calls_started=3, termination="model_stopped",
                harness_commit=cfg["harness_commit"], fingerprint={"worker": "c" * 64},
                admission_waived=False, offline_evaluation={"original_reward": 0.0},
            )
            write_json_atomic(path / "qualification-binding.json", {"passed": True, "robot_design": "b601",
                "model": cfg["policy_model"], "fingerprint": trial_report["fingerprint"]})
            write_json_atomic(path / "model-attempts.json", {"rounds_started": [0, 1, 2],
                "model_calls_returned": 3, "model_calls_started": 3, "termination": "model_stopped",
                "round_without_reply": None, "run_error": False})
            write_json_atomic(path / "trial-status.json", {"state": "round_done", "round": 2, "model_calls": 3})
            write_json_atomic(path / "token-usage.json", [{}, {}, {}])
            write_json_atomic(path / "config.json", cfg)
            (path / "request.json").write_text(json.dumps(request))
            (path / "trial-report.json").write_text(json.dumps(trial_report))
    return {"cells": [cell], "runs": runs}, runs


def test_recorded_three_way_suite_reads_actual_settings_and_rejects_confounders_or_crashes(tmp_path):
    suite, runs = _make_valid_three_way_suite(tmp_path)
    assert verify_recorded_suite(suite)["verified"]
    for broken in (runs[:2], runs + [runs[1]]):
        with pytest.raises(PairwiseLockViolation):
            verify_recorded_suite({"cells": suite["cells"], "runs": broken})

    a_dir = Path(runs[0]["run_dir"])
    orig_cfg = json.loads((a_dir / "config.json").read_text())
    orig_rep = json.loads((a_dir / "trial-report.json").read_text())

    # Flip depth_camera -> caught as arm mismatch
    write_json_atomic(a_dir / "config.json", {**orig_cfg, "depth_camera": False})
    with pytest.raises(PairwiseLockViolation, match="depth"):
        verify_recorded_suite(suite)

    # Check all Route A auxiliary confounders
    for bad_flag in ("protocol_notes", "tell_policy_time", "reach_map_tool", "thin_object_tools", "grasp_journal", "waive_admission"):
        write_json_atomic(a_dir / "config.json", {**orig_cfg, bad_flag: True})
        with pytest.raises(PairwiseLockViolation, match=bad_flag):
            verify_recorded_suite(suite)
    write_json_atomic(a_dir / "config.json", {**orig_cfg, "policy_time_counts": "wall"})
    with pytest.raises(PairwiseLockViolation, match="policy_time_counts"):
        verify_recorded_suite(suite)
    write_json_atomic(a_dir / "config.json", orig_cfg)

    (a_dir / "admission-waiver.json").write_text("{}")
    with pytest.raises(PairwiseLockViolation, match="waive_admission"):
        verify_recorded_suite(suite)
    (a_dir / "admission-waiver.json").unlink()

    # Check Route A crashed / 0-round rejection
    for bad_rep in (
        {**orig_rep, "passed": False},
        {**orig_rep, "error": "Traceback..."},
        {**orig_rep, "model_calls": 0},
        {**orig_rep, "admission_waived": True},
    ):
        write_json_atomic(a_dir / "trial-report.json", bad_rep)
        with pytest.raises(PairwiseLockViolation, match="did not complete cleanly"):
            verify_recorded_suite(suite)
    write_json_atomic(a_dir / "trial-report.json", orig_rep)
    assert verify_recorded_suite(suite)["verified"]

    # Check Route B crashed / 0-round / missing qualification rejection
    b_dir = Path(runs[2]["run_dir"])
    for bad_outcome in (
        {"stop_reason": "policy_driver_failed", "rounds_executed": 1},
        {"stop_reason": "model_declared_finished", "rounds_executed": 0},
        {"stop_reason": "model_declared_finished", "rounds_executed": 2},
    ):
        with sqlite3.connect(b_dir / "run.db") as conn:
            conn.execute("update metadata set value_json=? where key='run_outcome'", (json.dumps(bad_outcome),))
        with pytest.raises(PairwiseLockViolation, match="did not complete cleanly"):
            verify_recorded_suite(suite)


@pytest.mark.parametrize("defect", ["missing_sha", "stale_path", "wrong_revision", "changed_hash", "missing_summary",
                                    "wrong_final_state", "a_round_count", "a_proof_binding"])
def test_archived_comparison_evidence(tmp_path, defect):
    suite, runs = _make_valid_three_way_suite(tmp_path)
    a_dir, b_dir = Path(runs[0]["run_dir"]), Path(runs[2]["run_dir"])
    with sqlite3.connect(b_dir / "run.db") as db:
        receipt = json.loads(db.execute("select value_json from metadata where key='qualification'").fetchone()[0])
        if defect == "missing_sha":
            del receipt["sha256"]
        elif defect == "stale_path":
            receipt["path"] = "/old/archive/qualification-ok/qualification-proof.json"
        elif defect == "changed_hash":
            receipt["sha256"] = "0" * 64
        elif defect == "wrong_revision":
            db.execute("update metadata set value_json=? where key='git_commit'", (json.dumps("d" * 40),))
        elif defect == "missing_summary":
            (b_dir / "summary.json").unlink()
        elif defect == "wrong_final_state":
            write_json_atomic(b_dir / "runtime/state.json", {"state": "failed"})
        elif defect == "a_round_count":
            write_json_atomic(a_dir / "token-usage.json", [{}, {}])
        elif defect == "a_proof_binding":
            p = a_dir / "qualification-binding.json"
            write_json_atomic(p, {**json.loads(p.read_bytes()), "fingerprint": {"worker": "0" * 64}})
        db.execute("update metadata set value_json=? where key='qualification'", (json.dumps(receipt),))
    if defect == "stale_path":
        assert verify_recorded_suite(suite)["verified"]
    else:
        with pytest.raises(PairwiseLockViolation):
            verify_recorded_suite(suite)


def test_p0_1_stream_joint_path_skips_start_q_and_runs_settle_ticks():
    commanded: list[list[float]] = []
    video_forces: list[bool] = []
    q_state = [0.0, -1.0, -1.2, 0.0, 0.0, 0.0]

    backend = object.__new__(SimRobodojoBackend)
    backend._action_seq = 0
    backend._cfg = RunConfig("stack_blocks", task_time_limit_ticks=None)
    robot = SimpleNamespace(arm_name="left_arm", arm_joint_indices=list(range(6)))
    backend._robots = {"left": robot}
    sim_inner = SimpleNamespace(current_time_step_index=0)
    rm = SimpleNamespace(process_name=lambda n: n)
    backend._env = SimpleNamespace(sim=SimpleNamespace(sim=sim_inner), robot_manager=rm, take_action_cnt=[0])

    def step_tick(cmd):
        tgt = list(cmd["left_arm"]["position"])
        commanded.append(tgt)
        sim_inner.current_time_step_index += 10
        backend._env.take_action_cnt[0] += 1
        # Simulate PD lag converging after 2 settle ticks
        for i in range(6):
            err = tgt[i] - q_state[i]
            q_state[i] = tgt[i] if abs(err) < 8e-4 else (q_state[i] + 0.65 * err)

    backend._step_control_tick = step_tick
    backend._peak_effort_nm = lambda arm: 3.2
    backend._maybe_video_frame = lambda *, force=False: video_forces.append(force)
    backend.read_proprio = lambda: {
        "end_effectors": {
            "left": {
                "pose_xyz_xyzw": [-0.25, 0.20, 0.90 + 0.1 * q_state[0], 0.0, 1.0, 0.0, 0.0],
                "joints_rad": list(q_state),
                "finger_gap_m": 0.08,
            }
        },
        "measurement_source": "simulator_link_pose_and_joint_encoders",
    }

    start_q = [0.0, -1.0, -1.2, 0.0, 0.0, 0.0]
    wp1 = [0.02, -1.0, -1.2, 0.0, 0.0, 0.0]
    wp2 = [0.04, -1.0, -1.2, 0.0, 0.0, 0.0]
    rcpt = backend.stream_joint_path(
        "left", [start_q, wp1, wp2],
        target_pose_xyz_xyzw=[-0.25, 0.20, 0.904, 0.0, 1.0, 0.0, 0.0],
        line_start_xyz=[-0.25, 0.20, 0.90],
        line_end_xyz=[-0.25, 0.20, 0.904],
    )
    # Tick 1 MUST command wp1 (NOT start_q!), followed by wp2 and settle ticks holding wp2
    assert commanded[0] == wp1
    assert commanded[1] == wp2
    assert len(commanded) > 2 and all(c == wp2 for c in commanded[2:])
    assert rcpt.ticks_executed == len(commanded)
    assert rcpt.physics_step_end - rcpt.physics_step_start == rcpt.ticks_executed * 10
    assert video_forces.count(False) == rcpt.ticks_executed
    assert rcpt.measurement_source == "simulator_link_pose_and_joint_encoders"
    assert rcpt.position_error_m is not None and rcpt.position_error_m <= 0.0005


def test_p0_1_move_line_eliminates_usd_vs_urdf_frame_jump_and_labels_pose_source(tmp_path):
    kin = RobotKinematics("b601")
    q_home = [0.0, -1.0, -1.2, 0.0, 0.0, 0.0]
    fk_home = kin.fk("left", q_home)["pose_xyz_xyzw"]
    # Emulate simulator USD link pose having a -0.117 mm X offset relative to URDF FK
    sim_pose = [fk_home[0] - 0.000117, fk_home[1], fk_home[2], *fk_home[3:]]
    streamed = []

    class _OffsetBackend:
        def __init__(self, include_sim_pose: bool):
            self.include_sim_pose = include_sim_pose
        def capabilities(self): return frozenset()
        def clock(self): return {"ticks": 0, "sim_seconds": 0.0, "physics_step": 0}
        def budget(self): return {"ticks_used": 0, "ticks_allowed": 400}
        def read_proprio(self):
            ee = {"joints_rad": list(q_home), "finger_positions_m": [0.04, 0.04], "finger_gap_m": 0.08}
            if self.include_sim_pose:
                ee["pose_xyz_xyzw"] = list(sim_pose)
            return {"end_effectors": {"left": dict(ee), "right": dict(ee)}}
        def stream_joint_path(self, arm, waypoints_q, **kw):
            streamed.append((arm, [list(w) for w in waypoints_q], kw.get("target_pose_xyz_xyzw")))
            from zoetic.protocol import ActionReceipt
            return ActionReceipt("a1", "stream_joint_path", arm, "completed_trajectory", "cartesian_line",
                                 len(waypoints_q) - 1, 0.04, 0, 10, measurement_source="simulator_link_pose_and_joint_encoders")

    db = RunDB(tmp_path / "p01.db")
    try:
        cfg = RunConfig("stack_blocks").validated()
        tb_sim = ToolBox(cfg, tmp_path / "sim", db, _OffsetBackend(True), kin)
        st_sim = tb_sim.invoke("robot_state", {})
        assert st_sim["measurement_source"] == "simulator_link_pose_and_joint_encoders"

        # Pure +10 mm Z move from sim_pose must match pure +10 mm Z move in FK frame (zero 0.3 mrad jump!)
        tb_sim.invoke("move_line", {"arm": "left", "target_xyz": [sim_pose[0], sim_pose[1], sim_pose[2] + 0.01]}, round_idx=0)
        _, wps, tgt_pose = streamed[-1]
        ref_wps = kin.plan_line("left", q_home, q_home, [fk_home[0], fk_home[1], fk_home[2] + 0.01], fk_home[3:])["waypoints_q"]
        assert len(wps) >= 2 and np.allclose(wps, ref_wps, atol=1e-12)
        assert max(abs(w[0] - q_home[0]) for w in wps) < 1e-5
        assert tgt_pose[:3] == pytest.approx([sim_pose[0], sim_pose[1], sim_pose[2] + 0.01])

        tb_fk = ToolBox(cfg, tmp_path / "fk", db, _OffsetBackend(False), kin)
        st_fk = tb_fk.invoke("robot_state", {})
        assert st_fk["measurement_source"] == "robot_joint_encoders_and_urdf_fk"
    finally:
        db.close()


def test_p1_4_latest_json_leading_slash_prompts_depth_tool_and_experience_mount(tmp_path):
    assert DEPTH_TOOL_NAMES == ("depth_query",)
    cfg_g = RunConfig("stack_blocks", depth_enabled=True, spatial_guidance="first").validated()
    blk = spatial_guidance_block(cfg_g, offered_tool_names=("observe", "depth_query", "project_camera"))
    assert blk is not None and "`depth_query`" in blk and "mark_point" not in blk

    sys_p = build_system_prompt(cfg_g, "Stack the blocks.", offered_tool_names=("observe", "depth_query"))
    assert "Observation pointer `/public/observations/latest.json` gives `obs_id` and `packet_path`" in sys_p

    exp_dir = tmp_path / "exp_cards"
    exp_dir.mkdir()
    write_atomic(exp_dir / "robot_card.md", "joint limit lesson")

    kin = RobotKinematics("b601")

    class _CamBackend:
        def capabilities(self): return frozenset({"depth_camera"})
        def clock(self): return {"ticks": 0, "sim_seconds": 0.0, "physics_step": 0}
        def budget(self): return {"ticks_used": 0, "ticks_allowed": None}
        def read_proprio(self): return {}
        def capture_rgbd(self, *, include_depth=True):
            return {"cameras": {"head": {"rgb": np.zeros((480, 640, 3), dtype=np.uint8), "intrinsic_3x3": np.eye(3), "cam2world_4x4": np.eye(4)}}}

    run_dir = tmp_path / "run_p14"
    db = RunDB(run_dir / "run.db")
    try:
        cfg = RunConfig("stack_blocks", experience_cards_dir=str(exp_dir)).validated()
        tb = ToolBox(cfg, run_dir, db, _CamBackend(), kin)
        tb.ensure_fresh_observation()
        latest = json.loads((run_dir / "public/observations/latest.json").read_text())
        assert latest["packet_path"] == "/public/observations/obs-0001/packet.json"
        assert latest["obs_dir"] == "/public/observations/obs-0001"

        fin = tb.invoke("finish_episode", {"summary": "done", "claimed_success": True}, round_idx=0)
        assert fin["path"] == "/public/control/policy-finish.json"

        py_res = tb.invoke(
            "run_python",
            {
                "code": (
                    "import json\nfrom pathlib import Path\n"
                    "lat = json.loads(Path('/public/observations/latest.json').read_text())\n"
                    "pkt = json.loads(Path(lat['packet_path']).read_text())\n"
                    "card = Path('/experience/robot_card.md').read_text()\n"
                    "ro_ok = False\n"
                    "try:\n    Path('/experience/hack.txt').write_text('x')\nexcept OSError:\n    ro_ok = True\n"
                    "RESULT = {'obs_id': pkt['obs_id'], 'card': card, 'ro_ok': ro_ok}\n"
                )
            },
            round_idx=0,
        )
        assert py_res["ok"] is True, py_res
        assert py_res["result"] == {"obs_id": "obs-0001", "card": "joint limit lesson", "ro_ok": True}
    finally:
        db.close()


def test_p2_6_native_runtime_libraries_main_non_execve_and_zero_tick_mp4(tmp_path, monkeypatch):
    assert native_runtime.LIBRARIES == ("libGLU.so.1", "libicudata.so.74", "libicuuc.so.74", "libxml2.so.2")
    native_runtime.check_libraries()

    exec_called = []
    monkeypatch.setattr(os, "execve", lambda *a, **kw: exec_called.append((a, kw)))
    monkeypatch.setattr("zoetic.__main__.execute_run", lambda cfg, base_data_root=None: {"stop_reason": "settle_check_complete"})
    rc = main(["run", "--task", "deposit_coin", "--mode", "settle_check"])
    assert rc == 0 and exec_called == []

    # Verify _ffmpeg_env strips claude-work/runtime/lib-noble and 0-tick run writes valid 1-frame MP4
    monkeypatch.setenv("LD_LIBRARY_PATH", f"{native_runtime.LIBRARY_DIR}:/usr/lib")
    fenv = _ffmpeg_env()
    assert "lib-noble" not in fenv.get("LD_LIBRARY_PATH", "")
    if Path(FFMPEG_BIN).is_file():
        ver = subprocess.run([FFMPEG_BIN, "-version"], env=fenv, capture_output=True, text=True, check=False)
        assert ver.returncode == 0
        vdir = tmp_path / "videos_0tick"
        vp = VideoPipeManager(vdir, {"head": (64, 48)}, fps=25, crf=18)
        still = np.full((48, 64, 3), 128, dtype=np.uint8)
        vp.cache_still_frames({"head": still}, source_sim_s=3.376)
        meta = vp.close()
        assert meta["head"]["frames"] == 1
        assert json.loads((vdir/"video-time-map.json").read_text())["ranges"]["head"][0]["captured_sim_s"] == 3.376
        assert meta["head"]["size_bytes"] > 0
        probe = subprocess.run(
            [FFMPEG_BIN, "-v", "error", "-i", meta["head"]["path"], "-f", "null", "-"],
            env=fenv, capture_output=True, text=True, check=False,
        )
        assert probe.returncode == 0


def test_p2_7_admission_fingerprint_and_treatment_arm_qualification(tmp_path, monkeypatch):
    base_cfg = RunConfig("deposit_coin", mode="qualification", robot="b601", model="gpt-6.2-astra").validated()
    fp = admission.fingerprint(base_cfg)
    assert set(native_runtime.LIBRARIES).issubset(set(fp["lib_noble"].keys()))
    assert "b601_flat_v1_usdc" in fp and "dirty" in fp and len(fp["fingerprint_sha256"]) == 64
    assert fp["codex_binary_sha256"] == fp["cli"]

    # Mock clean git status so we can test treatment-arm acceptance vs invariant rejection deterministically
    real_fp = admission.fingerprint

    def clean_fp(c: RunConfig):
        raw = real_fp(c)
        raw["dirty"] = False
        core = {k: v for k, v in raw.items() if k not in ("fingerprint_sha256", "configuration")}
        import hashlib as _hl
        raw["fingerprint_sha256"] = _hl.sha256(json.dumps(core, sort_keys=True).encode("utf-8")).hexdigest()
        return raw

    monkeypatch.setattr(admission, "DATA_MOUNT", tmp_path)
    monkeypatch.setattr(admission, "fingerprint", clean_fp)

    qdir = tmp_path / "qualification-proof-01"
    qdir.mkdir()
    proof_fp = clean_fp(base_cfg)
    proof = {"run_id": qdir.name, "passed": True, "fingerprint": proof_fp}
    proof_file = qdir / "qualification-proof.json"
    proof_file.write_text(json.dumps(proof))
    with sqlite3.connect(qdir / "run.db") as conn:
        conn.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY, value_json TEXT)")
        conn.execute("CREATE TABLE model_requests(seq INTEGER PRIMARY KEY, round_idx INTEGER, http_status INTEGER)")
        conn.execute("INSERT INTO metadata VALUES ('qualification', ?)", (json.dumps(proof),))
        conn.execute("INSERT INTO model_requests VALUES (1, 0, 200), (2, 1, 200)")

    # Toggling experimental treatment switches MUST be accepted by the same qualification proof!
    treatment_cfg = RunConfig(
        "stack_blocks",
        mode="formal",
        robot="b601",
        model="gpt-6.2-astra",
        info_mode="spatial_open",
        clean_mode=False,
        depth_enabled=False,
        spatial_guidance="pointer",
        single_run_memory=False,
        admission_mode="strict",
        qualification_proof=str(proof_file),
    ).validated()
    res = admission.require_qualification(treatment_cfg)
    assert res["run_id"] == qdir.name
    assert res["qualified_configuration"]["info_mode"] == "sensor_only"
    assert res["effective_configuration"]["info_mode"] == "spatial_open"
    cards = tmp_path / "cards"
    cards.mkdir()
    write_atomic(cards / "note.txt", "example")
    with pytest.raises(ValueError, match="experience mount"):
        admission.require_qualification(replace(treatment_cfg, experience_cards_dir=str(cards)))

    # Strict mode rejects mismatched robot or model or dirty tree
    with pytest.raises(ValueError, match="fingerprint"):
        admission.require_qualification(replace(treatment_cfg, robot="arx_x5"))
    with pytest.raises(ValueError, match="fingerprint"):
        admission.require_qualification(replace(treatment_cfg, model="gpt-6.1-terra"))

    # Boundary mode reuses the same boundary proof across robots, models, and dirty non-boundary edits
    b_res = admission.require_qualification(replace(treatment_cfg, admission_mode="boundary", robot="arx_x5", model="gpt-6.1-terra"))
    assert b_res["status"] == "boundary_verified" and b_res["advisory"]["robot_matched"] is False

    # Dirty working tree MUST be rejected in strict mode, allowed in open/boundary modes
    monkeypatch.setattr(admission, "fingerprint", lambda c: {**clean_fp(c), "dirty": True})
    with pytest.raises(ValueError, match="fingerprint"):
        admission.require_qualification(treatment_cfg)
    assert admission.require_qualification(replace(treatment_cfg, admission_mode="open", robot="arx_x5"))["status"] == "advisory_attached"
    assert admission.require_qualification(replace(treatment_cfg, admission_mode="boundary", robot="arx_x5"))["status"] == "boundary_verified"
