"""M10/M11 deployment-shaped task, release, push_T, 22-task telemetry, and EvalReadout regressions."""
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zoetic.evaluator import FourWayEvaluator, check_mesh_penetration
from zoetic.prompts import REPORT_FIELDS
from zoetic.protocol import RunConfig
from zoetic.runner import _run_model_loop
from zoetic.storage import RunDB
from zoetic.task_physics import (
    ARMS,
    BLOCKS,
    HOLD,
    TaskContacts,
    check_startup_contacts,
    discover_task_actors,
    startup_contact_fixture,
    task_evidence,
)
from zoetic.tools import ToolBox


def test_stack_release_carry_withdraw_drop_and_evidence_gaps():
    collector = TaskContacts("stack_blocks", {}, {})
    columns = ["step_idx", "action_phase", "left_gripper", "right_gripper"]
    columns += [f"{name}__{c}" for name in BLOCKS for c in "xyz"]
    columns += [f"{arm}_tcp_{c}" for arm in ARMS for c in "xyz"] + collector.columns
    idx = {c: i for i, c in enumerate(columns)}
    rows = np.zeros((800, len(columns)), dtype=float)
    rows[:, idx["step_idx"]] = np.arange(800)
    rows[500:, idx["action_phase"]] = 1
    rows[:, idx["right_gripper"]] = 1
    rows[:520, idx["left_gripper"]] = 1
    rows[560:, idx["left_gripper"]] = 1
    for i, name in enumerate(BLOCKS):
        rows[:, idx[f"{name}__z"]] = 0.82 + 0.04 * i
    rows[:550, idx["block_2__x"]] = -0.050
    rows[520:555, idx["left:block_2:finger_impulse_Ns"]] = 0.003
    rows[:, idx["left_tcp_z"]] = 0.9
    rows[570:, idx["left_tcp_z"]] = 0.93
    for a, b in (("table", "block_0"), ("block_0", "block_1"), ("block_1", "block_2")):
        rows[600:, idx[f"{a}:{b}:impulse_z_Ns"]] = 0.001
    mesh = {"pairs": [{"objects": list(pair), "triangle_surface_distance_mm": 0.1}
                      for pair in zip(BLOCKS, BLOCKS[1:])]}

    def result(data, task_name="stack_blocks"):
        return task_evidence(task_name, data, columns, {}, mesh)

    report = result(rows)
    assert json.loads(json.dumps(report))["passed"] is True
    assert report["release_step"] == 555 and report["withdrawal_step"] == 570
    assert report["action_sample_count"] == 300 and report["support_ratio"] == 1
    assert result(rows, "stack_blocks_by_language")["passed"] is True
    assert result(rows, "stack_blocks_random")["passed"] is True

    # Wrong bottom-to-top order fails stack_blocks_by_language while passing unordered stack_blocks
    swapped = rows.copy()
    swapped[:, idx["block_0__z"]] = 0.86
    swapped[:, idx["block_1__z"]] = 0.82
    swapped[600:, idx["table:block_0:impulse_z_Ns"]] = 0.0
    swapped[600:, idx["table:block_1:impulse_z_Ns"]] = 0.001
    swapped[600:, idx["block_0:block_1:impulse_z_Ns"]] = -0.001
    swapped[600:, idx["block_1:block_2:impulse_z_Ns"]] = 0.0
    swapped[600:, idx["block_0:block_2:impulse_z_Ns"]] = 0.001
    mesh_swapped = {"pairs": [{"objects": ["block_0", "block_1"], "triangle_surface_distance_mm": 0.1},
                              {"objects": ["block_0", "block_2"], "triangle_surface_distance_mm": 0.1}]}
    assert task_evidence("stack_blocks", swapped, columns, {}, mesh_swapped)["passed"] is True
    assert task_evidence("stack_blocks_by_language", swapped, columns, {}, mesh_swapped)["passed"] is False

    missing_native = rows.copy()
    missing_native[:, [idx[k] for k in collector.columns]] = np.nan
    missing_report = result(missing_native)
    assert all(missing_report[k] is None for k in (
        "release", "withdrawal", "unassisted_final_window", "support", "support_ratio", "passed"))
    collector.subscription = True
    collector.error = "nonfinite impulse at previous step"
    assert all(np.isnan(collector.values()))
    collector.reset()
    assert np.isfinite(collector.values()[idx["left:block_2:finger_impulse_Ns"] - idx[collector.columns[0]]])

    drop = rows.copy()
    drop[785:, idx["block_2__z"]] -= 0.006
    assert result(drop)["passed"] is False
    suspended = rows.copy()
    suspended[:, idx["block_1:block_2:impulse_z_Ns"]] = 0
    assert result(suspended)["passed"] is None
    held = rows.copy()
    held[:, idx["right:block_2:finger_impulse_Ns"]] = 0.2
    assert result(held)["passed"] is False
    arm_propped = rows.copy()
    arm_propped[:, idx["left:block_2:arm_impulse_Ns"]] = 0.05
    assert result(arm_propped)["passed"] is False
    closed = rows.copy()
    closed[:, idx["left_gripper"]] = 0
    assert result(closed)["release"] is None
    assert result(np.delete(rows, 558, axis=0))["release"] is None
    assert result(rows[:575])["position_stable"] is None


def cell_surface(x, y, z, omit=()):
    axes = [x, y, z]
    points = []
    faces = []
    indices = {}
    cells = set(product(*(range(len(axis) - 1) for axis in axes))) - set(omit)
    for cell in sorted(cells):
        for axis, sign in product(range(3), (-1, 1)):
            other = list(cell)
            other[axis] += sign
            if tuple(other) in cells:
                continue
            corners = []
            for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
                p = list(cell)
                p[axis] += int(sign > 0)
                p[(axis + 1) % 3] += u
                p[(axis + 2) % 3] += v
                vertex = tuple(axes[d][p[d]] for d in range(3))
                if vertex not in indices:
                    indices[vertex] = len(points)
                    points.append(vertex)
                corners.append(indices[vertex])
            if sign < 0:
                corners.reverse()
            a, b, c, d = corners
            faces.extend([[a, b, c], [a, c, d]])
    return {"vertices": points, "faces": faces, "scale_to_mm": 1.0}


@pytest.mark.parametrize("width", [20, 30])
def test_functional_slot_remains_open(width):
    axis = [-50, -width / 2, width / 2, 50]
    block = cell_surface(axis, axis, [0, 50, 100], omit=[(1, 1, 1)])
    probe = cell_surface([-4, 4], [-4, 4], [-4, 4])
    for z, expected_depth, expected_gap in [(80, 0, width / 2 - 4), (48, 6, 0), (120, 0, None)]:
        measured = check_mesh_penetration({"body": block, "probe": {**probe, "position_m": [0.0, 0.0, z / 1000]}})
        assert measured["geometry"]["body"] == "visible_triangles"
        assert measured["max_penetration_mm"] == pytest.approx(expected_depth, abs=0.001)
        assert measured["passed"] is (expected_depth == 0)
        if expected_gap is not None:
            assert measured["pairs"][0]["triangle_surface_distance_mm"] == pytest.approx(expected_gap, abs=0.001)


def test_known_startup_load_requires_real_impulse_both_channels_and_source_clock():
    assert startup_contact_fixture("stack_blocks", 0, 21, "b601", "cpu")
    assert not startup_contact_fixture("deposit_coin", 0, 33, "b601", "cpu")
    cols = ["step_idx", "action_phase", "direct_buffer_available", "contact_source_step_min",
            "contact_source_step_max", "callback_contact_delivery_step_min"]
    for name in BLOCKS:
        cols.extend([f"table:{name}:impulse_z_Ns", f"callback_table:{name}:impulse_z_Ns"])
    rows = np.zeros((500, len(cols)), dtype=float)
    rows[:, 0] = np.arange(345, 845)
    rows[:, 2] = 1.0
    rows[:, 3:6] = rows[:, 0, None]
    assert check_startup_contacts(rows, cols)["ok"] is False
    rows[10, 6:] = 0.01
    assert check_startup_contacts(rows, cols)["ok"] is True
    rows[10, 7] = 0.0
    assert check_startup_contacts(rows, cols)["ok"] is False
    rows[10, 7] = 0.01
    rows[10, 3] = np.nan
    assert check_startup_contacts(rows, cols)["ok"] is False
    rows[10, 3] = rows[10, 0]
    rows[:, 1] = 1.0
    assert check_startup_contacts(rows, cols)["ok"] is False


def test_discovery_cap_and_robot_contact_telemetry_on_synthetic_organize_table():
    records = {
        "camera_stand": {"label": "camera_stand", "prim_path": "/World/envs/env_0/geom/cam", "physics": {"type": "geometry"}},
        "_clutter_0": {"label": "_clutter_0", "prim_path": "/World/envs/env_0/rigid/c0", "physics": {"type": "rigid"}},
        "robot_proxy": {"label": "robot_proxy", "prim_path": "/World/envs/env_0/robot0/base_link", "physics": {"type": "articulation"}},
        "btn_0": {"label": "btn_0", "prim_path": "/World/envs/env_0/art/btn_0", "physics": {"type": "articulation"}},
    }
    for i in range(18):
        records[f"obj_{i:02d}"] = {
            "label": f"obj_{i:02d}",
            "prim_path": f"/World/envs/env_0/rigid/obj_{i:02d}",
            "physics": {"type": "rigid"},
        }
    targets, dyn_targets, paths = discover_task_actors("organize_table", records)
    assert len(targets) == 16
    assert targets[0] == "btn_0" and "camera_stand" not in targets and "_clutter_0" not in targets
    assert dyn_targets == targets
    assert set(paths) == set(targets)

    arm_paths = {"left": "/World/envs/env_0/robot0", "right": "/World/envs/env_0/robot1"}
    tc = TaskContacts("organize_table", paths, arm_paths, targets=targets, dynamic_targets=dyn_targets)
    tc.subscription = True
    assert "table:btn_0:impulse_z_Ns" in tc.columns
    assert "left:btn_0:finger_impulse_Ns" in tc.columns
    assert "right:obj_00:arm_impulse_Ns" in tc.columns

    class _Pt:
        def __init__(self, imp, sep=-0.0001):
            self.impulse = imp
            self.separation = sep

    class _Hdr:
        contact_data_offset = 0
        num_contact_data = 1

    # Table upward impulse on obj_00 (actor0=table, actor1=obj_00 -> negative of actor0 impulse -> +0.02)
    tc.collect(_Hdr(), [_Pt([0.0, 0.0, -0.02])], ("/World/envs/env_0/Table/top", paths["obj_00"]), 10, source_step=10)
    # ARX X5 finger link7 on left arm touching btn_0
    tc.collect(_Hdr(), [_Pt([0.03, 0.0, 0.0])], ("/World/envs/env_0/robot0/link7", paths["btn_0"] + "/top"), 10, source_step=10)
    # Non-finger wrist link6 on right arm pushing obj_00
    tc.collect(_Hdr(), [_Pt([0.0, 0.04, 0.0])], (paths["obj_00"], "/World/envs/env_0/robot1/link6"), 10, source_step=10)
    vals = dict(zip(tc.columns, tc.values()))
    assert vals["table:obj_00:impulse_z_Ns"] == pytest.approx(0.02)
    assert vals["left:btn_0:finger_impulse_Ns"] == pytest.approx(0.03)
    assert vals["right:obj_00:arm_impulse_Ns"] == pytest.approx(0.04)


def test_sweep_keeps_tool_pairs_horizontal_impulses_and_legacy_aggregate():
    from types import SimpleNamespace

    names = ["broom", "broom_shovel", "cube_0", "cube_1"]
    paths = {name: f"/World/envs/env_0/rigid/{name}" for name in names}
    contacts = TaskContacts("sweep_blocks", paths, {}, targets=names, dynamic_targets=names)
    contacts.subscription = True
    header = SimpleNamespace(contact_data_offset=0, num_contact_data=1)
    point = SimpleNamespace(impulse=[0.03, -0.04, 0], separation=-0.0002)
    # The impulse in the raw report acts on actor zero. Reversing the actor
    # order must retain the sign in the named broom-to-cube channel.
    contacts.collect(header, [point], (paths["cube_0"], paths["broom"]), 20, source_step=19)
    point = SimpleNamespace(impulse=[-0.03, 0.04, 0], separation=-0.0001)
    contacts.collect(header, [point], (paths["broom"], paths["cube_0"]), 20, source_step=19)
    values = dict(zip(contacts.columns, contacts.values(), strict=True))
    assert values["broom:cube_0:impulse_x_Ns"] == pytest.approx(0.06)
    assert values["broom:cube_0:impulse_y_Ns"] == pytest.approx(-0.08)
    assert values["broom:cube_0:impulse_z_Ns"] == 0
    assert values["broom:cube_0:min_proxy_distance_m"] == pytest.approx(-0.0002)
    assert values["cube_0:other_contact_Ns"] == pytest.approx(0.10)
    for pair in ["broom:cube_1", "broom_shovel:cube_0", "broom:broom_shovel", "table:broom_shovel"]:
        assert values[f"{pair}:impulse_x_Ns"] == 0


def _build_push_t_fixture(*, total_post_steps: int = 240, push_until: int = 90):
    paths = {"t": "/World/envs/env_0/rigid/t", "target_t": "/World/envs/env_0/geom/target_t"}
    arm_paths = {"left": "/World/envs/env_0/robot0", "right": "/World/envs/env_0/robot1"}
    tc = TaskContacts("push_T", paths, arm_paths, targets=("t", "target_t"), dynamic_targets=("t",))
    cols = ["step_idx", "action_phase", "left_gripper", "right_gripper"]
    for lbl in ("t", "target_t"):
        cols += [f"{lbl}__{k}" for k in "xyz"]
    for lbl in ("t", "target_t"):
        cols += [f"{lbl}__q{k}" for k in "wxyz"]
    cols += [f"{arm}_tcp_{k}" for arm in ARMS for k in "xyz"] + tc.columns
    idx = {c: i for i, c in enumerate(cols)}
    rows = np.zeros((total_post_steps, len(cols)), dtype=float)
    rows[:, idx["step_idx"]] = np.arange(500, 500 + total_post_steps)
    rows[:, idx["action_phase"]] = 1.0
    # Target pad at (-0.08, -0.24, 0.765), rotated ~42 deg around Z: qw=0.933122, qz=-0.359560
    rows[:, idx["target_t__x"]] = -0.080
    rows[:, idx["target_t__y"]] = -0.240
    rows[:, idx["target_t__z"]] = 0.765
    rows[:, idx["target_t__qw"]] = 0.933122
    rows[:, idx["target_t__qz"]] = -0.359560

    # T-block pushed into alignment by step `push_until`, then resting flat at z=0.7725
    rows[:, idx["t__x"]] = -0.078  # 2.0 mm XY offset (< 7 mm)
    rows[:, idx["t__y"]] = -0.241
    rows[:, idx["t__z"]] = 0.7725
    rows[:push_until, idx["t__x"]] = np.linspace(-0.20, -0.078, push_until)
    rows[:, idx["t__qw"]] = 0.933122
    rows[:, idx["t__qz"]] = -0.359560

    # Left arm pushes with closed gripper (gripper=0.0 throughout!) using wrist/fingers, then withdraws +6 cm in Z
    rows[:, idx["right_tcp_x"]] = 0.25
    rows[:, idx["right_tcp_y"]] = 0.15
    rows[:, idx["right_tcp_z"]] = 0.90
    rows[:, idx["left_tcp_x"]] = -0.078
    rows[:, idx["left_tcp_y"]] = -0.241
    rows[:push_until, idx["left_tcp_z"]] = 0.780
    rows[push_until:, idx["left_tcp_z"]] = 0.850
    rows[:push_until, idx["left:t:arm_impulse_Ns"]] = 0.004
    rows[:, idx["table:t:impulse_z_Ns"]] = 0.0137
    return rows, cols, idx


def test_push_t_three_valued_physical_verifier():
    rows, cols, idx = _build_push_t_fixture(total_post_steps=240, push_until=90)
    ok = task_evidence("push_T", rows, cols, {}, {})
    assert ok["passed"] is True
    assert ok["support_ratio"] == pytest.approx(1.0)
    assert ok["final_window_samples"] == HOLD

    contacts = [f"{arm}:t:{kind}_impulse_Ns" for arm in ("left", "right") for kind in ("finger", "arm")]
    contacts.append("t:other_contact_Ns")
    for missing in [[c] for c in contacts] + [contacts[1:]]:
        kept = [col for col in cols if col not in missing]
        partial = task_evidence("push_T", rows[:, [idx[col] for col in kept]], kept, {}, {})
        assert partial["passed"] is None and partial["withdrawal"] is None
        assert partial["release"] is None and partial["unassisted_final_window"] is None
        assert set(partial["missing_contact_columns"]) == set(missing)

    # Also passes when available post-contact retract window is 60 samples (< HOLD=125, >= 25)
    rows_short, cols_s, _ = _build_push_t_fixture(total_post_steps=150, push_until=90)
    ok_short = task_evidence("push_T", rows_short, cols_s, {}, {})
    assert ok_short["passed"] is True
    assert ok_short["final_window_samples"] == 60

    # Misaligned XY (12 mm > 7 mm) -> False
    bad_xy = rows.copy()
    bad_xy[:, idx["t__x"]] = -0.065
    assert task_evidence("push_T", bad_xy, cols, {}, {})["passed"] is False

    # Misaligned rotation (~20 deg > 7 deg) -> False
    bad_rot = rows.copy()
    bad_rot[:, idx["t__qw"]] = 0.996195
    bad_rot[:, idx["t__qz"]] = -0.087156
    assert task_evidence("push_T", bad_rot, cols, {}, {})["passed"] is False

    # Gripper not withdrawn -> False
    no_withdraw = rows.copy()
    no_withdraw[90:, idx["left_tcp_z"]] = 0.782
    res_nw = task_evidence("push_T", no_withdraw, cols, {}, {})
    assert res_nw["withdrawal"] is False and res_nw["passed"] is False

    # Still in robot contact at end -> False
    still_touching = rows.copy()
    still_touching[-5:, idx["left:t:finger_impulse_Ns"]] = 0.002
    assert task_evidence("push_T", still_touching, cols, {}, {})["passed"] is False

    # Sliding > 2.0 mm in final window -> False
    sliding = rows.copy()
    sliding[-10:, idx["t__y"]] += 0.0035
    res_slide = task_evidence("push_T", sliding, cols, {}, {})
    assert res_slide["position_stable"] is False and res_slide["passed"] is False

    # Missing upward table impulse -> None (honest 3-valued unknown)
    no_table = rows.copy()
    no_table[:, idx["table:t:impulse_z_Ns"]] = 0.0
    assert task_evidence("push_T", no_table, cols, {}, {})["passed"] is None


def test_evaluator_static_prop_scoping_and_eval_readout_wiring(tmp_path):
    box_a = cell_surface([-20, 20], [-20, 20], [-20, 20])
    box_b = cell_surface([-20, 20], [-20, 20], [-20, 20])
    # Authored static fixture overlap (camera_stand <-> wall penetrate by 10 mm), while movable mug is clear
    meshes_general = {
        "camera_stand": {**box_a, "scale_to_mm": 1.0, "position_m": [0.0, 0.0, 0.80], "physics_type": "geometry"},
        "wall_trim": {**box_b, "scale_to_mm": 1.0, "position_m": [0.030, 0.0, 0.80], "physics_type": "geometry"},
        "mug": {**box_a, "scale_to_mm": 1.0, "position_m": [0.20, 0.0, 0.80], "physics_type": "rigid"},
    }
    mesh_res = check_mesh_penetration(meshes_general)
    assert mesh_res["passed"] is True and mesh_res["max_penetration_mm"] == 0.0

    # Push-T full FourWayEvaluator wiring: target_t decal + t solid mesh + support_ratio + self_check_matches_physical
    rows, cols, _ = _build_push_t_fixture(total_post_steps=240, push_until=90)
    t_mesh = {**cell_surface([-40, 40], [-30, 30], [-7.5, 7.5]), "position_m": [-0.078, -0.241, 0.7725], "physics_type": "rigid", "category": "t"}
    decal_mesh = {
        "vertices": [[-42.0, -34.0, 0.0], [42.0, -34.0, 0.0], [42.0, 34.0, 0.0], [-42.0, 34.0, 0.0]],
        "faces": [[0, 1, 2], [0, 2, 3]],
        "scale_to_mm": 1.0,
        "position_m": [-0.080, -0.240, 0.765],
        "physics_type": "geometry",
        "category": "t_cushion",
    }

    class _DummyEnv:
        task_name = "push_T"
        step_lim = 600
        take_action_cnt = [12]
        reward_manager = None

    ev1 = FourWayEvaluator(_DummyEnv(), ring_tail_fn=lambda: (rows, cols), mesh_provider=lambda: {"t": t_mesh, "target_t": decal_mesh})
    ro1 = ev1.evaluate(model_declared_finished=True, model_final_self_check={"previous_step_check": "met (obs-0004)"})
    assert ro1.physical_verification_passed is True
    assert ro1.open_gripper_support_ratio == pytest.approx(1.0)
    assert ro1.self_check_matches_physical is None

    ev2 = FourWayEvaluator(_DummyEnv(), ring_tail_fn=lambda: (rows, cols), mesh_provider=lambda: {"t": t_mesh, "target_t": decal_mesh})
    ro2 = ev2.evaluate(model_declared_finished=True, model_final_self_check={"self_check": {"task_completed": False}, "previous_step_check": "met"})
    assert ro2.self_check_matches_physical is False

    ev3 = FourWayEvaluator(_DummyEnv(), ring_tail_fn=lambda: (rows, cols), mesh_provider=lambda: {"t": t_mesh, "target_t": decal_mesh})
    ro3 = ev3.evaluate(model_declared_finished=True, model_final_self_check={"previous_step_check": "not_met: t slipped"})
    assert ro3.self_check_matches_physical is None

    # Verify runner.py merges ToolBox.finish_payload (claimed_success & self_check) into final_self_check
    class _MinBackend:
        def capabilities(self): return frozenset()
        def budget(self): return {"ticks_used": 0, "ticks_allowed": None}
        def clock(self): return {"ticks": 0, "sim_seconds": 0.0, "physics_step": 0}
        def task_instruction(self): return "Push T."
        def capture_rgbd(self, *, include_depth=True): return {"cameras": {}}
        def read_proprio(self): return {}

    class _MinKin:
        dof = 6
        def fk(self, arm, q): return {"pose_xyz_xyzw": [0.0, 0.0, 0.8, 0.0, 1.0, 0.0, 0.0]}
        def clearance(self, lq, rq, *, table_top_z_m=None):
            return {"left_self_m": 0.02, "left_pair": ("a", "b"), "right_self_m": 0.02, "right_pair": ("a", "b"), "inter_arm_m": 0.3, "inter_pair": ("l", "r"), "min_table_clearance_m": 0.1}

    class _OneShotDriver:
        def has_active_conversation(self): return False
        def run_round(self, **kw):
            from zoetic.agent_host import PolicyTurnResult
            rep = {k: ("partly" if k == "previous_step_check" else "ok") for k in REPORT_FIELDS}
            calls = [{"name": "finish_episode", "arguments": json.dumps({"summary": "aligned", "claimed_success": True, "self_check": {"xy_ok": True}})}]
            return PolicyTurnResult(0, {"report": rep, "tool_calls": calls}, "", 0.5, 0.5, 0.0, False, False)

    cfg = RunConfig(task="push_T", max_rounds=2).validated()
    db = RunDB(tmp_path / "run.db")
    try:
        tb = ToolBox(cfg, tmp_path, db, _MinBackend(), _MinKin())
        stop, rounds, _, final_sc = _run_model_loop(cfg, tmp_path, db, _MinBackend(), tb, _OneShotDriver())
        assert stop == "model_declared_finished" and rounds == 1
        assert final_sc is not None
        assert final_sc["claimed_success"] is True
        assert final_sc["self_check"] == {"xy_ok": True}
        ev4 = FourWayEvaluator(_DummyEnv(), ring_tail_fn=lambda: (rows, cols), mesh_provider=lambda: {"t": t_mesh, "target_t": decal_mesh})
        ro4 = ev4.evaluate(model_declared_finished=True, model_final_self_check=final_sc)
        assert ro4.self_check_matches_physical is True
        ev_smoke = FourWayEvaluator(_DummyEnv(), ring_tail_fn=lambda: (rows, cols), mesh_provider=lambda: {"t": t_mesh, "target_t": decal_mesh})
        smoke = ev_smoke.evaluate(model_declared_finished=True, model_final_self_check=final_sc, run_mode="smoke")
        assert smoke.self_check_matches_physical is None and smoke.model_final_self_check == final_sc
    finally:
        db.close()
