"""Offline unit tests for Zoetic v2 declarative asset patches, 4-way evaluator, ring buffer, and sim backend contracts."""
from __future__ import annotations

import ast
import json
from pathlib import Path
import shutil
import subprocess
import sys
import uuid
import zlib

_ZOETIC_ROOT = str(Path(__file__).resolve().parents[1])
if _ZOETIC_ROOT not in sys.path:
    sys.path.insert(0, _ZOETIC_ROOT)

import numpy as np
import pytest

from zoetic.asset_patches import (
    load_patch_table,
    load_verified_profile,
    match_asset_patch,
    patches_enabled,
    run_settle_precheck,
)
from zoetic.evaluator import FourWayEvaluator, check_mesh_penetration, check_ring_buffer_stability
from zoetic.protocol import EvalReadout, RobotBackend, RunConfig, SimInspector
from zoetic.sim_robodojo import (
    ASSET_ROOT,
    FFMPEG_BIN,
    PhysicsRingBuffer,
    RobodojoSimInspector,
    SimRobodojoBackend,
    VideoPipeManager,
    _NoopCuroboPlanner,
    _check_tic_tac_toe_opponent,
    _validate_graphics_compat,
)
from zoetic.storage import DATA_MOUNT, WORKSPACE_ROOT, RunDB

OBJ_ROOT = ASSET_ROOT / "Object/RoboDojo"


@pytest.fixture()
def temp_test_dir():
    base = DATA_MOUNT / "work/zoetic-v2" / f"_unit_test_b2_{uuid.uuid4().hex[:8]}"
    base.mkdir(parents=True, exist_ok=True)
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors=True)


# ---------------------------------------------------------------------------
# Pure Python Mock RewardManager & Geometry Helpers
# ---------------------------------------------------------------------------

class MockRewardManager:
    """Mimics RoboDojo RewardManager (including rm.repeat shallow refs, triggers, final checks, and scores)."""

    def __init__(self, env: "MockEnv") -> None:
        self.env = env
        self.state: dict[str, Any] = {}
        self.check_list: list[list[list[Any]]] = [[]]
        self.final_check_list: list[list[list[Any]]] = [[]]
        self.trigger_check_list: list[list[tuple[Any, Any, str, bool]]] = [[]]
        self.query_list: list[list[list[Any]]] = [[]]
        self.trigger_query_list: list[list[list[Any]]] = [[]]
        self.score_list: list[list[Any]] = [[]]
        self.score_meta: list[dict[str, Any]] = [{"mode": "count"}]
        self.score_achieved: list[list[Any]] = [[]]
        self.score_completed_count: list[int] = [0]
        self.score_max_val: list[int] = [0]
        self.call_log: list[str] = []

    def repeat(self, nested_groups: list[list[Any]], counts: list[int]) -> None:
        # Intentionally reuse the exact same list & tuple instances (shallow reference bug trigger).
        for grp, n in zip(nested_groups, counts):
            for _ in range(n):
                self.check_list[0].append(grp)

    def call_func_parser(self, check: Any, env_idx: int = 0) -> float | None:
        func, args = check[0], check[1] if len(check) > 1 else {}
        self.call_log.append(str(func))
        if func in ("is_moved", "update_object_state", "is_joint_position_change"):
            if func != "is_moved" or args.get("update") is True:
                self.state["mutated_by_eval"] = int(self.state.get("mutated_by_eval", 0)) + 1
        key = args.get("key") or f"{func}:{args.get('label', args.get('arm_tag', 'default'))}"
        val = self.state.get(key)
        if callable(val):
            return val(self, env_idx, args)
        return val

    def check_once(self, check: Any, env_idx: int = 0, op: str = "or") -> bool:
        if isinstance(check, tuple):
            r = self.call_func_parser(check, env_idx)
            return r is not None and float(r) >= 1.0
        if isinstance(check, list):
            if op == "or":
                for sub in check:
                    ok = self.check_once(sub, env_idx, op="and") if isinstance(sub, list) else ((self.call_func_parser(sub, env_idx) or 0.0) > 0.0)
                    if ok:
                        return True
                return False
            for sub in check:
                if isinstance(sub, list):
                    if not self.check_once(sub, env_idx, op="or"):
                        return False
                else:
                    r = self.call_func_parser(sub, env_idx)
                    if r is not None and float(r) < 1.0:
                        return False
            return True
        raise TypeError(type(check))

    def _final_check(self) -> None:
        if not self.final_check_list[0] or not self.env.success[0]:
            return
        if all(self.check_once(chk, 0) for chk in self.final_check_list[0][0]):
            self.final_check_list[0].pop(0)

    def step(self, env_idx_list: list[int] | None = None) -> None:
        if not self.env.success[0]:
            return
        if self.check_list[0]:
            if all(self.check_once(chk, 0) for chk in self.check_list[0][0]):
                self.check_list[0].pop(0)
        still_score = []
        for entry in self.score_list[0]:
            checks = entry[0] if isinstance(entry, tuple) else entry
            if all(self.check_once(chk, 0) for chk in checks):
                self.score_completed_count[0] += 1
            else:
                still_score.append(entry)
        self.score_list[0] = still_score
        self.score_max_val[0] = max(self.score_max_val[0], len(self.score_list[0]) + self.score_completed_count[0])

        i = 0
        while i < len(self.trigger_check_list[0]):
            when, then, mode, prev = self.trigger_check_list[0][i]
            cur = all(self.check_once(c, 0) for c in when)
            trig = (mode == "level" and cur) or (mode == "rising_edge" and cur and not prev)
            if trig and all(self.check_once(c, 0) for c in then):
                self.trigger_check_list[0].pop(i)
                continue
            self.trigger_check_list[0][i] = (when, then, mode, cur)
            i += 1

    def get_reward(self, final_check: bool = True) -> list[float]:
        if final_check:
            self._final_check()
        ok = (
            bool(self.env.success[0])
            and not self.check_list[0]
            and not self.final_check_list[0]
            and not self.trigger_check_list[0]
            and all(q[1] == q[2] for q in self.query_list[0])
            and all(q[4] == q[5] for q in self.trigger_query_list[0])
        )
        return [1.0 if ok else 0.0]

    def get_score(self, reward_lst: list[float]) -> list[float]:
        if reward_lst[0] >= 1.0:
            return [1.0]
        if self.score_max_val[0] > 0:
            return [float(self.score_completed_count[0]) / float(self.score_max_val[0])]
        return [0.0]


class MockEnv:
    def __init__(self, step_lim: int = 10) -> None:
        self.step_lim = step_lim
        self.success = [True]
        self.take_action_cnt = [0]
        self.reward_manager = MockRewardManager(self)


def _make_box_mesh(hx: float, hy: float, hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Closed box centered at origin with outward CCW triangles (lengths in meters)."""
    v = np.array([
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
    ], dtype=np.float64)
    f = np.array([
        [0, 3, 2], [0, 2, 1],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [2, 3, 7], [2, 7, 6],
        [1, 2, 6], [1, 6, 5],
        [3, 0, 4], [3, 4, 7],
    ], dtype=np.int64)
    return v, f


def _make_open_basket_mesh(outer: float = 0.06, wall: float = 0.01, height: float = 0.06) -> tuple[np.ndarray, np.ndarray]:
    """Non-convex 5-wall hollow U-basket mesh constructed by combining 5 solid box slabs."""
    slabs = [
        ((2 * outer, 2 * outer, wall), (0.0, 0.0, wall / 2.0)),
        ((wall, 2 * outer, height), (-outer + wall / 2.0, 0.0, height / 2.0)),
        ((wall, 2 * outer, height), (outer - wall / 2.0, 0.0, height / 2.0)),
        ((2 * outer - 2 * wall, wall, height), (0.0, -outer + wall / 2.0, height / 2.0)),
        ((2 * outer - 2 * wall, wall, height), (0.0, outer - wall / 2.0, height / 2.0)),
    ]
    verts_l, faces_l, off = [], [], 0
    for (sx, sy, sz), ctr in slabs:
        bv, bf = _make_box_mesh(sx / 2.0, sy / 2.0, sz / 2.0)
        verts_l.append(bv + np.array(ctr))
        faces_l.append(bf + off)
        off += len(bv)
    return np.vstack(verts_l), np.vstack(faces_l)


# ---------------------------------------------------------------------------
# 1. Declarative Asset Patch Table + Settle Precheck Tests
# ---------------------------------------------------------------------------

def test_asset_patch_gating_and_all_50_digits_plus_profiles():
    assert patches_enabled("b601", "cpu") is True
    assert patches_enabled("arx_x5", "cpu") is False
    assert patches_enabled("b601", "cuda:0") is False
    assert patches_enabled("b601", "cuda:0", "fill_egg_holder") is True
    assert patches_enabled("b601", "cuda:0", "arrange_largest_number") is False
    assert patches_enabled("arx_x5", "cuda:0") is False

    tbl = load_patch_table()
    # Every one of the 50 Rigid/number models (including 0..49, not just model 13) must match.
    for task in ("arrange_largest_number", "arrange_largest_number_random"):
        for idx in range(50):
            usd = OBJ_ROOT / f"Rigid/number/{idx:05d}/object.usdz"
            m = match_asset_patch(
                task,
                prim_path=f"/World/envs/env_0/scene/rigid/number/number_{idx}_{idx}",
                usd_path=usd, scale=[1.0, 1.0, 1.0], mass=0.1, table=tbl,
            )
            assert m is not None, f"Digit model {idx} failed patch match for {task}"
            assert m["kind"] == "digit_pre_mass_ccd"
            assert m["spec"]["speculative_ccd"] is True

    # Negative gating / scale / mass checks
    d13 = OBJ_ROOT / "Rigid/number/00013/object.usdz"
    assert match_asset_patch("arrange_largest_number", prim_path="/x/rigid/number/number_13_0", usd_path=d13, scale=[1, 1, 1], mass=0.1, robot="arx_x5", table=tbl) is None
    assert match_asset_patch("arrange_largest_number", prim_path="/x/rigid/number/number_13_0", usd_path=d13, scale=[1, 1, 1], mass=0.1, physics_device="cuda:0", table=tbl) is None
    assert match_asset_patch("arrange_largest_number", prim_path="/x/rigid/number/number_13_0", usd_path=d13, scale=[1.01, 1, 1], mass=0.1, table=tbl) is None
    assert match_asset_patch("arrange_largest_number", prim_path="/x/rigid/number/number_13_0", usd_path=d13, scale=[1, 1, 1], mass=0.0, table=tbl) is None
    assert match_asset_patch("arrange_largest_number", prim_path="/x/rigid/number/number_13_0", usd_path=d13, scale=[1, 1, 1], mass=0.1, model_idx=12, table=tbl) is None

    # Special task assets + verified egg / egg_tray JSON profiles
    egg = match_asset_patch("fill_egg_holder", prim_path="/x/rigid/egg/egg_0_0", usd_path=OBJ_ROOT / "Rigid/egg/00000/object.usdz", scale=[1, 1, 1], mass=0.3, table=tbl)
    assert egg is not None and egg["kind"] == "egg_shell"
    assert match_asset_patch("fill_egg_holder", prim_path="/x/rigid/egg/egg_0_0", usd_path=OBJ_ROOT / "Rigid/egg/00000/object.usdz", scale=[1, 1, 1], mass=0.5, table=tbl) is None
    assert len(load_verified_profile(tbl, "egg_shell")["radii_m"]) == 32
    assert "P_966ad814d7ae68ac" in load_verified_profile(tbl, "egg_tray")

    tube = match_asset_patch("insert_tubes", prim_path="/x/rigid/test_tube/test_tube_2_0", usd_path=OBJ_ROOT / "Rigid/test_tube/00002/object.usdz", scale=[1, 1, 1], mass=0.06, table=tbl)
    assert tube is not None and tube["kind"] == "test_tube_prisms"
    broom = match_asset_patch("sweep_blocks", prim_path="/x/rigid/broom_shovel/broom_shovel_0_0", usd_path=OBJ_ROOT / "Rigid/broom_shovel/00000/object.usdz", scale=[1, 1, 1], mass=0.15, table=tbl)
    assert broom is not None and broom["spec"]["sdf_resolution"] == 256
    xylo = match_asset_patch("play_Xylophone", prim_path="/x/geometry/xylophone/xylophone_0_0", usd_path=OBJ_ROOT / "Geometry/xylophone/00000/object.usdz", scale=[1, 1, 1], mass=0.0, table=tbl)
    mallet = match_asset_patch("play_Xylophone", prim_path="/x/rigid/mallet/mallet_0_0", usd_path=OBJ_ROOT / "Rigid/mallet/00000/object.usdz", scale=[1, 1, 1], mass=0.02, table=tbl)
    btn2 = match_asset_patch("press_by_number", prim_path="/x/articulation/SpringButton/SpringButton_2_0", usd_path=OBJ_ROOT / "Articulation/SpringButton/00002/object.usdz", scale=[1, 1, 1], mass=None, table=tbl)
    btn3 = match_asset_patch("press_by_number", prim_path="/x/articulation/SpringButton/SpringButton_3_1", usd_path=OBJ_ROOT / "Articulation/SpringButton/00003/object.usdz", scale=[1, 1, 1], mass=None, table=tbl)
    assert xylo and mallet and btn2 and btn3


def test_settle_precheck_egg_exemption_and_db_metadata(temp_test_dir: Path):
    class _Group:
        def __init__(self, rows):
            self.layout_records_by_env = [rows]

    class _LM:
        def __init__(self, categories: dict[str, str], step_fn):
            self.object_records_by_type = {
                "Rigid": _Group([{"label": lbl, "category": cat} for lbl, cat in categories.items()])
            }
            self._step_fn = step_fn
            self.t = 0

        def get_labels_by_prefix(self, env_idx: int, prefix: str) -> list[str]:
            return list(self.object_records_by_type["Rigid"].layout_records_by_env[0][i]["label"]
                        for i in range(len(self.object_records_by_type["Rigid"].layout_records_by_env[0])))

        def get_instance_pose(self, env_idx: int = 0, label: str = ""):
            return self._step_fn(label, self.t)

    class _SettleEnv:
        def __init__(self, task_name: str, lm: _LM) -> None:
            self.task_name = task_name
            self.scene_manager = type("_SM", (), {"layout_manager": lm})()

        def sim_step(self, render: bool = False) -> None:
            self.scene_manager.layout_manager.t += 1

    def egg_motion(lbl: str, t: int):
        if lbl == "target0":  # RoboDojo labels fill_egg_holder eggs target0..3 (category=='egg')
            return np.array([0.04 * (t / 10.0), 0.0, 0.80]), np.array([1.0, 0.0, 0.0, 0.0])
        return np.array([0.2, 0.0, 0.80]), np.array([1.0, 0.0, 0.0, 0.0])

    db = RunDB(temp_test_dir / "settle.db")
    try:
        lm1 = _LM({"target0": "egg", "egg_holder": "egg_holder"}, egg_motion)
        diag_egg = run_settle_precheck(_SettleEnv("fill_egg_holder", lm1), steps=10, eval_seed=0, layout_id=10, db=db)
        assert diag_egg["passed"] is True
        assert db.get_meta("settle_diagnostic")["passed"] is True

        # Rolling non-egg target0 on another task must fail settle precheck.
        lm2 = _LM({"target0": "block"}, egg_motion)
        diag_fail = run_settle_precheck(_SettleEnv("stack_blocks", lm2), steps=10, eval_seed=0, layout_id=10, db=db)
        assert diag_fail["passed"] is False
        assert diag_fail["unstable_labels"] == ["target0"]
        def intermittent(label, tick):
            if tick == 3:
                return [np.nan, 0., .8], [1.,0.,0.,0.]
            return egg_motion(label,0)
        for step_fn in (intermittent, lambda label,tick: (None,None)):
            missing = run_settle_precheck(_SettleEnv("other",_LM({"obj":"block"},step_fn)),steps=5)
            assert missing["passed"] is None and missing["missing_pose_samples"]["obj"] >= 1
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 2. FourWayEvaluator Tests: repeat() collision, trigger home, live=True & OR leak
# ---------------------------------------------------------------------------

def test_evaluator_repeat_composite_key_no_collision():
    env = MockEnv(step_lim=5)
    rm = env.reward_manager
    shared_cond = ("is_A_in_B", {"label_A": "blk", "label_B": "pad", "key": "c_shared"})
    # Same tuple instance duplicated inside ONE group AND shallow-repeated across 3 groups via rm.repeat().
    rm.repeat([[shared_cond, shared_cond]], [3])
    rm.state["c_shared"] = 0.0

    ev = FourWayEvaluator(env, original_tick_limit=5)
    with pytest.raises(RuntimeError, match="private evaluator unavailable"):
        rm.get_reward()
    assert ev.blocked_online_reads == 1

    rm.step()  # group 0 unmet -> check_list stays length 3
    rows_g0 = ev.seen_for_check_group(0, section="check")
    assert len(rows_g0) == 1  # Fails fast on item 0 -> only (0, 0) evaluated
    assert rows_g0[0]["last_value"] == 0.0

    rm.state["c_shared"] = 1.0
    rm.step()  # group 0 passes (both items) & pops -> groups 1,2 remain
    rows_g0 = ev.seen_for_check_group(0, section="check")
    assert [r["item_idx"] for r in rows_g0] == [0, 1]
    assert all(r["last_value"] == 1.0 for r in rows_g0)

    rm.state["c_shared"] = 0.0
    rm.step()  # group 1 evaluated & fails
    rows_g1 = ev.seen_for_check_group(1, section="check")
    assert len(rows_g1) == 1 and rows_g1[0]["group_idx"] == 1
    assert rows_g0[0]["last_value"] == 1.0  # Group 0 preserved intact (zero id() overwrite!)


def test_evaluator_trigger_home_strip_and_original_tick_limit():
    env = MockEnv(step_lim=2)
    rm = env.reward_manager
    rm.state.update({
        "is_all_gripper_open:default": 1.0,
        "all_robot_back_to_origin:default": 0.0,
        "is_robot_back_to_origin:left_arm": 0.0,
        "fold_ok": 1.0,
    })
    # Fold-clothes style: trigger_check_list has all_robot_back_to_origin + final_check_list has single-arm back_to_origin.
    rm.trigger_check_list[0].append((
        [("is_all_gripper_open", {"open_threshold": 0.7}), ("all_robot_back_to_origin", {})],
        [("is_garment_folded", {"key": "fold_ok"})],
        "rising_edge",
        False,
    ))
    rm.final_check_list[0].append([("is_robot_back_to_origin", {"arm_tag": "left_arm"})])
    rm.score_list[0].append(([("is_garment_folded", {"key": "fold_ok"})],))

    ev = FourWayEvaluator(env, original_tick_limit=2)
    for _ in range(3):  # Run 3 ticks (> original_tick_limit 2)
        env.take_action_cnt[0] += 1
        rm.step()

    readout = ev.evaluate(model_declared_finished=True, model_final_self_check={"success": True})
    assert isinstance(readout, EvalReadout)
    assert readout.original_reward == 0.0
    assert readout.met_within_original_tick_limit is False
    assert readout.without_arms_home_passed is True
    assert readout.arms_home_was_only_blocker is True
    assert readout.without_arms_home_unmet == []
    assert readout.original_score == 1.0  # score_list entry passed


def test_evaluator_without_arms_home_live_geometry_and_no_or_leakage():
    env = MockEnv(step_lim=5)
    rm = env.reward_manager

    # Item 0 is all_robot_back_to_origin (fails on tick 1), so items 1 & 2 are NOT evaluated on tick 1.
    # Item 1 is an OR branch: [stateful(is_moved update=True), side-effect-free(is_A_in_B)].
    # Old evaluator turned live=False after unknown stateful item & leaked reasons even when OR succeeded!
    rm.state.update({
        "all_robot_back_to_origin:default": 0.0,
        "moved_stateful": 0.0,
        "geom_in_b": 1.0,
        "moved_readonly": 1.0,
    })
    rm.check_list[0].append([
        ("all_robot_back_to_origin", {}),
        [("is_moved", {"label": "obj", "update": True, "key": "moved_stateful"}),
         ("is_A_in_B", {"label_A": "obj", "label_B": "tray", "key": "geom_in_b"})],
        ("is_moved", {"label": "obj", "update": False, "key": "moved_readonly"}),
    ])
    ev = FourWayEvaluator(env, original_tick_limit=5)
    rm.step()
    assert rm.state.get("mutated_by_eval", 0) == 0

    rm.call_log.clear()
    wo = ev.without_arms_home()

    # Side-effect-free checks MUST run live=True; update=True MUST NOT run (never mutating parser state).
    assert wo["passed"] is True
    assert wo["unknown_reasons"] == []
    assert rm.state.get("mutated_by_eval", 0) == 0
    assert "is_A_in_B" in rm.call_log
    assert rm.call_log.count("is_moved") == 1  # Only update=False ran live; update=True was intercepted!

    # Now test OR where the only other branch is FALSE -> stateful unknown propagates cleanly without mutation.
    rm.state["geom_in_b"] = 0.0
    rm.call_log.clear()
    wo_unk = ev.without_arms_home()
    assert wo_unk["passed"] is None
    assert wo_unk["unknown_reasons"]
    assert rm.state.get("mutated_by_eval", 0) == 0


# ---------------------------------------------------------------------------
# 3. hppfcl Penetration & Ring Buffer Tail Stability Tests
# ---------------------------------------------------------------------------

def test_hppfcl_two_cubes_and_concave_cavity_plus_self_check():
    va, fa = _make_box_mesh(0.05, 0.05, 0.05)  # 100 mm cube
    vb, fb = _make_box_mesh(0.05, 0.05, 0.05)

    # Separated by 5 mm
    res_sep = check_mesh_penetration({
        "cube_a": {"vertices": va, "faces": fa, "position_m": [0.0, 0.0, 0.80]},
        "cube_b": {"vertices": vb, "faces": fb, "position_m": [0.105, 0.0, 0.80]},
    })
    assert res_sep["passed"] is True and res_sep["max_penetration_mm"] == 0.0

    # Exact touching (0.0 mm)
    res_touch = check_mesh_penetration({
        "cube_a": {"vertices": va, "faces": fa, "position_m": [0.0, 0.0, 0.80]},
        "cube_b": {"vertices": vb, "faces": fb, "position_m": [0.100, 0.0, 0.80]},
    })
    assert res_touch["passed"] is True and res_touch["max_penetration_mm"] <= 0.5

    # Within tolerance (0.2 mm)
    res_tol = check_mesh_penetration({
        "cube_a": {"vertices": va, "faces": fa, "position_m": [0.0, 0.0, 0.80]},
        "cube_b": {"vertices": vb, "faces": fb, "position_m": [0.0998, 0.0, 0.80]},
    })
    assert res_tol["passed"] is True and 0.15 < res_tol["max_penetration_mm"] < 0.25

    # Interpenetration (2.0 mm > 0.5 mm): even if RewardManager says reward=1.0, physical check MUST fail!
    env = MockEnv(step_lim=5)
    ev = FourWayEvaluator(
        env,
        mesh_provider=lambda: {
            "cube_a": {"vertices": va, "faces": fa, "position_m": [0.0, 0.0, 0.80]},
            "cube_b": {"vertices": vb, "faces": fb, "position_m": [0.098, 0.0, 0.80]},
        },
    )
    readout = ev.evaluate(model_declared_finished=True, model_final_self_check={"claimed_success": True})
    assert readout.original_reward == 1.0
    assert readout.physical_verification_passed is False
    assert 1.8 < readout.max_mesh_penetration_mm < 2.2
    assert any("cube_a<->cube_b" in f for f in readout.physical_findings)
    assert readout.self_check_matches_physical is False

    # Concave open-top basket: inner cube floating inside cavity without touching walls must PASS (0 mm).
    vbask, fbask = _make_open_basket_mesh(outer=0.06, wall=0.01, height=0.06)
    vcube, fcube = _make_box_mesh(0.015, 0.015, 0.015)
    res_inside = check_mesh_penetration({
        "basket": {"vertices": vbask, "faces": fbask, "position_m": [0.0, 0.0, 0.765]},
        "inner": {"vertices": vcube, "faces": fcube, "position_m": [0.0, 0.0, 0.800]},
    })
    assert res_inside["passed"] is True and res_inside["max_penetration_mm"] == 0.0

    # Inner cube piercing right inner wall (x = 0.05 - 0.015 + 0.002 = 0.037 -> 2 mm wall penetration)
    res_wall_hit = check_mesh_penetration({
        "basket": {"vertices": vbask, "faces": fbask, "position_m": [0.0, 0.0, 0.765]},
        "inner": {"vertices": vcube, "faces": fcube, "position_m": [0.037, 0.0, 0.800]},
    })
    assert res_wall_hit["passed"] is False and res_wall_hit["max_penetration_mm"] > 0.5


def test_ring_buffer_chunk_persistence_and_tail_stability(temp_test_dir: Path):
    db = RunDB(temp_test_dir / "ring.db")
    try:
        ring = PhysicsRingBuffer(db, ["block"], chunk_rows=5000, tail_rows=500)
        for s in range(5120):
            # Last 120 steps have grippers open (>= 0.8) and stable position.
            g = 1.0 if s >= 5000 else 0.0
            ring.append([float(s), s * 0.004, g, g, 0.5 if g == 0.0 else 0.0, 0.1, 0.2, 0.8])
        assert db.conn.execute("SELECT COUNT(*) FROM physics_chunks").fetchone()[0] == 1  # Auto-flushed at 5,000!
        rem = ring.flush()
        assert rem == 120
        chunks = db.conn.execute(
            "SELECT step_start, step_end, row_count, columns_json, zlib_f32_blob FROM physics_chunks ORDER BY chunk_idx"
        ).fetchall()
        assert [(c[0], c[1], c[2]) for c in chunks] == [(0, 4999, 5000), (5000, 5119, 120)]
        cols = json.loads(chunks[0][3])
        arr0 = np.frombuffer(zlib.decompress(chunks[0][4]), dtype=np.float32).reshape(5000, len(cols))
        assert arr0[-1, 0] == pytest.approx(4999.0)

        # Last 500 steps preserved across chunk boundary
        tail_rows, tail_cols = ring.tail()
        assert tail_rows is not None and tail_rows.shape == (500, 8)
        ev_ok = FourWayEvaluator(MockEnv(5), ring_tail_fn=ring.tail)
        ro_ok = ev_ok.evaluate(model_declared_finished=True)
        # XYZ-only history cannot attribute hand release, withdrawal or support to a target.
        assert ro_ok.physical_verification_passed is None
        assert ro_ok.open_gripper_support_ratio is None
        assert ro_ok.self_check_matches_physical is None
        recorded, recorded_cols = ring.recorded()
        assert recorded.shape == (5120,8) and recorded_cols == tail_cols
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 4. Offline sim_robodojo Contract, Graphics Compat, Opponent Preflight & Video Pipe
# ---------------------------------------------------------------------------

def test_protocols_zero_legacy_imports_graphics_compat_and_opponent_check(temp_test_dir: Path):
    assert issubclass(SimRobodojoBackend, RobotBackend)
    assert issubclass(RobodojoSimInspector, SimInspector)

    # Zero imports from ORA/ or robodojo_generic/ anywhere in zoetic/*.py
    zoetic_dir = WORKSPACE_ROOT / "work/zoetic-v2/zoetic"
    for py_file in zoetic_dir.rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(("ora", "robodojo_generic")), f"Forbidden import {alias.name} in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(("ora", "robodojo_generic")), f"Forbidden import {node.module} in {py_file}"

    receipt, paths = _validate_graphics_compat()
    assert receipt["source_revision"] and paths["layer"].is_file()

    planner = _NoopCuroboPlanner([0, 0, 0, 1, 0, 0, 0], ["joint1"], ["joint1"], yml_path=str(WORKSPACE_ROOT / "work/ora-b601-pickup/robot/curobo.yml"))
    assert planner.tool_frames == ["gripper_end"]
    with pytest.raises(NotImplementedError):
        planner.plan_path()

    # Check 6-DOF B601 vs 7-DOF tic-tac-toe opponent trajectory rejection
    def _mock_ttt_env(traj_arm_dof: int):
        opp = type("_Opp", (), {
            "robot_name": "b601_rs",
            "arm_joint_indices": list(range(6)),
            "gripper_joint_indices": [6, 7],
            "arm_joints_name": [f"joint{i}" for i in range(1, 7)],
            "gripper_joints_name": ["joint_left", "joint_right"],
        })()
        art = type("_Art", (), {"joint_names": [f"joint{i}" for i in range(1, 7)] + ["joint_left", "joint_right"]})()
        rm = type("_RM", (), {
            "robot_list": [opp], "robot_key": [art],
            "get_robot_by_arm_name": lambda self, name: opp,
        })()
        cmd = {"arm": {"position": np.zeros((5, traj_arm_dof)), "velocity": np.zeros((5, traj_arm_dof))},
               "eef": {"position": np.zeros((5, 2)), "velocity": np.zeros((5, 2))}}
        return type("_Env", (), {"robot_manager": rm, "traj": [[cmd for _ in range(9)] for _ in range(4)]})()

    _check_tic_tac_toe_opponent(_mock_ttt_env(6))
    with pytest.raises(RuntimeError, match="axis mismatch"):
        _check_tic_tac_toe_opponent(_mock_ttt_env(7))

    # Direct FFmpeg VideoPipeManager test (zero intermediate image files, H.264 MP4 output)
    if Path(FFMPEG_BIN).is_file():
        vdir = temp_test_dir / "videos"
        vp = VideoPipeManager(vdir, {"head": (64, 48)}, fps=25, crf=18)
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        frame[..., 0] = 200
        vp.push_frames({"head": frame}, dt_motion_s=0.0)
        vp.push_frames({"head": frame}, dt_motion_s=0.2)
        vmeta = vp.close()
        assert vmeta["head"]["frames"] == 5
        assert Path(vmeta["head"]["path"]).is_file() and vmeta["head"]["size_bytes"] > 0
        assert not list(vdir.glob("*.jpg")) and not list(vdir.glob("*.webp"))
        probe = subprocess.run([FFMPEG_BIN, "-v", "error", "-i", vmeta["head"]["path"], "-f", "null", "-"], capture_output=True)
        assert probe.returncode == 0
