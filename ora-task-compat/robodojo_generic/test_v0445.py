"""v0.4.45 (user 2026-11-17: the self-collision refusal is too conservative, relax it).

The forearm-wrist (link3/link5) hull guard of the B601 refuses when the hulls touch; the 0.5 mm margin of v0.4.3 to
v0.4.44 is gone. Two reporting errors found on the way are fixed: an arm-versus-arm refusal named the same-arm pair, and
candidates that were never checked were counted as self-collisions."""
import re, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
GUARD = HERE.parents[1]/'ora-b601-pickup'/'self_collision_guard.py'


def test_the_forearm_wrist_margin_is_gone_and_the_old_value_is_kept_for_the_record():
    text = GUARD.read_text()
    assert re.search(r'^ELBOW_HULL_ALLOWANCE_M = 0\.$', text, re.M) and re.search(r'^ELBOW_HULL_MARGIN_BEFORE_V0445_M = -\.0005$', text, re.M)
    assert 'narrow -= FALLBACK_MARGIN_M' in text and 'gap - FALLBACK_MARGIN_M' in text and re.search(r'^FALLBACK_MARGIN_M = \.0005$', text, re.M)
    assert 'narrow -= .0005' not in text and 'gap - .0005' not in text          # the margin is written in one place only
    # the rule for a start that already rests on the contact is unchanged (v0.4.5): such a path must leave the contact
    assert 'START_TOLERANCE_M = .0001' in text and 'ESCAPE_RAD = .16' in text


def test_an_arm_versus_arm_refusal_names_the_two_arms_links():
    import line_motion as lm
    same = {'status': 'self_collision', 'limiting_pair': ['link3', 'link5'], 'min_clearance_m': -.0004}
    assert lm.collision_evidence(same) == (['link3', 'link5'], -.0004)
    between = {'status': 'inter_arm_collision', 'limiting_links': {'left': 'gripper_left', 'right': 'link4'}, 'min_clearance_m': .00451}
    other = {'status': 'inter_arm_collision', 'limiting_pair': ['link3', 'link5'], 'min_clearance_m': .0093, 'inter_arm': between}   # as ik.path_screen writes it
    assert lm.collision_evidence(other) == ({'left': 'gripper_left', 'right': 'link4'}, .00451)


def test_unchecked_candidates_are_not_counted_as_self_collisions():
    import line_motion as lm
    rows = [{'rejection': 'self_collision_path', 'path_clearance': {'status': 'self_collision', 'limiting_pair': ['link3', 'link5'], 'min_clearance_m': -.0002}},
            {'rejection': 'self_collision_path', 'path_clearance': {'status': 'self_collision', 'limiting_pair': ['link3', 'link5'], 'min_clearance_m': -.0011}}]
    rows += [{'rejection': 'self_collision_path', 'path_clearance': {'status': 'self_collision', 'not_screened': True}} for _ in range(20)]
    out = lm._block({'ik_selection': {'outcome': 'self_collision_path'}, 'candidates': rows, 'joint_names': None, 'joint_limits': None}, np.zeros(6), .06)
    assert out['candidate_rejections'] == {'self_collision_path': 2, 'not_screened': 20}
    assert out['collision_pair'] == ['link3', 'link5'] and out['min_clearance_m'] == -.0002 and out['reason'] == 'self_collision_path'


def _b601_model():
    import yaml
    if str(GUARD.parent) not in sys.path:
        sys.path.insert(0, str(GUARD.parent))
    if str(HERE.parents[2] / 'ORA') not in sys.path:
        sys.path.insert(0, str(HERE.parents[2] / 'ORA'))
    from self_collision_guard import B601SelfCollisionModel
    urdf_text = (GUARD.parent / 'robot/robot.urdf').read_text()
    kin = yaml.safe_load((GUARD.parent / 'robot/curobo.yml').read_text())['robot_cfg']['kinematics']
    return B601SelfCollisionModel.from_solver_kinematics(
        kin, urdf_text=urdf_text, active_joint_names=[f'joint{i}' for i in range(1, 7)]
    ).configure_source_mesh_guard(urdf_text)


def test_bvh_model_admits_clear_link3_link5_and_link2_link5_poses_and_rejects_collisions():
    import pytest
    pytest.importorskip('hppfcl')
    model = _b601_model()

    # Clear link3-link5 poses: home (0,0), Band A (-0.05,-0.20), Band B (+1.50,-0.20),
    # rgb32 rejected pose (+1.364,-0.064), and narrowest point (+0.174,+1.215).
    for j4, j5 in [(0.0, 0.0), (-0.05, -0.20), (1.50, -0.20), (1.364, -0.064), (0.174, 1.215)]:
        q = [0.0, -1.0, -1.2, j4, j5, 0.0]
        gap_35 = model._mesh_gap(tuple(q))
        assert 0.0018 < gap_35 < 0.017, (j4, j5, gap_35)
        total_gap, _ = model.clearance(q)
        assert total_gap > 0.0, (j4, j5, total_gap)

    # rgb32 sphere-false-rejected pose (spheres gave -18.2 mm on link2-link5; exact STL is ~+19.7 mm).
    q_false_rej = [-0.081, -0.25, -0.038, -0.229, 0.026, 0.012]
    total_gap, pair = model.clearance(q_false_rej)
    assert total_gap > 0.004, (total_gap, pair)
    assert model._bvh_pair_gap(model._link_frames(q_false_rej), 'link2', 'link5') > 0.018

    # Real self-collision poses stay rejected (< 0).
    for q_col in ([0.0, -1.5, -0.296, 1.668, 0.0, 0.0], [0.0, -2.8, -0.2, 0.0, 0.0, 0.0]):
        col_gap, col_pair = model.clearance(q_col)
        assert col_gap < 0.0, (q_col, col_gap, col_pair)
    assert model._bvh_pair_gap(model._link_frames([0.0, -1.5, -0.296, 1.668, 0.0, 0.0]), 'link2', 'link4') < 0.0


def test_ascii_stl_loader_and_missing_hppfcl_fallback(tmp_path, monkeypatch):
    import builtins
    if str(GUARD.parent) not in sys.path:
        sys.path.insert(0, str(GUARD.parent))
    import self_collision_guard as scg

    ascii_stl = tmp_path / 'tri.stl'
    ascii_stl.write_text(
        'solid test\n'
        '  facet normal 0 0 1\n'
        '    outer loop\n'
        '      vertex 0 0 0\n'
        '      vertex 1 0 0\n'
        '      vertex 0 1 0\n'
        '    endloop\n'
        '  endfacet\n'
        'endsolid test\n'
    )
    tris = scg._load_stl_triangles(ascii_stl)
    assert tris.shape == (1, 3, 3)
    assert np.allclose(tris[0], [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    # Stripped environment without hppfcl falls back cleanly to convex hull face-axis guard.
    orig_import = builtins.__import__
    def no_hppfcl(name, *args, **kwargs):
        if name == 'hppfcl':
            raise ImportError('no hppfcl')
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', no_hppfcl)
    model = _b601_model()
    assert model._b601_fcl is None and model._b601_exact_hulls is None
    gap, pair = model.clearance([0.0, -1.0, -1.2, 0.0, 0.0, 0.0])
    assert gap > 0.0 and pair == ('link3', 'link5')
