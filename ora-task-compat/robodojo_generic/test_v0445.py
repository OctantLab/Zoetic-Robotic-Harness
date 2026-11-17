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
