"""v0.4.50: two findings of the Codex review of v0.4.49 (2026-11-17).

07 the reading without arms-home follows the original short-circuit order and never writes the stored pose
08 a straight-line receipt reports the planned path and the measured deviation separately
"""
import sys, types
from pathlib import Path
import numpy as np
import pytest
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'tools')); sys.path.insert(0, str(HERE.parents[1]))


# ---- 07 ----------------------------------------------------------------------------------------------------------------------
class _StoredPoseParser:
    """The original stored-pose behaviour in small: update_object_state stores the current height (and returns 1), is_lift
    compares the current height with the stored one, is_not_moved compares and stores. Every call is counted."""
    def __init__(self, n): self.values = {}; self.env = None; self.pre_state = [{'box': {'z': 0.}}]; self.z = 0.; self.calls = {}
    def initialize(self, env): self.env = env
    def _check_env_success(self, i): return self.env.success[i]
    def _count(self, name): self.calls[name] = self.calls.get(name, 0) + 1
    def update_object_state(self, args): self._count('update_object_state'); self.pre_state[0]['box'] = {'z': self.z}; return 1.
    def is_lift(self, args): self._count('is_lift'); return 1. if self.z - self.pre_state[0]['box']['z'] > args['z_threshold'] else 0.
    def is_not_moved(self, args):
        self._count('is_not_moved'); before = self.pre_state[0]['box']['z']; self.pre_state[0]['box']['z'] = self.z
        return 1. if abs(self.z - before) < args['dis_threshold'] else 0.
    def __getattr__(self, name):
        if name.startswith('__'): raise AttributeError(name)
        def condition(args):
            self._count(name); return self.values.get(name, 0.)
        return condition


HOME = ('all_robot_back_to_origin', {})
TRUE = ('condition_true', {}); NULL = ('condition_null', {})
UPDATE = ('update_object_state', {'label': 'box'}); LIFT = ('is_lift', {'label': 'box', 'z_threshold': .025})
STILL = ('is_not_moved', {'label': 'box', 'dis_threshold': .002})


def _run(tmp_path, monkeypatch, checks, heights, values, evaluate=True):
    """The original RewardManager with the parser above: register `checks` (each a list = one sequential group), one manager
    tick per height, then (evaluate=True) the host's final reading. Returns (evaluation, manager, guard)."""
    import copy, test_v0443
    from backend_isaac_scoring import OfflineEvaluation
    monkeypatch.setattr(test_v0443, '_Parser', _StoredPoseParser)
    manager = test_v0443._manager()(1); env = types.SimpleNamespace(reward_manager=manager, take_action_cnt=[0], step_lim=100, success=[True])
    manager.env = env; manager.func_parser.env = env; manager.func_parser.values = dict(values)
    session = types.SimpleNamespace(environment=env, config={'task': 't'}, official_terminal=None, original_native_step_limit=1, _fault=lambda c: None,
                                    _persist_receipt=lambda r, **kw: r, output_root=tmp_path)
    for group in checks: manager.check(copy.deepcopy(group))
    guard = OfflineEvaluation(session)
    for z in heights: manager.func_parser.z = z; manager.step(); env.take_action_cnt[0] += 1
    if not evaluate: return None, manager, guard
    return guard.finish(), manager, guard


VALUES = {'all_robot_back_to_origin': 0., 'condition_true': 1., 'condition_null': None}


def test_codex_lift_control_without_arms_home_reads_met(tmp_path, monkeypatch):
    # Codex's control: an either-or whose first member holds (the original never reaches update_object_state), then
    # "lifted 25 mm above the stored height"; the box is 40 mm up. Original with arms-home: reward 0 (arms not home).
    group = [[TRUE, UPDATE], LIFT, HOME]
    evaluation, manager, _ = _run(tmp_path/'with', monkeypatch, [group], [.04], VALUES)
    sentence = evaluation['task_sentence_readout']
    assert evaluation['original_reward'] == [0.0]
    assert sentence['held'] is True and sentence['conditions_not_held'] == [] and sentence['not_known_because'] == []
    assert manager.func_parser.calls.get('update_object_state', 0) == 0                  # skipped by the original rules, not evaluated here
    assert manager.func_parser.pre_state == [{'box': {'z': 0.}}]                         # the stored height was not rewritten (v0.4.49: 0.04)


def test_the_same_control_without_arms_home_in_an_independent_original_manager_is_met(tmp_path, monkeypatch):
    evaluation, _, _ = _run(tmp_path, monkeypatch, [[[TRUE, UPDATE], LIFT]], [.04], VALUES)
    assert evaluation['original_reward'] == [1.0]                                        # the reference the reading must agree with


def test_a_skipped_movement_member_of_an_either_or_does_not_make_the_reading_unknown(tmp_path, monkeypatch):
    evaluation, manager, _ = _run(tmp_path, monkeypatch, [[[TRUE, STILL], HOME]], [.01], VALUES)
    sentence = evaluation['task_sentence_readout']
    assert sentence['held'] is True and sentence['not_known_because'] == []              # v0.4.49: None
    assert manager.func_parser.calls.get('is_not_moved', 0) == 0


def test_an_either_or_of_members_that_return_no_number_does_not_hold(tmp_path, monkeypatch):
    evaluation, _, _ = _run(tmp_path/'with', monkeypatch, [[[NULL], HOME]], [0.], VALUES)
    assert evaluation['task_sentence_readout']['held'] is False                          # v0.4.49: True
    reference, _, _ = _run(tmp_path/'without', monkeypatch, [[[NULL]]], [0.], VALUES)
    assert reference['original_reward'] == [0.0]


def test_a_group_after_one_that_does_not_hold_is_not_evaluated(tmp_path, monkeypatch):
    values = dict(VALUES, first=0., second=0.)
    _, manager, guard = _run(tmp_path, monkeypatch, [[('first', {}), HOME], [('second', {})]], [0.], values, evaluate=False)
    assert manager.func_parser.calls.get('second', 0) == 0
    sentence = guard.finish()['task_sentence_readout']
    assert sentence['held'] is False and [c.split(' ')[0] for c in sentence['conditions_not_held']] == ['first']
    assert manager.func_parser.calls.get('second', 0) == 0                               # v0.4.49 evaluated it on the final state
    assert sentence['sequential_groups'][1]['conditions'][0]['not_reached']


def test_a_member_after_an_unknown_one_is_read_from_the_manager_only(tmp_path, monkeypatch):
    # arms-home first: the manager never reaches the movement condition, so it is not known; the condition after it was
    # not evaluated by the manager either, so it is not evaluated here
    values = dict(VALUES, later=1.)
    evaluation, manager, _ = _run(tmp_path, monkeypatch, [[HOME, STILL, ('later', {})]], [0., .01], values)
    sentence = evaluation['task_sentence_readout']
    assert sentence['held'] is None and manager.func_parser.calls.get('later', 0) == 0
    assert manager.func_parser.calls.get('is_not_moved', 0) == 0 and manager.func_parser.pre_state == [{'box': {'z': 0.}}]


def test_an_all_of_with_only_arms_home_inside_an_either_or_is_not_read_as_failing(tmp_path, monkeypatch):
    values = dict(VALUES, other=0.)
    evaluation, _, _ = _run(tmp_path, monkeypatch, [[[[HOME], ('other', {})]]], [0.], values)
    sentence = evaluation['task_sentence_readout']
    assert sentence['held'] is None and sentence['conditions_not_held'] == []           # v0.4.49: False


# ---- 08 ----------------------------------------------------------------------------------------------------------------------
def test_distance_is_measured_from_the_finite_requested_segment():
    import line_motion as lm
    assert lm.off_segment_m([[.004, .014, 1.]], [0., 0., 1.], [.008176, 0., 1.]) == pytest.approx(.014)
    # beyond the target end: the distance to the end point, not to the infinite line (the bench's max_off_line_mm used the line)
    assert lm.off_segment_m([[.02, 0., 1.]], [0., 0., 1.], [.01, 0., 1.]) == pytest.approx(.01)
    assert lm.off_segment_m([[0., .003, 1.]], [0., 0., 1.], [0., 0., 1.]) == pytest.approx(.003)       # no translation asked


def test_the_measured_sentence_gives_the_number_and_no_threshold():
    # v0.4.51 (user 2026-11-17): the number as measured; v0.4.50 compared it with 10 mm and said "stayed within 10 mm"
    import line_motion as lm
    assert not hasattr(lm, 'OFF_SEGMENT_TOLERANCE_M')
    assert lm.measured_note(.0032) == 'measured largest distance of the hand from the requested segment: 3.200 mm'
    assert lm.measured_note(.014087) == 'measured largest distance of the hand from the requested segment: 14.087 mm'
    assert lm.measured_note('unknown') == 'largest distance of the hand from the requested segment: not measured'
    for text in (lm.measured_note(.0032), lm.measured_note(.5)): assert 'within' not in text and 'stayed' not in text


class _Arm:
    """A single arm whose measured hand positions per native tick are given; joints are a dummy that moves each tick."""
    def __init__(self, start, samples):
        self.pose = list(start) + [0., 0., 0., 1.]; self.samples = samples; self.q = [0.] * 6
    def reading(self): return {'left': {'pose_xyz_xyzw': list(self.pose), 'arm_joint_qpos': list(self.q)}}


def _receipt(monkeypatch, start, target, samples):
    import line_motion as lm
    arm = _Arm(start, samples); goal = list(target) + [0., 0., 0., 1.]
    def run_control(**kw):
        used = 0
        for p in arm.samples:
            arm.pose = list(p) + [0., 0., 0., 1.]; arm.q = [v + .003 for v in arm.q]; used += 1
            if kw['reached'](arm.reading()): break
        return used
    near = lambda a, b: float(np.linalg.norm(np.asarray(a[:3], float) - np.asarray(b[:3], float)))
    kin = types.SimpleNamespace(workspace_violation=lambda pose, bounds: None, pose_arrival=lambda final: (lambda ee: near(ee['pose_xyz_xyzw'], final) < .01),
                                pose_error=lambda final, measured: (near(final, measured), 0.))
    motion = types.SimpleNamespace(take_goal_joints=lambda a: None, speed_scale=1.)
    backend = types.SimpleNamespace(kinematics=lambda: kin, motion=motion, pose_list=lambda t: list(t), proprioception=lambda: {'end_effectors': arm.reading()},
                                    budget=lambda: types.SimpleNamespace(ticks_allowed=1000, ticks_used=0), run_control=run_control,
                                    retain_arm_target=lambda *a: None, record_pose_target=lambda *a: None, remember_backtrack=lambda *a: None)
    session = types.SimpleNamespace(backend=backend, config={}, is_terminal=False)
    execution = types.SimpleNamespace(session=session, arms=['left'], before=arm.reading(), action={'action_id': 'a-1'}, arm_key=lambda a: a + '_arm',
                                      begin=lambda keys: None, finish=lambda **kw: kw, segments={'left': []}, used=0, held_targets={}, journal=None, tracking=[])
    plan = {'complete': True, 'waypoints': [[0.] * 6, [.005] * 6], 'poses': [arm.pose, goal], 'fraction': 1., 'blocked': None, 'solves': 1}
    monkeypatch.setattr(lm, 'plan_line', lambda *a, **k: dict(plan))
    return lm.execute(execution, {'left': goal}, {'left': 'precision'}, None, {'symmetric_jaw': False})


def test_a_straight_plan_whose_measured_hand_left_the_segment_does_not_say_it_kept_on_it(monkeypatch):
    # Codex's example (right arm, action-0099): 8.176 mm asked, the hand 14.087 mm off the segment on the way, ended reached
    done = _receipt(monkeypatch, [0., 0., 1.], [.008176, 0., 1.], [[.004, .014087, 1.], [.008176, 0., 1.]])
    line = done['extra']['line_motion']
    assert done['status'] == 'reached' and line['hand_path'] == 'straight_segment' and line['planned_path'] == 'requested'
    assert line['measured_max_off_segment_m'] == pytest.approx(.014087, abs=1e-6) and 'off_segment_tolerance_m' not in line
    assert line['measured_max_off_segment_source'].startswith('measured: robot end-effector reading')
    assert 'kept on' not in line['note'] and 'from the requested segment: 14.087 mm' in line['note']
    assert line['note'].startswith('planned as a straight segment between start and target; ')
    assert 'max_off_segment_m' not in line['executed']


def test_a_straight_plan_whose_measured_hand_stayed_near_the_segment_says_so_with_the_number(monkeypatch):
    done = _receipt(monkeypatch, [0., 0., 1.], [.05, 0., 1.], [[.02, .002, 1.], [.04, .001, 1.], [.05, 0., 1.]])
    line = done['extra']['line_motion']
    assert line['measured_max_off_segment_m'] == pytest.approx(.002)
    assert line['note'] == ('planned as a straight segment between start and target; measured largest distance of the hand from the '
                            'requested segment: 2.000 mm; robot-only screen, not a scene or held-object clearance check')
