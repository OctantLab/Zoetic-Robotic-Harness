"""v0.4.51 (user 2026-11-17): action receipts carry the most accurate number next to every status, with its source.

"In receipts, always report the most accurate numeric values, whether measured or estimated, whatever the confidence ...
things like 'within 10 mm' must be avoided. Whether a value is acceptable is for the model to judge itself."
CPU only (fake robot of test_composite.py)."""
import json
import re
from pathlib import Path

import numpy as np

import composite_tools as ct
import pinch_tools
import program_tools
import robot_profile
from test_composite import make

PLACE = {'arm': 'left', 'target_xy': [.1, .1], 'support_surface_z_m': .765}
JUDGING = re.compile(r'\b(within|outside the accepted|close enough|acceptable|ok|should|must|try)\b', re.I)


def strings(value):
    if isinstance(value, dict):
        for v in value.values(): yield from strings(v)
    elif isinstance(value, list):
        for v in value: yield from strings(v)
    elif isinstance(value, str):
        yield value


def micrometres(x):
    return isinstance(x, float) and round(x, 6) == x


# -- carry_to -------------------------------------------------------------------------------------------------------
def test_carry_to_reports_measured_error_travel_and_orientation_change_with_sources():
    w, t, c = make(); w.contact_z = .9021234
    r = c.carry_to({'arm': 'left', 'position_m': [.05, 0., .9], 'accept_error_m': .002})
    assert r['reached'] is False and r['within_tolerance'] is False          # statuses unchanged
    assert r['remaining_m'] == 0.002123 and r['error_xyz_m'] == [0., 0., -0.002123]
    assert r['remaining_m_source'].startswith('measured: robot end-effector reading')
    assert r['error_xyz_m_source'].startswith('measured: robot end-effector reading')
    assert r['orientation_change_deg'] == 0. and r['orientation_change_deg_source'].startswith('measured')
    assert abs(r['travelled_m'] - np.linalg.norm([.05, 0., 1. - .9021234])) < 1e-6 and micrometres(r['travelled_m'])
    assert r['finger_sum_m'] == .088 and r['finger_sum_m_source'].startswith('measured: robot finger joint readings')
    assert c.interrupt_round == 'carry_to finished its move 2.123 mm from position_m (accept_error_m 2.000 mm)'
    assert not JUDGING.search(c.interrupt_round)


def test_carry_to_that_stopped_gives_the_measured_distance_and_keeps_the_text_the_experience_tools_read():
    w, t, c = make(); w.pos['left'] = [.55, 0., 1.0]
    c.carry_to({'arm': 'left', 'position_m': [.7, 0., 1.0]})
    assert c.interrupt_round == 'carry_to stopped before its target; measured end point 110.000 mm from position_m'   # the fake arm stops at 0.6 m reach
    found = re.match(r'not executed: (\w+) (.*?)(?:;|$)', 'not executed: ' + c.interrupt_round)
    assert found.group(2) == 'stopped before its target'


# -- grasp_and_verify -----------------------------------------------------------------------------------------------
def test_grasp_reports_lift_and_finger_numbers_with_sources():
    w, t, c = make(); w.object_width = .03
    r = c.grasp_and_verify({'arm': 'left', 'lift_m': .05})
    assert r['grip_state'] == 'holding' and r['finger_sum_m'] == .03 and r['finger_sum_m_source'].startswith('measured')
    assert abs(r['lift_achieved_m'] - .05) < 1e-6 and abs(r['lift_requested_minus_achieved_m']) < 1e-6
    assert r['lift_achieved_m_source'].startswith('measured: robot end-effector reading')


def test_grasp_gives_the_computed_width_also_when_width_m_is_withheld_and_unknown_resistance_when_unread():
    w, t, c = make(); t.profile = c.p = robot_profile.load('b601')
    r = c.grasp_and_verify({'arm': 'left'})                       # empty close: width_m None, as before
    width = r['object_width_estimate']
    assert r['grip_state'] == 'empty' and width['width_m'] is None
    assert width['computed_width_m'] == round(0. - .0012, 6) and width['computed_width_m_source'].startswith('estimated')
    assert width['valid_range_m'] == [float(v) for v in t.profile['gripper']['width_valid_range_m']]
    # this fake robot reports no drive target: the resistance number is 'unknown', not missing and not 0
    assert r['finger_excess_over_drive_target_m'] == 'unknown' and r['finger_excess_over_drive_target_m_source'].startswith('unknown')


def test_grasp_resistance_numbers_come_with_the_margin():
    w, t, c = make(); t.profile = c.p = robot_profile.load('b601'); w.object_width = .02
    w.feedback = {'left': {'gripper_feedback': {'drive_target_opening_normalized': .1, 'measured_opening_normalized': .2}, 'gripper': .2}}
    r = c.grasp_and_verify({'arm': 'left'})
    span = 2*float(t.profile['gripper']['finger_joint_range_m'][1])
    assert r['finger_excess_over_drive_target_m'] == round(.1*span, 6) and r['fingers_resisted'] is True
    assert r['unresisted_margin_m'] == round(.01*span, 6) and r['finger_excess_over_drive_target_m_source'].startswith('measured')


def test_grasp_close_abort_reports_the_measured_fingers():
    w, t, c = make(); w.close_fails = True
    r = c.grasp_and_verify({'arm': 'left'})
    assert r['aborted_at'] == 'close' and r['finger_sum_m'] == .088 and r['finger_qpos_m'] == [.044, .044]
    assert c.interrupt_round == 'grasp_and_verify could not close the gripper; close stage failed, measured finger sum 88.000 mm'


# -- place_and_release ----------------------------------------------------------------------------------------------
def test_place_abort_above_not_reached_gives_error_per_axis_tolerance_and_measured_state():
    w, t, c = make(); w.fingers['left'] = [.015, .015]
    r = c.place_and_release({'arm': 'left', 'target_xy': [1.5, 0.], 'support_surface_z_m': .765})
    assert r['reason'] == 'above_not_reached' and r['gripper_opened'] is False
    assert r['above_tolerance_m'] == ct.ABOVE_TOLERANCE_M and len(r['xy_error_per_axis_m']) == 2
    assert abs(r['xy_error_m'] - float(np.linalg.norm(r['xy_error_per_axis_m']))) < 2e-6
    assert r['controlled_point_now_m'] == [.6, 0., 1.] and r['finger_gap_now_m'] == .03
    assert r['controlled_point_now_m_source'].startswith('measured') and r['finger_gap_now_m_source'].startswith('measured')
    assert c.interrupt_round.startswith('place_and_release aborted: above_not_reached; measured controlled point [0.6, 0.0, 1.0], finger gap 30.000 mm')


def test_place_sideways_gives_the_angle_from_down():
    w, t, c = make(); w.quat = [0., 0., 0., 1.]
    r = c.place_and_release(dict(PLACE))
    assert r['reason'] == 'gripper_not_pointing_down' and r['approach_z'] == 0. and r['approach_z_limit'] == -.5
    assert r['approach_angle_from_down_deg'] == 90.


def test_place_descent_failure_and_lost_object_give_heights_and_thresholds():
    w, t, c = make(); w.fingers['left'] = [.015, .015]; w.fail_descent_below = .96
    r = c.place_and_release(dict(PLACE))
    assert r['reason'].startswith('descent_failed') and r['height_above_floor_m'] == round(r['reached_z_m'] - r['descent_floor_z_m'], 6)
    w, t, c = make(); w.fingers['left'] = [.015, .015]; w.slip_below = .95; w.slip_to = [0., 0.]
    r = c.place_and_release(dict(PLACE))
    assert r['reason'] == 'held_object_lost:descent' and r['empty_below_finger_sum_m'] == t.profile['gripper']['empty_close_finger_sum_m']


def test_place_success_gives_the_numbers_behind_each_decision():
    w, t, c = make(); w.fingers['left'] = [.015, .015]; w.contact_z = .765 + t.profile.fingertip + .02
    r = c.place_and_release(dict(PLACE))
    assert r['gripper_opened'] is True and r['stop_reason'] == 'contact_measured_lag'
    assert r['contact_lag_limit_m'] == float(t.profile['motion']['contact_lag_m']) and isinstance(r['last_settled_lag_m'], float)
    assert r['clearance_stop_band_m'] == .0015 and r['open_confirm_gain_m'] == ct.OPEN_CONFIRM_GAIN_M
    assert r['open_end_finger_sum_m'] == round(.9*2*.044, 6) and 0. <= r['xy_error_m'] < .002 and r['above_tolerance_m'] == ct.ABOVE_TOLERANCE_M
    assert r['retreat_measured_m_source'].startswith('measured') and r['finger_gap_source'].startswith('measured')
    assert all(micrometres(r[k]) for k in ('descent_floor_z_m', 'stopped_above_floor_m', 'finger_opened_by_m', 'retreat_measured_m'))


def test_place_without_opening_measures_the_height_change_and_says_the_numbers():
    w, t, c = make(); w.fingers['left'] = [.015, .015]; w.open_stalls = True
    r = c.place_and_release(dict(PLACE))
    assert r['gripper_opened'] is False and r['retreated'] is False and r['retreat_measured_m'] == 0.
    assert 'no retreat move was run' in r['retreat_measured_m_source']
    assert c.interrupt_round == ('place_and_release: the gripper did not open; measured finger gap 30.000 mm before and 30.000 mm '
                                 'after the open command (open_confirm_gain_m 4.000 mm)')


def test_place_partial_retreat_sentence_states_the_numbers():
    w, t, c = make(); w.fingers['left'] = [.015, .015]; inner = t._invoke_inner; seen = []
    def after_open_nothing_moves(name, args):
        if name == 'set_gripper': seen.append(name)
        if seen and name in ('move_pose', 'move_to'): w.fail_descent_below = 10.
        return inner(name, args)
    t._invoke_inner = after_open_nothing_moves
    r = c.place_and_release(dict(PLACE, retreat_m=.02))
    assert r['retreated'] is False
    assert c.interrupt_round == 'place_and_release: the retreat stopped early; measured 0.000 mm of the requested 20.000 mm, retreat move ik_failed:local'


# -- primitive move through the composite wrapper -------------------------------------------------------------------
def test_line_move_interrupt_carries_the_receipt_error_and_the_executed_fraction():
    w, t, c = make()
    def raw(name, args):
        return {'action_result': {'state': 'completed', 'executed_physics_steps': 12, 'result': {
            'execution_status': 'not_reached', 'failure_code': 'line_partial:self_collision_path',
            'arms': {'left': {'targeted': True, 'pose_error': {'translation_m': .0123456789, 'orientation_rad': .02}}},
            'line_motion': {'planned_fraction': .6, 'executed': {'stream_fraction': .55}}}}}
    c.raw = raw
    c.move('move_pose', {'targets': {'left': {'position_mode': 'absolute', 'position_m': [0, 0, 1]}, 'right': None}})
    assert c.interrupt_round == ('move_pose stopped part-way along its straight path (line_partial:self_collision_path); left measured '
                                 'position error to the commanded target 12.346 mm, orientation error 1.1459 deg; executed fraction '
                                 'of the streamed path 0.550')


def test_recover_cost_reports_the_rate_and_sources():
    w, t, c = make()
    c.s.backend.home = lambda arm: {'joints': [0.]*6}
    c.ee = lambda arm: {'arm_joint_qpos': [.1234567, 0, 0, 0, 0, 0]}
    c.p = dict(c.p, motion={'recover_rad_per_tick': .05})
    cost = c.recover_cost({'targets': {'left': 'home'}})
    assert cost['largest_joint_travel_rad'] == .123457 and cost['recover_rad_per_tick'] == .05 and cost['estimated_ticks'] == 4
    assert cost['estimated_ticks_source'].startswith('estimated') and cost['largest_joint_travel_rad_source'].startswith('measured')


def test_repeated_gripper_command_gives_the_measured_finger_sum():
    w, t, c = make()
    c.set_gripper({'targets': {'left': 'open'}}); r = c.set_gripper({'targets': {'left': 'open'}})
    assert r['no_op'] is True and r['measured_finger_sum_m'] == {'left': .088}


# -- the brief line of an in-program call -----------------------------------------------------------------------------
def test_brief_of_a_primitive_carries_the_measured_error_per_targeted_arm_and_line_fractions():
    value = {'action_result': {'state': 'completed', 'result': {
        'execution_status': 'not_reached', 'failure_code': 'endpoint_residual_exceeded',
        'arms': {'left': {'targeted': True, 'pose_error': {'translation_m': .0042, 'orientation_rad': .01}},
                 'right': {'targeted': False, 'pose_error': None}},
        'after': {'left': {'gripper_finger_qpos': [.01, .01]}},
        'line_motion': {'planned_fraction': 1., 'executed': {'stream_fraction': .97}, 'measured_max_off_segment_m': .0031}}}}
    row = program_tools._brief('move_pose', value)
    assert row['execution_status'] == 'not_reached'
    assert row['arms'] == {'left': {'position_error_m': .0042, 'rotation_error_deg': round(np.degrees(.01), 4)}}
    assert row['planned_fraction'] == 1. and row['executed_stream_fraction'] == .97 and row['measured_max_off_segment_m'] == .0031


def test_brief_of_a_gripper_action_carries_the_fingers():
    value = {'action_result': {'state': 'completed', 'result': {
        'execution_status': 'not_reached', 'failure_code': 'gripper_stalled_before_target',
        'arms': {'left': {'targeted': True, 'pose_error': None, 'gripper_error': .31, 'gripper_outcome': {'state': 'stalled_before_target'}}},
        'after': {'left': {'gripper_finger_qpos': [.0101, .0102]}}}}}
    row = program_tools._brief('set_gripper', value)
    assert row['arms'] == {'left': {'gripper_error_normalized': .31, 'finger_qpos_m': [.0101, .0102]}}


def test_brief_of_composites_carries_their_numbers():
    w, t, c = make(); w.object_width = .03
    row = program_tools._brief('grasp_and_verify', c.grasp_and_verify({'arm': 'left'}))
    assert row['grip_state'] == 'holding' and row['finger_sum_m'] == .03 and 'lift_achieved_m' in row and 'lift_requested_m' in row
    w, t, c = make(); w.fingers['left'] = [.015, .015]
    r = c.place_and_release(dict(PLACE)); row = program_tools._brief('place_and_release', r)
    for key in ('finger_gap_before_open_m', 'finger_gap_after_open_m', 'finger_opened_by_m', 'retreat_measured_m', 'xy_error_m',
                'stopped_above_floor_m', 'retreat_requested_m'):
        assert row[key] == r[key], key
    r = c.place_and_release({'arm': 'left', 'target_xy': [1.5, 0.], 'support_surface_z_m': .765})
    row = program_tools._brief('place_and_release', r)
    assert row['reason'] == 'above_not_reached' and row['xy_error_m'] == r['xy_error_m'] and row['controlled_point_now_m'] == r['controlled_point_now_m']


def test_added_sentences_do_not_judge():
    w, t, c = make(); w.fingers['left'] = [.015, .015]
    results = [c.place_and_release(dict(PLACE)), c.place_and_release({'arm': 'left', 'target_xy': [1.5, 0.], 'support_surface_z_m': .765})]
    w, t, c2 = make(); results.append(c2.carry_to({'arm': 'left', 'position_m': [.05, 0., .9]}))
    for r in results:
        for text in strings({k: v for k, v in r.items() if k.endswith('_source')}):
            assert not JUDGING.search(text), text


# -- pinch tools ------------------------------------------------------------------------------------------------------
def test_reach_map_check_text_no_longer_judges_the_margin():
    import inspect
    source = inspect.getsource(pinch_tools.reach_map)
    assert 'little room' not in source and 'tightest_joint names that joint' in source


class _Kin:
    def solve(self, arm, pose): return {'ik_status': 'Success'}


def test_surface_pinch_stages_carry_errors_finger_sums_and_the_measured_lift(tmp_path):
    (tmp_path/'observation.json').write_text('{}')
    z = {'v': .80}
    class Backend:
        def kinematics(self): return _Kin()
    class Session:
        backend = Backend(); config = {}
    class Publisher:
        current = {'observation_id': 'obs'}; raw = ({'observation_id': 'obs'}, tmp_path)
        def publish(self, feedback=None): pass
    class Channel:
        def execute(self, cmd):
            args = cmd['arguments']
            if cmd['action'] == 'move_pose':
                p = args['targets']['left']['position_m']; z['v'] = p[2] - .001       # 1 mm low every time
                return {'action_id': cmd['action_id'], 'result': {'execution_status': 'reached', 'arms': {'left': {
                    'targeted': True, 'pose_error': {'translation_m': .001, 'orientation_rad': 0.}}},
                    'after': {'left': {'pose_xyz_xyzw': [p[0], p[1], z['v'], 0, 0, 0, 1], 'gripper_finger_qpos': [.01, .01], 'gripper': .5}}}}
            return {'action_id': cmd['action_id'], 'result': {'execution_status': 'reached', 'arms': {'left': {'targeted': True}},
                    'after': {'left': {'pose_xyz_xyzw': [0, 0, z['v'], 0, 0, 0, 1], 'gripper_finger_qpos': [.004, .004], 'gripper': .1}}}}
    r = pinch_tools.surface_pinch(Session(), lambda arm: [0., 0., 0.], Publisher(), lambda: None, Channel(),
                                  {'arm': 'left', 'surface_point_m': [.3, 0., .78], 'lift_m': .05})
    assert r['completed_all_stages'] is True
    above = next(s for s in r['stages'] if s['stage'] == 'above')
    assert above['position_error_m'] == .001 and above['rotation_error_deg'] == 0. and above['finger_sum_m'] == .02
    assert [round(v, 6) for v in above['commanded_minus_measured_xyz_m']] == [0., 0., .001]
    assert 'commanded_gripper_end_m' not in next(s for s in r['stages'] if s['stage'] == 'close')
    # close leaves the arm where press_1 ended (1 mm low); lift also ends 1 mm low: 5 cm measured
    assert r['lift_requested_m'] == .05 and r['lift_achieved_m'] == .05 and r['lift_achieved_m_source'].startswith('measured')
