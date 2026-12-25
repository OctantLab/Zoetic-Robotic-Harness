"""CPU unit tests of composite_tools with a fake robot (no simulator). Run: python test_composite.py"""
import uuid
import numpy as np
import composite_tools as ct
import robot_profile

DOWN_Q = [-.5, .5, .5, .5]  # some orientation; approach axis is set through `approach`


class FakeSession:
    def __init__(self, world):
        self.w = world; self.config = {'robot': 'arx_x5', 'toolset': 'composite'}; self.environment = type('E', (), {})()
        import backend_isaac; backend_isaac.attach(self)   # T2 step 3: composite tools read robot state through session.backend
    def _proprioception(self):
        return {'end_effectors': {a: {'pose_xyz_xyzw': list(self.w.pos[a]) + self.w.quat, 'gripper_finger_qpos': list(self.w.fingers[a]), **self.w.feedback.get(a, {})} for a in self.w.pos}}


class World:
    """Arm at pos; cannot plan beyond `reach` from origin xy; a held object rests on `contact_z` (controlled-point height)."""
    def __init__(self):
        from scipy.spatial.transform import Rotation
        # approach (+X local) pointing straight down
        self.quat = Rotation.from_matrix(np.array([[0., 1., 0.], [0., 0., -1.], [-1., 0., 0.]])).as_quat().tolist()
        self.pos = {'left': [0., 0., 1.0], 'right': [.3, 0., 1.0]}; self.fingers = {'left': [.044, .044], 'right': [.044, .044]}
        self.reach = .6; self.contact_z = None; self.object_width = None; self.fail_descent_below = None; self.calls = []; self.close_fails = False; self.feedback = {}
    def act(self, name, args):
        self.calls.append((name, args)); steps = 10; status = 'reached'; code = None; state = 'completed'
        if name in ('move_to', 'move_pose'):
            arm, t = next(iter(args['targets'].items())); cur = np.array(self.pos[arm])
            tgt = cur + np.array(t['translation_m']) if t.get('position_mode') == 'delta' else np.array(t['position_m'], float)
            if np.linalg.norm(tgt[:2]) > self.reach: status, code, steps = 'planner_failed', 'ik_failed:move', 0
            elif self.fail_descent_below is not None and tgt[2] < self.fail_descent_below: status, code, steps = 'planner_failed', 'ik_failed:local', 0
            else:
                if self.contact_z is not None and tgt[2] < self.contact_z: tgt[2] = self.contact_z  # reports reached (within tolerance) but lags
                self.pos[arm] = tgt.tolist()
                if getattr(self, 'slip_below', None) is not None and tgt[2] < self.slip_below: self.fingers[arm] = list(getattr(self, 'slip_to', [.004, .004]))
        elif name == 'set_gripper':
            for arm, v in args['targets'].items():
                if v == 'close':
                    if self.close_fails: state, steps = 'failed', 0
                    else:
                        w = self.object_width or 0.; self.fingers[arm] = [w/2, w/2]
                        if w: status, code = 'not_reached', 'gripper_stalled_before_target'
                elif v == 'open':
                    if getattr(self, 'open_stalls', False): status, code = 'not_reached', 'gripper_stalled_before_target'
                    else: self.fingers[arm] = [.044, .044]
        res = {'action_id': 'a-' + uuid.uuid4().hex[:6], 'state': state, 'executed_physics_steps': steps}
        if state == 'completed': res['result'] = {'action': name, 'execution_status': status, 'failure_code': code}
        else: res['error'] = {'code': 'action_rejected_or_execution_failed'}
        return {'tool_result': {}, 'action_result': res, 'observation_id': 'obs'}


class FakeTools:
    def __init__(self, world):
        self.world = world; self.session = FakeSession(world); self.profile = robot_profile.load('arx_x5')
        self.publisher = type('P', (), {'current': {'observation_id': 'obs'}})()
        self.channel = type('C', (), {'hold_measured': lambda s, arms, gripper=False: world.calls.append(('hold_measured', arms))})()
        self.reach_fail = False
    def project(self, v): return v
    def _invoke_inner(self, name, args):
        if name == 'reach_map':
            if self.reach_fail: raise ValueError('grid too large')
            return {'points': []}
        return self.world.act(name, args)


def make():
    w = World(); t = FakeTools(w); c = ct.Composite(t); t.composite = c
    return w, t, c


def names(w): return [n for n, _ in w.calls]


def test_thin_object_is_never_released():
    w, t, c = make(); w.object_width = .0019  # coin pinched across its faces
    r = c.grasp_and_verify({'arm': 'left', 'reopen_if_empty': True})
    assert r['grip_state'] == 'thin_or_uncertain', r
    assert w.fingers['left'][0] < .002 and ('set_gripper', {'targets': {'left': 'open'}}) not in w.calls


def test_empty_close_reopens_only_on_request():
    w, t, c = make()
    r = c.grasp_and_verify({'arm': 'left'}); assert r['grip_state'] == 'empty' and w.fingers['left'] == [0., 0.]
    w, t, c = make()
    r = c.grasp_and_verify({'arm': 'left', 'reopen_if_empty': True}); assert w.fingers['left'] == [.044, .044]


def test_holding_and_lift_in_short_steps():
    w, t, c = make(); w.object_width = .03
    r = c.grasp_and_verify({'arm': 'left', 'lift_m': .05})
    assert r['grip_state'] == 'holding' and abs(r['lift_achieved_m'] - .05) < 1e-6
    assert sum(1 for s in r['stages'] if s['stage'] == 'lift') == 3  # 2 cm + 2 cm + 1 cm


def test_place_aborts_without_opening_when_above_unreachable():
    w, t, c = make(); w.fingers['left'] = [.015, .015]
    r = c.place_and_release({'arm': 'left', 'target_xy': [1.5, 0.], 'support_surface_z_m': .765})
    assert r['gripper_opened'] is False and r['reason'] == 'above_not_reached' and w.fingers['left'] == [.015, .015]
    assert c.interrupt_round and 'set_gripper' not in names(w)


def test_place_aborts_on_descent_planning_failure():
    w, t, c = make(); w.fingers['left'] = [.015, .015]; w.fail_descent_below = .96
    r = c.place_and_release({'arm': 'left', 'target_xy': [.1, .1], 'support_surface_z_m': .765})
    assert r['gripper_opened'] is False and r['reason'].startswith('descent_failed') and w.fingers['left'] == [.015, .015]


def test_place_aborts_when_fingers_close_during_descent():
    # v0.4.29: only a reading that went from holding to empty stops the tool (see test_v0429.py for the other case).
    w, t, c = make(); w.fingers['left'] = [.015, .015]; w.slip_below = .95; w.slip_to = [0., 0.]
    r = c.place_and_release({'arm': 'left', 'target_xy': [.1, .1], 'support_surface_z_m': .765})
    assert r['gripper_opened'] is False and r['reason'] == 'held_object_lost:descent', r
    assert r['finger_gap_at_start_m'] == .03 and r['finger_gap_now_m'] == 0. and r['grip_state_now'] == 'empty'
    assert 'set_gripper' not in names(w) and c.interrupt_round


def test_place_contact_by_persistent_lag_then_open():
    w, t, c = make(); w.fingers['left'] = [.015, .015]; tip = t.profile.fingertip
    w.contact_z = .765 + tip + .02      # the held object touches down 2 cm above the nominal floor
    r = c.place_and_release({'arm': 'left', 'target_xy': [.1, .1], 'support_surface_z_m': .765})
    assert r['gripper_opened'] is True and r['stop_reason'] == 'contact_measured_lag', r
    assert abs(r['release_controlled_point_m'][2] - w.contact_z) < 1e-6
    n = names(w); assert n.index('hold_measured') < len(n) - 1 - n[::-1].index('set_gripper')
    assert w.fingers['left'] == [.044, .044]


def test_place_reaches_clearance_without_contact():
    w, t, c = make(); w.fingers['left'] = [.015, .015]
    r = c.place_and_release({'arm': 'left', 'target_xy': [.1, .1], 'support_surface_z_m': .765, 'clearance_m': .004})
    assert r['gripper_opened'] is True and r['stop_reason'] == 'reached_clearance'
    assert abs(r['release_fingertip_m'][2] - .769) < .002


def test_place_refuses_sideways_gripper():
    w, t, c = make(); w.quat = [0., 0., 0., 1.]  # approach along world +X
    r = c.place_and_release({'arm': 'left', 'target_xy': [.1, .1], 'support_surface_z_m': .765})
    assert r['gripper_opened'] is False and r['reason'] == 'gripper_not_pointing_down'


def test_short_translation_is_retried_shorter_and_keeps_result_shape():
    w, t, c = make(); w.pos['left'] = [.55, 0., 1.]; w.reach = .6
    out = c.move('move_to', {'targets': {'left': {'position_m': [.65, 0., 1.]}}})   # 10 cm, infeasible; 66% -> x=.616 infeasible; 40% -> .59 ok
    assert out['auto_degraded']['applied_fraction'] == .4 and out['action_result']['result']['execution_status'] == 'reached'
    assert abs(w.pos['left'][0] - .59) < 1e-6 and c.interrupt_round


def test_long_infeasible_move_does_not_move():
    w, t, c = make()
    out = c.move('move_to', {'targets': {'left': {'position_m': [0., -.9, 1.5]}}})
    assert out['auto_degraded']['applied_fraction'] is None and 'action_result' in out and w.pos['left'] == [0., 0., 1.0]
    assert c.interrupt_round


def test_gripper_noop_only_after_an_executed_command():
    w, t, c = make(); w.close_fails = True
    c.set_gripper({'targets': {'left': 'close'}}); out = c.set_gripper({'targets': {'left': 'close'}})
    assert not out.get('no_op')                      # the first close never executed, so the repeat must run
    w.close_fails = False
    c.set_gripper({'targets': {'left': 'close'}}); out = c.set_gripper({'targets': {'left': 'close'}})
    assert out.get('no_op')
    c.raw('wait_ticks', {'ticks': 1}); out = c.set_gripper({'targets': {'left': 'close'}})
    assert not out.get('no_op')


def test_reach_map_quota_counts_only_successes():
    w, t, c = make(); t.reach_fail = True
    for i in range(8):
        try: c.reach_map({'i': i})
        except ValueError: pass
    t.reach_fail = False
    assert 'refused' not in c.reach_map({'i': 100})
    for i in range(5): c.reach_map({'j': i})
    assert c.reach_map({'k': 1}).get('refused') and c.reach_map({'j': 0}).get('cached')


def test_carry_to_moves_in_short_steps_and_stops_at_limit():
    w, t, c = make(); w.pos['left'] = [.0, 0., 1.]
    r = c.carry_to({'arm': 'left', 'position_m': [.1, 0., 1.]})
    assert r['reached'] and r['steps'] == 5 and abs(w.pos['left'][0] - .1) < 1e-6
    r = c.carry_to({'arm': 'left', 'position_m': [.9, 0., 1.]})          # leaves the reachable disc at 0.6 m
    assert not r['reached'] and .57 < w.pos['left'][0] <= .6 and c.interrupt_round


def test_profile_grip_state_thresholds():
    p = robot_profile.load('arx_x5')
    assert p.grip_state([0., 0.])[0] == 'empty' and p.grip_state([.001, .001])[0] == 'thin_or_uncertain' and p.grip_state([.018, .018])[0] == 'holding'


def test_b601_calibrated_thresholds_and_width_estimate():
    """v0.3.1 (calibration 2026-11-09): settled empty close 1.22 mm -> empty; a 2 mm piece reads 3.2 mm -> holding, width 2.0 mm."""
    p = robot_profile.load('b601')
    assert p.grip_state([.0006, .00062])[0] == 'empty' and p.grip_state([.0011, .0011])[0] == 'thin_or_uncertain' and p.grip_state([.0016, .0016])[0] == 'holding'
    w, t, c = make(); t.profile = c.p = p
    w.fingers['left'] = [.044, .044]; w.object_width = .0212
    r = c.grasp_and_verify({'arm': 'left', 'lift_m': .05, 'hold_ticks': 0})
    assert r['grip_state'] == 'holding' and abs(r['object_width_estimate']['width_m'] - .020) < 2e-4, r
    assert ('wait_ticks', {'ticks': 5}) in w.calls                       # reads the fingers only after the profile's settle time
    w, t, c = make(); t.profile = c.p = p; w.object_width = .066         # outside the calibrated range: no width claimed
    assert c.grasp_and_verify({'arm': 'left'})['object_width_estimate']['width_m'] is None


def test_stalled_close_that_lost_the_object_reads_empty():
    """v0.3.2: fingers resting at the drive target frozen by a stalled close are not holding anything (formal-9e137b46 rounds 16/20)."""
    p = robot_profile.load('b601')
    fb = lambda measured, drive: {'gripper': measured, 'gripper_feedback': {'measured_opening_normalized': measured, 'drive_target_opening_normalized': drive}}
    w, t, c = make(); t.profile = c.p = p; w.object_width = .0145; w.feedback['left'] = fb(.14504, .14484)   # closed freely to the frozen target
    r = c.grasp_and_verify({'arm': 'left'})
    assert r['grip_state'] == 'empty' and r['holding_estimate'] is False and r['fingers_resisted'] is False and 'grip_state_basis' in r, r
    assert r['object_width_estimate']['width_m'] is None, r
    w, t, c = make(); t.profile = c.p = p; w.object_width = .0418; w.feedback['left'] = fb(.4176, .2205)     # real hold: 19.7 mm above the target
    r = c.grasp_and_verify({'arm': 'left'})
    assert r['grip_state'] == 'holding' and r['fingers_resisted'] is True and abs(r['finger_excess_over_drive_target_m'] - .0197) < 2e-4, r
    w, t, c = make(); t.profile = c.p = p; w.object_width = .0032; w.feedback['left'] = fb(.0321, 0.)        # 2 mm piece, drive fully closed
    assert c.grasp_and_verify({'arm': 'left'})['grip_state'] == 'holding'
    w, t, c = make(); w.object_width = .0145; w.feedback['left'] = fb(.14504, .14484)                        # profile without the margin: unchanged
    r = c.grasp_and_verify({'arm': 'left'}); assert r['grip_state'] == 'holding' and 'fingers_resisted' not in r, r


def test_lift_uses_absolute_heights():
    """A lift must reach start + lift_m even when every step ends short of its target (measured pose lags the command)."""
    w, t, c = make(); z0 = w.pos['left'][2]; act = w.act
    def laggy(name, args):
        out = act(name, args)
        if name == 'move_pose': w.pos['left'][2] -= .006                 # action ends 6 mm short; a delta from here would accumulate the loss
        return out
    w.act = laggy; w.object_width = .02
    c.grasp_and_verify({'arm': 'left', 'lift_m': .08, 'hold_ticks': 0})
    targets = [a['targets']['left'] for n, a in w.calls if n == 'move_pose']
    assert all(x['position_mode'] == 'absolute' for x in targets) and abs(targets[-1]['position_m'][2] - (z0 + .08)) < 1e-6, targets


if __name__ == '__main__':
    fns = [v for k, v in sorted(globals().items()) if k.startswith('test_')]; failed = 0
    for f in fns:
        try: f(); print('PASS', f.__name__)
        except Exception as e:
            failed += 1; import traceback; print('FAIL', f.__name__); traceback.print_exc()
    print(f'{len(fns)-failed}/{len(fns)} passed'); raise SystemExit(1 if failed else 0)


def test_carry_to_is_not_reached_when_a_step_stopped_even_inside_the_tolerance():
    # v0.4.20 (sensor-memory-A): a carry cut short 11-14 mm from the target came back reached=true next to a failed_step.
    w, t, c = make(); w.pos['left'] = [.55, 0., 1.0]
    r = c.carry_to({'arm': 'left', 'position_m': [.604, 0., 1.0]})      # the last short step is beyond what can be planned
    assert r['failed_step'] is not None and r['remaining_m'] <= ct.ABOVE_TOLERANCE_M, r
    assert r['reached'] is False and r['within_tolerance'] is True and r['stop_reason'] == 'ik_failed:move', r
    assert r['tolerance_m'] == ct.ABOVE_TOLERANCE_M and c.interrupt_round
    w, t, c = make()
    r = c.carry_to({'arm': 'left', 'position_m': [.05, 0., 1.0]})
    assert r['reached'] is True and r['within_tolerance'] is True and r['failed_step'] is None and 'stop_reason' not in r and not c.interrupt_round, r


def test_recover_pose_reports_what_the_way_home_costs():
    # v0.4.20 (sensor-memory-A): a policy with 54 ticks left started the way home, which needed more.
    w, t, c = make(); c.p = dict(c.p, motion=dict(c.p['motion'], recover_rad_per_tick=.065))
    t.session.home_joints = {'left': [0., -1., -1.2, 0., 0., 0.], 'right': [0., -1., -1.2, 0., 0., 0.]}
    w.feedback = {'left': {'arm_joint_qpos': [0., -1., -1.2, 0., 0., 2.6]}, 'right': {'arm_joint_qpos': [0., -1., -1.2, 0., 0., 0.]}}
    env = t.session.environment; env.step_lim = 1000; env.take_action_cnt = [946]
    r = c.recover({'targets': {'left': 'home', 'right': 'home'}})['recover_cost']
    assert r['largest_joint_travel_rad'] == 2.6 and r['estimated_ticks'] == 41 and r['ticks_left_before'] == 54 and 'warning' not in r, r
    env.take_action_cnt = [980]
    r = c.recover({'targets': {'left': 'home', 'right': 'home'}})['recover_cost']
    assert r['ticks_left_before'] == 20 and 'warning' in r, r
    c.p = dict(c.p, motion={k: v for k, v in c.p['motion'].items() if k != 'recover_rad_per_tick'})
    assert c.recover({'targets': {'left': 'home'}})['recover_cost']['estimated_ticks'] == 'unknown'      # no measured rate: not guessed
    assert 'recover_cost' not in c.recover({'targets': {'left': 'previous'}})                               # only the way home is estimated


def test_place_and_release_does_not_claim_a_release_or_retreat_when_the_gripper_did_not_open():
    # v0.4.21 (Codex review F2): open ended not_reached, the tool still retreated and reported released=true.
    w, t, c = make(); w.object_width = .03; w.contact_z = .82
    c.grasp_and_verify({'arm': 'left'}); w.calls.clear(); w.open_stalls = True
    r = c.place_and_release({'arm': 'left', 'target_xy': [0., 0.], 'support_surface_z_m': .78, 'fingertip_offset_m': 0., 'held_below_fingertip_m': .04})
    assert r['gripper_opened'] is False and r['retreated'] is False and r['reason'].startswith('open_not_confirmed:gripper_stalled'), r
    assert r['finger_gap_after_open_m'] == r['finger_gap_before_open_m'] and r['finger_opened_by_m'] == 0 and c.interrupt_round
    opened = names(w).index('set_gripper')
    assert not any(n in ('move_pose', 'move_to') for n in names(w)[opened + 1:]), names(w)       # nothing moved after the failed open
    w.open_stalls = False; w.calls.clear(); c.interrupt_round = None
    r = c.place_and_release({'arm': 'left', 'target_xy': [0., 0.], 'support_surface_z_m': .78, 'fingertip_offset_m': 0., 'held_below_fingertip_m': .04})
    assert r['gripper_opened'] is True and r['retreated'] is True and r['retreat_measured_m'] >= .05, r
