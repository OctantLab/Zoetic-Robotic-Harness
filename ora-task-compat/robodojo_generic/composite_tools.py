"""Composite tool set (harness v0.3; replaces the v0.2 `harness_v2` prototype).

Robot-generic and task/seed-independent. Inputs are the policy's own estimates
from this run's sensors (or scene_truth in oracle configurations); outputs are
the robot's own measured execution feedback. Nothing here reads hidden scene
state, except end_turn, which waits for the task's own scripted opponent to
finish moving (an observable turn-taking event in interactive tasks).

Safety rules of this module (each fixes a v0.2 prototype defect):
- composites call the underlying tools directly, never through the retry wrapper;
- a composite never opens the gripper unless its preceding stages did what was
  asked (place_and_release aborts and keeps holding instead);
- a held thin object is never released by a heuristic (auto-reopen is opt-in and
  only when the fingers closed completely);
- contact during a descent means a controller stall or a height lag that
  persists after settling, not any failed step.
"""
from contextlib import nullcontext
import json
import math
from copy import deepcopy

import numpy as np
from scipy.spatial.transform import Rotation

from prompt_mode import guide

REACH_PER_STATE = 6
REACH_PER_STATE_FAST = 24   # with the endpoint-only reach_map of v0.4 a query costs about 1 s instead of 25 s
DEGRADE_FRACTIONS = (.66, .4)
DEGRADE_MAX_M = .12          # only short single-arm translations are retried shorter
ABOVE_TOLERANCE_M = .015
OPEN_CONFIRM_GAIN_M = .004   # the finger opening must grow by this much (or reach the open end) to count as opened


def retreat_tolerance(requested_m):
    """How far the measured retreat may fall short of the request and still count: 5 mm, or 10% of the request if larger."""
    return max(.005, .1*float(requested_m))
FINE_DESCENT_M = .03         # final part of a placement descent uses settled 1 cm steps
OK = ('reached', 'completed')

# v0.4.51 (user 2026-11-17: "in receipts always report the most accurate value, measured or estimated, whatever the
# confidence; whether it is acceptable is for the model to judge"). Lengths are given to 1 micrometre, angles to 0.0001
# degree; each added number has a sibling <name>_source saying what it was measured from or how it was estimated.
M_DECIMALS = 6
DEG_DECIMALS = 4
EE_READING = 'measured: robot end-effector reading (proprioception)'
FINGER_READING = 'measured: robot finger joint readings (sum of the two finger displacements)'
CLEARANCE_STOP_BAND_M = .0015   # the descent ends as reached_clearance when the controlled point is this close above the floor
DESCENT_LIMIT_M = .6
DESCENT_STEP_CAP = 60
POINTING_DOWN_LIMIT = -.5       # approach axis world z must be below this


def m(value):
    """A length in metres to 1 micrometre; 'unknown' when there is no number."""
    try: return round(float(value), M_DECIMALS)
    except (TypeError, ValueError): return 'unknown'


def deg(radians):
    try: return round(math.degrees(float(radians)), DEG_DECIMALS)
    except (TypeError, ValueError): return 'unknown'


def mm(value):
    """A length for a sentence: millimetres with three decimals, or 'unknown'."""
    return f'{float(value)*1000:.3f} mm' if isinstance(value, (int, float)) and not isinstance(value, bool) else 'unknown'


def quat_angle_deg(a, b):
    """Angle between two measured orientations (xyzw), degrees."""
    return deg((Rotation.from_quat(a).inv()*Rotation.from_quat(b)).magnitude())


def pose_numbers(inner, arms):
    """Per arm: the receipt's measured position and orientation error to the commanded target, or 'unknown'."""
    out = {}
    for arm in arms:
        e = (((inner or {}).get('arms') or {}).get(arm) or {}).get('pose_error')
        e = e if isinstance(e, dict) else {}
        out[arm] = {'position_error_m': m(e.get('translation_m')), 'rotation_error_deg': deg(e.get('orientation_rad'))}
    return out


def pose_text(numbers):
    if not numbers: return 'measured position error to the commanded target unknown (no target arm in the request)'
    return '; '.join(f'{arm} measured position error to the commanded target {mm(n["position_error_m"])}, orientation error '
                     + (f'{n["rotation_error_deg"]:.4f} deg' if isinstance(n['rotation_error_deg'], float) else 'unknown')
                     for arm, n in numbers.items())
RECOVER_WINDOWS = 3
PHYSICAL = ('move_pose', 'move_to', 'rotate_wrist', 'rotate_pitch', 'recover_pose', 'wait_ticks', 'set_gripper',
            'surface_pinch', 'grasp_execute')
COMPOSITES = ('grasp_and_verify', 'carry_to', 'place_and_release', 'end_turn')


def is_composite(config):
    return config.get('toolset') == 'composite' or config.get('harness_version') == 'v2'


def notes(names, line=False, atomic=False):
    """Policy-manual paragraph describing exactly the active tool behaviours."""
    if atomic:
        parts = ['Action results are returned directly; action_query and action_cancel are not provided.',
                 'Repeating an identical gripper command with no motion in between is a no_op.']
        if 'end_turn' in names:
            parts.append('end_turn returns both arms home and advances physics until the scripted opponent finishes its move.')
        return ' '.join(parts)
    parts = ['Composite tool set:']
    if 'grasp_and_verify' in names:
        parts.append('grasp_and_verify closes, lifts in short steps, holds, and reports a grip_state from the measured fingers '
                     '(holding / thin_or_uncertain / empty); it keeps the gripper closed unless you set reopen_if_empty.')
    if 'carry_to' in names:
        parts.append(('carry_to moves a held object gently: one straight translation at reduced speed, orientation unchanged'
                      + guide('; use it instead of move_to/move_pose when holding something') if line else
                      'carry_to moves a held object gently: a straight translation in 2 cm steps with a settle tick each, orientation '
                      'unchanged' + guide('; use it instead of one long move_to/move_pose when holding something'))
                     + '. Its result gives the measured end point and the error to position_m per axis.')
    if 'place_and_release' in names:
        parts.append('place_and_release moves the fingertip above a point, descends until contact or a clearance above the support '
                     'you estimate, opens and retreats; if it cannot get above the point or the descent fails it does NOT open '
                     '(gripper_opened=false, object still held). gripper_opened and retreated are measured (finger opening, height '
                     'gained); the arm retreats only when the fingers opened. Whether the object left the fingers is not measured.')
    if 'end_turn' in names:
        parts.append('end_turn returns both arms home and advances physics until the scripted opponent finishes its move.')
    parts.append('Repeating an identical gripper command with no motion in between is a no-op.')
    if 'reach_map' in names:
        parts.append(f'Identical reach_map calls in an unchanged state return the cached answer; at most {REACH_PER_STATE_FAST if line else REACH_PER_STATE} distinct '
                     'reach_map calls between motions.')
    if line:
        parts.append('After a move that stopped part-way or could not start, the remaining tool calls of that round are skipped so you '
                     'can re-plan from the measured state (inside run_program your program decides instead). recover_pose continues '
                     'by itself while the arm is still on its way home. Returning home costs control ticks (roughly 20 to 45 from a '
                     'far pose; recover_pose reports its estimate and the ticks that were left as recover_cost)'
                     + guide(': compare with remaining_native_control_ticks in the latest observation') + '. '
                     'Action results are returned directly; action_query and action_cancel are not provided.')
    else:
        parts.append(f'A single-arm translation of at most {int(DEGRADE_MAX_M*100)} cm that fails planning before moving is retried at '
                     '66% and 40% of the displacement (reported as auto_degraded). After a move that failed to plan or was shortened, '
                     'the remaining tool calls of that round are skipped so you can re-plan from the measured state. '
                     'Action results are returned directly; action_query and action_cancel are not provided.')
    return ' '.join(parts)


def definitions(definition, interactive):
    arm = {'type': 'string', 'enum': ['left', 'right']}
    defs = [
        definition('grasp_and_verify', 'Composite: close the named gripper at its current pose, lift straight up by lift_m in short '
                   'steps (stops early if a step cannot be planned), hold hold_ticks, then report measured finger positions and '
                   'grip_state: "holding" (jaws stopped clearly open), "thin_or_uncertain" (jaws nearly closed: a thin item such as a '
                   'coin or card, or nothing) or "empty" (jaws fully closed, or jaws that stopped open only because an earlier stalled close left their drive there and '
                   'nothing resists them now). The gripper stays closed unless reopen_if_empty is true '
                   'and grip_state is "empty". grip_state is not proof of a grasp' + guide('; verify following from fresh RGB-D') + '.',
                   {'arm': arm, 'lift_m': {'type': 'number', 'minimum': .01, 'maximum': .12},
                    'hold_ticks': {'type': 'integer', 'minimum': 0, 'maximum': 20},
                    'reopen_if_empty': {'type': 'boolean', 'description': 'Default false.'}}, ['arm']),
        definition('carry_to', 'Composite: gentle straight-line translation of one arm to position_m (controlled point, world metres) '
                   'with the current orientation, at reduced speed, for carrying a held object. Stops where a step cannot be planned '
                   'or executed; the gripper is not changed. Result: end_m (measured end point), error_xyz_m (position_m minus end_m, '
                   'per world axis), remaining_m (the length of that error), failed_step / stop_reason when a step stopped. reached is '
                   'true only when every step executed and remaining_m is within accept_error_m.'
                   + guide(' Whether an error matters is your decision: correct it now, fold it into the next move, or accept it.'),
                   {'arm': arm, 'position_m': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 3, 'maxItems': 3},
                    'accept_error_m': {'type': 'number', 'minimum': .002, 'maximum': .05,
                                       'description': f'Largest end-point error you accept as reached. Default {ABOVE_TOLERANCE_M:g}.'}},
                   ['arm', 'position_m']),
        definition('place_and_release', 'Composite: keep the current gripper orientation, carry gently so the fingertip (or the controlled '
                   'point, see target_point) is above target_xy at the current height, descend until contact (controller stall, or '
                   'measured height still lagging the command after settling) or until the held object bottom is clearance_m above '
                   'support_surface_z_m, open the gripper, then retreat up by retreat_m. support_surface_z_m is your own estimate of '
                   'the surface under the release point; held_below_fingertip_m is your estimate of how far the held object extends '
                   'below the fingertips. If the arm cannot get above target_xy, the gripper does not point downward, a descent '
                   'step fails for a reason other than contact, or contact comes more than max_contact_above_floor_m (default 0.03) above '
                   'the place height, nothing is opened (gripper_opened=false, object still held). gripper_opened is true when the measured '
                   'finger opening grew after the open command; the arm retreats only then. retreated is true only when the retreat move '
                   'finished and the measured height gained is within retreat_tolerance_m of retreat_m (5 mm, or 10% of retreat_m '
                   'if larger); retreat_measured_m, retreat_shortfall_m and retreat_move_status give the numbers. Whether the object left the fingers, and where it is now, is not measured'
                   + guide(': judge it from fresh RGB-D') + '.',
                   {'arm': arm, 'target_xy': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 2, 'maxItems': 2},
                    'support_surface_z_m': {'type': 'number'},
                    'max_contact_above_floor_m': {'type': 'number', 'minimum': 0, 'maximum': .3, 'description': 'Contact higher than this above the computed place height keeps the object held instead of releasing. Default 0.03.'},
                    'target_point': {'type': 'string', 'enum': ['fingertip', 'controlled_point'], 'description': 'Which point is placed above target_xy. Default fingertip.'},
                    'fingertip_offset_m': {'type': 'number', 'minimum': -.05, 'maximum': .3,
                                           'description': 'Optional: controlled point to fingertip along the approach axis; default is this robot\'s manual value.'},
                    'clearance_m': {'type': 'number', 'minimum': 0, 'maximum': .05},
                    'held_below_fingertip_m': {'type': 'number', 'minimum': 0, 'maximum': .2},
                    'retreat_m': {'type': 'number', 'minimum': .02, 'maximum': .15}},
                   ['arm', 'target_xy', 'support_surface_z_m'])]
    if interactive:
        defs.append(definition('end_turn', 'Interactive tasks: return both arms to their episode-start poses, then advance physics '
                               'until the scripted opponent/support arm finishes any move it starts (bounded).',
                               {'max_ticks': {'type': 'integer', 'minimum': 20, 'maximum': 600}}))
    return defs


def parts(out):
    res = (out or {}).get('action_result') or {}
    return res, (res.get('result') or {})


def status(out):
    res, inner = parts(out)
    return {'action_id': res.get('action_id'), 'execution_status': inner.get('execution_status') or res.get('state'),
            'failure_code': inner.get('failure_code') or (res.get('error') or {}).get('code'),
            'physics_steps': res.get('executed_physics_steps')}


def moved(res):
    """True / False when the action result says whether physics advanced; None when its step count is 'unknown' (v0.4.50,
    Codex review of v0.4.49, item 06: the action channel writes 'unknown' when the physics clock could not be read, and
    comparing that with 0 raised TypeError, so the model lost the failed action's id and terminal state)."""
    steps = (res or {}).get('executed_physics_steps')
    if steps is None: return False
    if isinstance(steps, bool) or not isinstance(steps, (int, float)): return None
    return steps > 0


def planning_failure(code):
    code = str(code or '')
    return code.startswith('ik_failed') or 'branch_jump' in code or code.startswith('plan') or code.startswith('workspace') \
        or code.startswith('line_')


class PrimitiveDispatch:
    """Shared primitive dispatch across atomic and legacy_composite skill modes."""
    def __init__(self, tools):
        self.t = tools
        self.s = tools.session
        self.p = getattr(tools, 'profile', None) or {}
        self.gen = 0
        self.last_grip = {}
        self.reach_cache = {}
        self.reach_count = 0
        self.line = bool(tools.session.config.get('line_motion'))
        self.interrupt_round = None  # set when the rest of a round should not run open-loop

    # -- bookkeeping ---------------------------------------------------------
    def bump(self):
        self.gen += 1
        self.reach_cache.clear()
        self.reach_count = 0

    def _lazy(self):
        return self.t.lazy_publish() if hasattr(self.t, 'lazy_publish') else nullcontext()

    def _obs_id(self):
        if getattr(self.t, '_lazy_publish_depth', 0) == 1 and getattr(self.t, '_lazy_dirty', False) and hasattr(self.t, '_flush_lazy_publish'):
            self.t._flush_lazy_publish()
        return self.t.publisher.current['observation_id']

    def ee(self, arm):
        return self.s.backend.proprioception()['end_effectors'][arm]

    def finger_sum(self, arm):
        fingers = self.ee(arm).get('gripper_finger_qpos')
        if fingers is None: return 'unknown'
        return m(sum(abs(float(x)) for x in fingers))

    def raw(self, name, args):
        """Call the underlying tool (no retry wrapper), keeping generation and gripper bookkeeping."""
        try:
            out = self.t._invoke_inner(name, args)
        finally:
            if name in PHYSICAL:
                self.bump()  # an exception may follow partial physical execution
        if name == 'set_gripper':
            res, _ = parts(out)
            if moved(res) is True and res.get('state') == 'completed':
                # v0.4.22 (Codex review E2): an open that did not reach its target is not remembered, so asking again is
                # dispatched instead of answered with no_op. A close that stops on an object stays remembered as before.
                confirmed = (res.get('result') or {}).get('execution_status') in OK
                for arm, value in (args.get('targets') or {}).items():
                    if value and (confirmed or value != 'open'): self.last_grip[arm] = (value, self.gen)
        return out

    def stage(self, stages, label, name, args):
        try:
            st = status(self.raw(name, args))
        except Exception as exc:
            st = {'action_id': None, 'execution_status': 'refused', 'failure_code': str(getattr(exc, 'code', type(exc).__name__)),
                  'physics_steps': 0}
        stages.append({'stage': label, **st})
        return st

    # -- shared primitive wrappers -------------------------------------------
    def set_gripper(self, args):
        targets = {k: v for k, v in (args.get('targets') or {}).items() if v}
        fresh = {k: v for k, v in targets.items() if self.last_grip.get(k) != (v, self.gen)}
        if targets and not fresh:
            return {'no_op': True, 'reason': 'identical gripper command already applied with no motion since; fingers unchanged',
                    'measured': {a: self.ee(a).get('gripper_finger_qpos') for a in targets},
                    'measured_finger_sum_m': {a: self.finger_sum(a) for a in targets}, 'measured_finger_sum_m_source': FINGER_READING,
                    'physics_advanced': False}
        return self.raw('set_gripper', dict(args, targets=fresh) if fresh != targets else args)

    def reach_map(self, args):
        key = json.dumps(args, sort_keys=True)
        if key in self.reach_cache:
            return dict(self.reach_cache[key], cached=True, note='identical query in an unchanged state; cached answer')
        limit = REACH_PER_STATE_FAST if self.line else REACH_PER_STATE
        if self.reach_count >= limit:
            return {'refused': True, 'reason': f'{limit} distinct reach_map queries already made since the last motion; '
                    'act on the existing answers or move first', 'physics_advanced': False,
                    'answers_you_already_have': [json.loads(k) for k in list(self.reach_cache)[-limit:]]}
        out = self.raw('reach_map', args)
        self.reach_count += 1; self.reach_cache[key] = deepcopy(out)
        return out

    def move(self, name, args):
        out = self.raw(name, args)
        res, inner = parts(out); code = inner.get('failure_code')
        arms = [a for a, t in (args.get('targets') or {}).items() if t]
        if str(code or '').startswith('line_'):
            # v0.4 line executor: it already executed as much of the straight segment as could be planned and says what stopped it.
            # v0.4.51: the sentence also carries the receipt's measured error to the commanded target and the executed fraction.
            lm = inner.get('line_motion') if isinstance(inner.get('line_motion'), dict) else {}
            fraction = (lm.get('executed') or {}).get('stream_fraction') if isinstance(lm.get('executed'), dict) else None
            numbers = pose_text(pose_numbers(inner, arms)) + '; executed fraction of the streamed path ' + (
                f'{float(fraction):.3f}' if isinstance(fraction, (int, float)) else 'unknown')
            self.interrupt_round = (f'{name} stopped part-way along its straight path ({code}); {numbers}' if moved(res) is not False
                                    else f'{name} could not start along its straight path ({code}); nothing moved; {numbers}')
            return out
        if not planning_failure(code) or moved(res) is not False:
            return out
        out = dict(out)
        scaled_ok, reason = self.degradable(name, args)
        if not scaled_ok:
            out['auto_degraded'] = {'applied_fraction': None, 'attempts': [], 'reason': reason}
            self.interrupt_round = f'{name} failed planning ({code}); nothing moved'
            return out
        tried = []
        for f in DEGRADE_FRACTIONS:
            again = self.raw(name, self.scale(name, args, f))
            r2, i2 = parts(again)
            tried.append({'fraction': f, 'execution_status': i2.get('execution_status'), 'failure_code': i2.get('failure_code')})
            if moved(r2) is None:
                # the shorter retry failed and its step count is unknown: no further retry, its result goes to the model as it is
                again = dict(again)
                again['auto_degraded'] = {'original_failure': code, 'attempts': tried, 'applied_fraction': None}
                self.interrupt_round = f'{name} failed planning ({code}); a shorter retry failed and whether it moved is unknown'
                return again
            if moved(r2):
                again = dict(again)
                again['auto_degraded'] = {'original_failure': code, 'attempts': tried, 'applied_fraction': f,
                                          'note': 'the full displacement could not be planned; this shorter displacement was executed instead'}
                self.interrupt_round = f'{name} was shortened to {int(f*100)}% of the requested displacement'
                return again
        out['auto_degraded'] = {'original_failure': code, 'attempts': tried, 'applied_fraction': None}
        self.interrupt_round = f'{name} failed planning ({code}); nothing moved'
        return out

    def recover(self, args):
        """recover_pose, continued while its fixed tick window ends with the arm still on its way (v0.4).

        A long way home (for example joint6 unwinding 3 rad) does not fit one window; v0.3.3 reported
        native_action_budget_exhausted nine times in six runs and the policy spent a round re-sending it.
        """
        cost = self.recover_cost(args)
        detours = self.clear_way_home(args) if self.line else None
        out = self.raw('recover_pose', args); windows = 1
        while windows < RECOVER_WINDOWS:
            res, inner = parts(out)
            if inner.get('failure_code') != 'native_action_budget_exhausted' or moved(res) is not True: break
            out = self.raw('recover_pose', args); windows += 1
        if detours and isinstance(out, dict): out = dict(out, wrist_detour_before_recover=detours)
        if windows > 1 and isinstance(out, dict):
            out = dict(out, recover_windows=windows, recover_note='continued automatically: the previous window ended while the arm was still moving')
        if cost and isinstance(out, dict): out = dict(out, recover_cost=cost)
        return out

    def recover_cost(self, args):
        """Control ticks the way home is expected to take, next to the ticks left before it started (v0.4.20).

        In sensor-memory-A a policy with 54 ticks left started recover_pose home; it needed more, and the episode ended
        with the arms on their way. The estimate uses this robot's measured recovery rate (profile motion.recover_rad_per_tick,
        from this harness's own action receipts); without that number it is reported as unknown, not guessed.
        """
        try:
            travel = {}
            for arm, target in (args.get('targets') or {}).items():
                home_fn = getattr(self.s.backend, 'home', None)
                home = (home_fn(arm) or {}).get('joints') if (target == 'home' and callable(home_fn)) else None
                now = self.ee(arm).get('arm_joint_qpos')
                if home is None or now is None: continue
                travel[arm] = max(abs(float(a) - float(b)) for a, b in zip(now, home))
            if not travel: return None
            try: left = int(self.s.backend.budget().ticks_left)
            except Exception: left = 'unknown'
            far = max(travel.values()); rate = (self.p.get('motion') or {}).get('recover_rad_per_tick')
            estimate = 'unknown' if not rate else int(math.ceil(far / float(rate))) + 1
            cost = {'largest_joint_travel_rad': round(far, 6), 'estimated_ticks': estimate, 'ticks_left_before': left,
                    'largest_joint_travel_rad_source': 'measured: robot joint readings against the stored start joints',
                    'recover_rad_per_tick': float(rate) if rate else 'unknown',
                    'estimated_ticks_source': 'estimated: largest joint travel / recover_rad_per_tick, rounded up, plus 1',
                    'basis': 'largest joint travel to the stored start joints / this robot\'s measured recovery rate; a wrist detour adds more'}
            if isinstance(estimate, int) and isinstance(left, int) and estimate > left:
                cost['warning'] = ('fewer control ticks were left than the way home is estimated to need; when the ticks run out the '
                                   'episode ends with the arms where they are')
            return cost
        except Exception as exc:
            return {'estimated_ticks': 'unknown', 'error': repr(exc)[:160]}

    def clear_way_home(self, args):
        """recover_pose drives one straight joint line. When the robot's own screen refuses that line (wrist against forearm),
        go to the stored joints by the forearm-roll detour first; the stock recovery then only confirms arrival (v0.4.4)."""
        backend = self.s.backend
        home_fn = getattr(backend, 'home', None)
        if not callable(home_fn):
            return None
        clear_fn = getattr(getattr(backend, 'motion', None), 'clear_goal_joints', None)
        done = {}
        for arm, target in (args.get('targets') or {}).items():
            try:
                home = home_fn(arm) if target == 'home' else None   # T2 step 9: the stored start state, from the backend
                if home is None: continue
                kin = backend.kinematics()                          # T2 step 10: robot-only screen through the handle
                goal = [float(v) for v in home['joints']]; pose = [float(v) for v in home['pose']]
                now = [float(v) for v in kin.measured_joints(arm)]
                if max(abs(a - b) for a, b in zip(now, goal)) < .02: continue
                screen, _ = kin.path_screen(arm)
                evidence = screen(now, goal)
                if evidence.get('status') == 'clear': continue
                backend.motion.set_goal_joints(arm, goal)
                st = status(self.raw('move_pose', {'targets': {arm: {'position_mode': 'absolute', 'position_m': pose[:3],
                            'orientation_mode': 'absolute_quaternion', 'orientation_xyzw': pose[3:], 'interaction': 'free_space'}}}))
                done[arm] = {'straight_joint_line': evidence.get('status'), 'limiting_pair': evidence.get('limiting_pair'),
                             'straight_joint_line_min_clearance_m': m(evidence.get('min_clearance_m')),
                             'straight_joint_line_min_clearance_m_source': 'estimated: robot self-collision model on the straight joint line '
                                                                           'from the measured joints to the stored start joints',
                             'detour_status': st.get('execution_status'), 'detour_code': st.get('failure_code')}
            except Exception as exc:
                done[arm] = {'error': repr(exc)[:200]}
            finally:
                if callable(clear_fn):
                    clear_fn(arm)
        return done or None

    def degradable(self, name, args):
        targets = {a: t for a, t in (args.get('targets') or {}).items() if t}
        if len(targets) != 1: return False, 'only single-arm moves are retried shorter'
        arm, tgt = next(iter(targets.items()))
        if name != 'move_to' and tgt.get('orientation_mode', 'hold_current') != 'hold_current':
            return False, 'only pure translations are retried shorter'
        cur = np.array(self.ee(arm)['pose_xyz_xyzw'][:3])
        if name == 'move_to' or tgt.get('position_mode') == 'absolute':
            dist = float(np.linalg.norm(np.array(tgt['position_m'], float) - cur))
        elif tgt.get('position_mode') == 'delta' and tgt.get('position_frame', 'world') == 'world':
            dist = float(np.linalg.norm(tgt['translation_m']))
        else:
            return False, 'only world-frame translations are retried shorter'
        if dist > DEGRADE_MAX_M: return False, f'displacement {dist:.3f} m exceeds the {DEGRADE_MAX_M} m retry limit'
        return True, None

    def scale(self, name, args, f):
        arm, tgt = next((a, deepcopy(t)) for a, t in args['targets'].items() if t)
        cur = np.array(self.ee(arm)['pose_xyz_xyzw'][:3])
        if name == 'move_to' or tgt.get('position_mode') == 'absolute':
            tgt['position_m'] = (cur + f*(np.array(tgt['position_m'], float) - cur)).round(5).tolist()
        else:
            tgt['translation_m'] = (np.array(tgt['translation_m'], float)*f).round(5).tolist()
        return dict(args, targets={arm: tgt})

    def end_turn(self, a):
        with self._lazy():
            out = run_end_turn(self.t, a, raw_fn=self.raw, stage_fn=self.stage)
        out['observation_id'] = self._obs_id()
        return out

    def invoke(self, name, arguments):
        if name == 'reach_map': return self.reach_map(arguments)
        if name == 'set_gripper': return self.set_gripper(arguments)
        if name in ('move_pose', 'move_to'): return self.move(name, arguments)
        if name == 'recover_pose': return self.recover(arguments)
        if name == 'end_turn': return self.t.project(self.end_turn(arguments))
        return self.raw(name, arguments)


class Composite(PrimitiveDispatch):
    def __init__(self, tools):
        super().__init__(tools)

    def _elbow_hull_clearance_m(self, arm):
        """Query link3/link5 convex-hull clearance via backend kinematics; None when unsupported."""
        try:
            kin = self.s.backend.kinematics()
            model = kin.self_model(arm)
            hull_fn = getattr(model, '_hull_clearance', None)
            if callable(hull_fn):
                q = kin.measured_joints(arm)
                return float(hull_fn(tuple(float(v) for v in q)))
        except Exception:
            return None
        return None

    def _finger_excess_m(self, arm):
        """Return finger excess over latched drive target in metres if reported, else None."""
        g = self.p['gripper']
        top = g.get('finger_joint_range_m')
        span = 2 * float(top[1]) if top else None
        e = self.ee(arm)
        fb = e.get('gripper_feedback') or {}
        direct = e.get('finger_excess_over_drive_target_m')
        if direct is None:
            direct = fb.get('finger_excess_over_drive_target_m')
        if direct is None:
            cur = getattr(self.t.publisher, 'current', None)
            cf = (cur.get('controller_feedback') or {}) if isinstance(cur, dict) else {}
            arm_cf = cf.get(arm) if isinstance(cf.get(arm), dict) else cf
            if isinstance(arm_cf, dict):
                direct = arm_cf.get('finger_excess_over_drive_target_m')
        if isinstance(direct, (int, float)) and not isinstance(direct, bool):
            return float(direct)
        drive = fb.get('drive_target_opening_normalized')
        measured = fb.get('measured_opening_normalized', e.get('gripper'))
        if span is not None and drive is not None and measured is not None:
            return (float(measured) - float(drive)) * span
        return None

    def offered(self, name):
        """Whether this run's tool list has the tool (texts name a tool only when the policy can call it)."""
        registry = getattr(self.t, 'registry', None)
        return registry is not None and name in registry.names()

    def gentle(self):
        """Half speed for the line executor while a held object is moved (T2 step 9: a declared option, restored on exit)."""
        from contextlib import nullcontext
        return self.s.backend.motion.slowed(.5) if self.line else nullcontext()

    def vertical(self, stages, label, arm, distance):
        """Straight vertical move in short steps to absolute heights from the starting pose; returns the height gained so far.

        v0.3.1: each step targets start height + cumulative distance. v0.3.0 used delta steps from the measured pose,
        which lags the command at the end of an action, so a lift lost several mm per step (calibration 2026-11-09).
        """
        p0 = [float(x) for x in self.ee(arm)['pose_xyz_xyzw'][:3]]; step = float(self.p['motion']['max_step_m']); done = 0.; total = float(distance)
        if self.line: step = abs(total) + 1.  # one streamed straight move; the executor keeps whatever part it can do
        with self.gentle():
            while abs(total - done) > 1e-4:
                d = math.copysign(min(step, abs(total - done)), total)
                st = self.stage(stages, label, 'move_pose', {'targets': {arm: {'position_mode': 'absolute',
                                'position_m': [round(p0[0], 5), round(p0[1], 5), round(p0[2] + done + d, 5)],
                                'orientation_mode': 'hold_current', 'interaction': 'precision'}}})
                if st['execution_status'] not in OK: break
                done += d
        return self.ee(arm)['pose_xyz_xyzw'][2] - p0[2]

    def carry(self, stages, label, arm, target):
        """Gentle straight translation: short local steps with a settle tick each. Returns the remaining distance."""
        step = float(self.p['motion']['max_step_m']); settle = int(self.p['motion']['settle_ticks']); target = np.array(target, float)
        if self.line:
            # v0.4: one gentle streamed straight move instead of 2 cm actions (each action costs an observation publish).
            with self.gentle():
                self.stage(stages, label, 'move_pose', {'targets': {arm: {'position_mode': 'absolute', 'position_m': target.round(5).tolist(),
                           'orientation_mode': 'hold_current', 'interaction': 'precision'}}})
            # v0.4.23 (Codex review R5): the settle wait is a stage of its own. Its result used to be dropped, so a wait that
            # was cancelled or failed after the move left carry_to reporting reached=true.
            self.stage(stages, 'settle', 'wait_ticks', {'ticks': settle})
            return float(np.linalg.norm(target - np.array(self.ee(arm)['pose_xyz_xyzw'][:3])))
        for _ in range(200):
            cur = np.array(self.ee(arm)['pose_xyz_xyzw'][:3]); delta = target - cur; dist = float(np.linalg.norm(delta))
            if dist < 2e-3: break
            nxt = target if dist <= step else cur + delta/dist*step
            st = self.stage(stages, label, 'move_pose', {'targets': {arm: {'position_mode': 'absolute', 'position_m': nxt.round(5).tolist(),
                            'orientation_mode': 'hold_current', 'interaction': 'precision'}}})
            if st['execution_status'] not in OK: break
            if self.stage(stages, 'settle', 'wait_ticks', {'ticks': settle})['execution_status'] not in OK: break
            if float(np.linalg.norm(target - np.array(self.ee(arm)['pose_xyz_xyzw'][:3]))) > dist - 1e-3: break  # no progress
        return float(np.linalg.norm(target - np.array(self.ee(arm)['pose_xyz_xyzw'][:3])))

    # -- composite tools -------------------------------------------------------
    def carry_to(self, a):
        arm = a['arm']; stages = []; pose_start = list(self.ee(arm)['pose_xyz_xyzw']); start = pose_start[:3]
        with self._lazy():
            left = self.carry(stages, 'carry', arm, a['position_m'])
        failed = next((s for s in stages if s['execution_status'] not in OK), None)
        accept = float(a.get('accept_error_m', ABOVE_TOLERANCE_M))
        within = left <= accept
        # v0.4.20: reached also needs every step to have executed. Before, a move cut short by the robot's own collision
        # screen 11-14 mm from the target came back as reached=true next to a failed_step (three cases in sensor-memory-A).
        ok = within and failed is None
        # v0.4.29: the reason says which of the two happened. A move that finished normally 2.1 mm from the target with 2 mm
        # accepted used to be reported as "stopped before its target" (deposit_coin/formal-63847329 round 5).
        # v0.4.51 (user 2026-11-17): the sentence states the numbers; it no longer says "outside the accepted".
        if not ok: self.interrupt_round = (f'carry_to stopped before its target; measured end point {mm(left)} from position_m'
                                           if failed is not None else
                                           f'carry_to finished its move {mm(left)} from position_m (accept_error_m {mm(accept)})')
        pose_end = self.ee(arm)['pose_xyz_xyzw']; end = [float(x) for x in pose_end[:3]]
        # v0.4.22 (user 2026-11-13): report the error itself, per axis, and let the policy say how much of it is acceptable.
        merged = {'steps': sum(s['stage'] == 'carry' for s in stages), 'failed_step': failed, 'within_tolerance': within, 'tolerance_m': accept,
                  'error_xyz_m': [m(float(t) - e) for t, e in zip(a['position_m'], end)],
                  'error_xyz_m_source': EE_READING + ' at the end, subtracted from position_m',
                  'travelled_m': m(np.linalg.norm(np.array(end) - np.array(start, float))),
                  'orientation_change_deg': quat_angle_deg(pose_start[3:], pose_end[3:]),
                  'orientation_change_deg_source': EE_READING + ', orientation at the start against orientation at the end'}
        if failed is not None: merged['stop_reason'] = str(failed.get('failure_code') or failed.get('execution_status'))
        return {'arm': arm, 'stages': stages, 'reached': ok, 'remaining_m': m(left), 'remaining_m_source': EE_READING + ' at the end, distance to position_m',
                'start_m': [m(x) for x in start], 'end_m': [m(x) for x in end], **merged,
                'finger_qpos_m': [float(x) for x in self.ee(arm).get('gripper_finger_qpos', [])],
                'finger_sum_m': self.finger_sum(arm), 'finger_sum_m_source': FINGER_READING,
                'claim_boundary': 'measured arm motion only' + guide('; verify from fresh RGB-D that the object is still held'),
                'observation_id': self._obs_id()}

    def grasp_and_verify(self, a):
        arm = a['arm']; lift = float(a.get('lift_m', .04)); hold = int(a.get('hold_ticks', 8)); stages = []
        base = {'arm': arm, 'stages': stages,
                'claim_boundary': 'grip_state comes from measured finger joints after closing and lifting; it is not proof of a grasp'
                                  + guide(' — verify the object left its support and follows the gripper in fresh RGB-D')}
        with self._lazy():
            st = self.stage(stages, 'close', 'set_gripper', {'targets': {arm: 'close'}})
            if st['execution_status'] in ('refused', 'failed', 'cancelled'):
                total = self.finger_sum(arm)
                self.interrupt_round = f'grasp_and_verify could not close the gripper; close stage {st["execution_status"]}, measured finger sum {mm(total)}'
                return {**base, 'aborted_at': 'close', 'grip_state': None,
                        'finger_qpos_m': [float(x) for x in self.ee(arm).get('gripper_finger_qpos', [])], 'finger_sum_m': total,
                        'finger_sum_m_source': FINGER_READING, 'observation_id': self._obs_id()}
            z0 = self.ee(arm)['pose_xyz_xyzw'][2]
            self.vertical(stages, 'lift', arm, lift)
            # Finger joints keep settling for a few ticks after the close action; a robot profile may require a minimum wait before reading.
            hold = max(hold, int(self.p['gripper'].get('read_settle_ticks', 0)))
            if hold: self.stage(stages, 'hold', 'wait_ticks', {'ticks': hold})
            gained = self.ee(arm)['pose_xyz_xyzw'][2] - z0
            fingers = [float(x) for x in self.ee(arm).get('gripper_finger_qpos', [])]
            state, gap = self.p.grip_state(fingers)
            g = self.p['gripper']; width = None; resistance = {}
            # A close that stalls leaves the finger drive target part-way open. If the object then escapes, the fingers travel to that target
            # and stop there: an open reading with nothing between the jaws. A real hold keeps the fingers measurably above the target.
            e = self.ee(arm); fb = e.get('gripper_feedback') or {}; margin = g.get('unresisted_margin_normalized')
            drive = fb.get('drive_target_opening_normalized'); measured = fb.get('measured_opening_normalized', e.get('gripper'))
            if margin is not None and drive is not None and measured is not None:
                excess = float(measured) - float(drive); span = 2*float(g['finger_joint_range_m'][1])
                resistance = {'finger_excess_over_drive_target_m': m(excess*span), 'fingers_resisted': excess >= float(margin),
                              'finger_excess_over_drive_target_m_source': 'measured: gripper opening reading minus the drive target the '
                                                                           'gripper reports, times the full finger span',
                              'unresisted_margin_m': m(float(margin)*span)}
                if state != 'empty' and excess < float(margin):  # (unchanged rule; the numbers above are reported in every case)
                    state = 'empty'
                    resistance['grip_state_basis'] = ('the fingers closed freely to the drive target left by the stalled close and stopped there; '
                                                      'nothing is holding them open')
            elif margin is not None:
                # the robot has this check but a reading was missing: say so instead of leaving the keys out
                resistance = {'finger_excess_over_drive_target_m': 'unknown',
                              'finger_excess_over_drive_target_m_source': 'unknown: the gripper did not report '
                                                                           + ('its drive target' if drive is None else 'its opening')}
            if g.get('width_offset_m') is not None:
                lo, hi = g.get('width_valid_range_m', [0, 1]); w = gap - float(g['width_offset_m'])
                # v0.4.51: the computed number is always given (computed_width_m); width_m keeps its earlier rule.
                width = {'width_m': m(w) if state != 'empty' and lo - 5e-4 <= w <= hi + 1e-3 else None,
                         'computed_width_m': m(w), 'valid_range_m': [float(lo), float(hi)],
                         'computed_width_m_source': 'estimated: measured finger_sum_m minus width_offset_m',
                         'basis': f'measured finger_sum_m minus {float(g["width_offset_m"])*1000:.1f} mm; valid for {lo*1000:.0f}-{hi*1000:.0f} mm between the jaws '
                                  '(rigid parallel-sided test pieces, this simulated robot); None outside that range or when empty'}
            if state == 'empty' and a.get('reopen_if_empty'):
                self.stage(stages, 'reopen_empty', 'set_gripper', {'targets': {arm: 'open'}})
        return {**base, 'lift_requested_m': lift, 'lift_achieved_m': m(gained),
                'lift_achieved_m_source': EE_READING + ', height after lift and hold minus height before the lift',
                'lift_requested_minus_achieved_m': m(lift - gained),
                'finger_qpos_m': fingers, 'finger_sum_m': m(gap), 'finger_sum_m_source': FINGER_READING,
                'grip_state': state, 'holding_estimate': state != 'empty', **resistance, **({'object_width_estimate': width} if width else {}),
                'thresholds_m': {'empty_below': self.p['gripper']['empty_close_finger_sum_m'], 'holding_from': self.p['gripper']['thin_object_finger_sum_m'],
                                 'calibrated': self.p['gripper']['calibrated']},
                'observation_id': self._obs_id()}

    def place_and_release(self, a):
        arm = a['arm']; tip = float(a.get('fingertip_offset_m', self.p.fingertip)); clear = float(a.get('clearance_m', .004))
        up = float(a.get('retreat_m', .06)); below = float(a.get('held_below_fingertip_m', 0)); motion = self.p['motion']; stages = []
        pose = self.ee(arm)['pose_xyz_xyzw']; approach = Rotation.from_quat(pose[3:]).as_matrix()[:, 0]
        target = np.array(a['target_xy'], float)
        ctrl = target - tip*approach[:2] if a.get('target_point', 'fingertip') == 'fingertip' else target
        base = {'arm': arm, 'stages': stages, 'controlled_point_target_xy': [m(v) for v in ctrl],
                'controlled_point_target_xy_source': 'planned: target_xy minus fingertip_offset_m along the measured approach axis'
                                                     if a.get('target_point', 'fingertip') == 'fingertip' else 'planned: target_xy',
                'approach_axis_world': [m(v) for v in approach]}

        def finger_gap():
            return self.p.grip_state([float(x) for x in self.ee(arm).get('gripper_finger_qpos', [])])

        def abort(reason, **extra):
            # v0.4.51: every abort also gives the measured controlled point and finger gap at that moment.
            now = [m(x) for x in self.ee(arm)['pose_xyz_xyzw'][:3]]; gap_now = m(finger_gap()[1])
            self.interrupt_round = (f'place_and_release aborted: {reason}; measured controlled point {now}, '
                                    f'finger gap {mm(gap_now)}')
            return {**base, 'gripper_opened': False, 'reason': reason, 'gripper_left_as_is': True,
                    'controlled_point_now_m': now, 'controlled_point_now_m_source': EE_READING,
                    'finger_gap_now_m': gap_now, 'finger_gap_now_m_source': FINGER_READING, **extra,
                    'note': 'the gripper was not opened; its command is unchanged',
                    'observation_id': self._obs_id()}

        if approach[2] > POINTING_DOWN_LIMIT:
            return abort('gripper_not_pointing_down', approach_z=m(approach[2]), approach_z_limit=POINTING_DOWN_LIMIT,
                         approach_angle_from_down_deg=deg(math.acos(max(-1., min(1., -float(approach[2]))))),
                         approach_z_source=EE_READING + ', world z of the approach axis')
        state0, gap0 = finger_gap(); watch = state0 != 'empty'
        g_cfg = self.p['gripper']; _margin_norm = g_cfg.get('unresisted_margin_normalized'); _top = g_cfg.get('finger_joint_range_m')
        unresisted_margin_m = (float(_margin_norm) * 2 * float(_top[1])) if (_margin_norm is not None and _top) else None
        excess0 = self._finger_excess_m(arm)
        had_resistance0 = excess0 is not None and unresisted_margin_m is not None and excess0 >= unresisted_margin_m

        def lost():
            if not watch: return None
            state, gap = finger_gap()
            if state == 'empty':
                return {'finger_gap_at_start_m': m(gap0), 'finger_gap_now_m': m(gap), 'grip_state_now': state,
                        'empty_below_finger_sum_m': float(self.p['gripper']['empty_close_finger_sum_m'])}
            if had_resistance0:
                excess_now = self._finger_excess_m(arm)
                if excess_now is not None and excess_now < unresisted_margin_m:
                    return {'finger_gap_at_start_m': m(gap0), 'finger_gap_now_m': m(gap), 'grip_state_now': state,
                            'finger_excess_at_start_m': m(excess0),
                            'finger_excess_over_drive_target_m': m(excess_now),
                            'unresisted_margin_m': m(unresisted_margin_m)}
            return None

        def lost_abort(where, drop):
            look = 'observe / scene_read' if self.offered('scene_read') else 'observe'
            msg = ('the fingers had resistance against an object when this tool started and lost it now (finger excess below unresisted_margin_m). '
                   if drop.get('grip_state_now') != 'empty' else
                   f'the fingers read {state0} when this tool started and read empty now. ')
            return abort('held_object_lost:' + where, **drop,
                         advice=msg + 'Nothing was opened.' + guide(f' Locate the object ({look}) before doing anything else.'))

        with self._lazy():
            self.carry(stages, 'above', arm, [float(ctrl[0]), float(ctrl[1]), float(pose[2])])
            drop = lost()
            if drop: return lost_abort('carry', drop)
            xy_now = np.array(self.ee(arm)['pose_xyz_xyzw'][:2], float); err = float(np.linalg.norm(xy_now - ctrl))
            above = {'xy_error_m': m(err), 'xy_error_per_axis_m': [m(v) for v in (ctrl - xy_now)], 'above_tolerance_m': ABOVE_TOLERANCE_M,
                     'xy_error_m_source': EE_READING + ' after the carry above, against controlled_point_target_xy'}
            if err > ABOVE_TOLERANCE_M:
                return abort('above_not_reached', **above)
            # fingertip z = controlled z + tip * approach_z (approach_z < 0 when pointing down)
            floor = float(a['support_surface_z_m']) + clear + below - tip*approach[2]
            stop = None; settle = int(motion['settle_ticks']); lag_limit = float(motion['contact_lag_m'])
            cz = self.ee(arm)['pose_xyz_xyzw'][2]
            if cz - floor > DESCENT_LIMIT_M: return abort('descent_too_long', distance_m=m(cz - floor), descent_limit_m=DESCENT_LIMIT_M,
                                                          descent_floor_z_m=m(floor))
            for _ in range(DESCENT_STEP_CAP):
                cz = self.ee(arm)['pose_xyz_xyzw'][2]
                if cz <= floor + CLEARANCE_STOP_BAND_M: stop = 'reached_clearance'; break
                fine = cz - floor <= FINE_DESCENT_M + 1e-6
                nz = max(floor, cz - .01) if fine else (floor + FINE_DESCENT_M if self.line else max(floor + FINE_DESCENT_M, cz - 2*float(motion['max_step_m'])))
                st = self.stage(stages, 'descend', 'move_pose', {'targets': {arm: {'position_mode': 'absolute',
                                'position_m': [float(ctrl[0]), float(ctrl[1]), round(float(nz), 5)], 'orientation_mode': 'hold_current',
                                'interaction': 'contact_approach' if fine else 'precision'}}})
                descend_stage = stages[-1]
                drop = lost()
                if drop: return lost_abort('descent', drop)
                if st['execution_status'] in OK:
                    if not fine: continue
                    self.stage(stages, 'settle', 'wait_ticks', {'ticks': settle})
                    lag = self.ee(arm)['pose_xyz_xyzw'][2] - nz
                    if lag > lag_limit:
                        self.stage(stages, 'settle', 'wait_ticks', {'ticks': settle})
                        lag = self.ee(arm)['pose_xyz_xyzw'][2] - nz
                    descend_stage['settled_lag_m'] = m(lag)
                    if lag > lag_limit: stop = 'contact_measured_lag'; break
                elif 'stall' in str(st['failure_code']) or 'contact' in str(st['failure_code']):
                    if 'stall' in str(st['failure_code']):
                        hull_gap = self._elbow_hull_clearance_m(arm)
                        if hull_gap is not None and hull_gap <= 0.0005:
                            try: self.t.channel.hold_measured([arm], gripper=False)
                            except Exception: pass
                            z_now = float(self.ee(arm)['pose_xyz_xyzw'][2])
                            return abort('elbow_self_collision_stalled', elbow_hull_clearance_m=m(hull_gap),
                                         elbow_hull_threshold_m=0.0005, reached_z_m=m(z_now),
                                         descent_floor_z_m=m(floor), height_above_floor_m=m(z_now - floor),
                                         failure_code=str(st['failure_code']))
                    stop = 'contact_controller_stalled'; break
                else:
                    z_now = float(self.ee(arm)['pose_xyz_xyzw'][2])
                    return abort('descent_failed:' + str(st['failure_code']), reached_z_m=m(z_now), descent_floor_z_m=m(floor),
                                 height_above_floor_m=m(z_now - floor))
            if stop is None:
                z_now = float(self.ee(arm)['pose_xyz_xyzw'][2])
                return abort('descent_step_cap', descent_step_cap=DESCENT_STEP_CAP, descent_floor_z_m=m(floor), height_above_floor_m=m(z_now - floor))
            above_floor = float(self.ee(arm)['pose_xyz_xyzw'][2]) - floor
            allowed = float(a.get('max_contact_above_floor_m', .03))
            if stop.startswith('contact') and above_floor > allowed:
                # v0.4.3: touching something this far above where the object should end up is not a placement (v0.4.1 insert_tubes:
                # the tube met the rack top 16 mm beside the hole, was released there and fell over).
                try: self.t.channel.hold_measured([arm], gripper=False)
                except Exception: pass
                return abort('contact_above_expected_floor', stop_reason=stop, stopped_above_floor_m=m(above_floor),
                             max_contact_above_floor_m=allowed, descent_floor_z_m=m(floor),
                             advice='the held object or the gripper touched something before reaching the place height'
                                    + guide(': lift, correct target_xy / tilt, or pass a larger max_contact_above_floor_m if releasing here is intended'))
            if stop.startswith('contact'):
                # Stop pushing: re-command the measured arm pose before opening.
                try: self.t.channel.hold_measured([arm], gripper=False)
                except Exception: pass
            release = np.array(self.ee(arm)['pose_xyz_xyzw'][:3], float)
            state1, gap1 = finger_gap()
            st = self.stage(stages, 'open', 'set_gripper', {'targets': {arm: 'open'}})
            state2, gap2 = finger_gap()
            opened = self.opened(gap1, gap2)
            lags = [s['settled_lag_m'] for s in stages if 'settled_lag_m' in s]; g = self.p['gripper']; top = g.get('finger_joint_range_m')
            facts = {'stop_reason': stop, 'release_controlled_point_m': [m(x) for x in release],
                     'release_fingertip_m': [m(x) for x in release + tip*approach],
                     'release_point_source': EE_READING + '; the fingertip adds fingertip_offset_m along the measured approach axis',
                     **above,
                     'descent_floor_z_m': m(floor), 'stopped_above_floor_m': m(above_floor),
                     'clearance_stop_band_m': CLEARANCE_STOP_BAND_M, 'contact_lag_limit_m': lag_limit,
                     'last_settled_lag_m': lags[-1] if lags else 'unknown',
                     'grip_state_at_start': state0, 'finger_gap_at_start_m': m(gap0),
                     'grip_state_before_open': state1, 'finger_gap_before_open_m': m(gap1),
                     'finger_gap_after_open_m': m(gap2), 'finger_opened_by_m': m(gap2 - gap1), 'finger_gap_source': FINGER_READING,
                     'open_confirm_gain_m': float(g.get('open_confirm_gain_m', OPEN_CONFIRM_GAIN_M)),
                     'open_end_finger_sum_m': m(.9*2*float(top[1])) if top else 'unknown',
                     'open_command_status': str(st['failure_code'] or st['execution_status']),
                     'finger_qpos_m': [float(x) for x in self.ee(arm).get('gripper_finger_qpos', [])], 'retreat_requested_m': m(up)}
            if not opened:
                self.interrupt_round = (f'place_and_release: the gripper did not open; measured finger gap {mm(gap1)} before and '
                                        f'{mm(gap2)} after the open command (open_confirm_gain_m {mm(facts["open_confirm_gain_m"])})')
                return {**base, 'gripper_opened': False, 'reason': 'open_not_confirmed:' + facts['open_command_status'], **facts,
                        'retreated': False, 'retreat_measured_m': m(float(self.ee(arm)['pose_xyz_xyzw'][2]) - float(release[2])),
                        'retreat_measured_m_source': EE_READING + ', height now minus height at the release point (no retreat move was run)',
                        'note': 'the measured finger opening did not grow and the arm did not retreat',
                        'observation_id': self._obs_id()}
            z1 = float(self.ee(arm)['pose_xyz_xyzw'][2]); before = len(stages)
            self.vertical(stages, 'retreat', arm, up)
            gained = float(self.ee(arm)['pose_xyz_xyzw'][2]) - z1
            moves = stages[before:]; move_status = next((str(s.get('failure_code') or s['execution_status']) for s in moves if s['execution_status'] not in OK), None)
            tolerance = retreat_tolerance(up); shortfall = up - gained
            retreated = bool(moves) and move_status is None and shortfall <= tolerance
            if not retreated: self.interrupt_round = (f'place_and_release: the retreat stopped early; measured {mm(gained)} of the '
                                                      f'requested {mm(up)}, retreat move {move_status or "finished"}')
        return {**base, 'gripper_opened': True, 'retreated': retreated, 'retreat_measured_m': m(gained),
                'retreat_measured_m_source': EE_READING + ', height after the retreat minus height before it',
                'retreat_shortfall_m': m(max(0., shortfall)), 'retreat_tolerance_m': m(tolerance),
                'retreat_move_status': move_status or 'finished', **facts,
                'claim_boundary': 'stages executed; gripper_opened is the measured finger opening, not evidence of where the object is'
                                  + guide(': verify the object stays placed in fresh RGB-D'),
                'observation_id': self._obs_id()}

    def opened(self, before, after):
        """Measured: the finger opening grew clearly, or the fingers stand at the open end of their range."""
        g = self.p['gripper']; top = g.get('finger_joint_range_m')
        return bool(after - before >= float(g.get('open_confirm_gain_m', OPEN_CONFIRM_GAIN_M)) or (top and after >= .9*2*float(top[1])))

    # -- dispatch ----------------------------------------------------------------
    def invoke(self, name, arguments):
        if name in COMPOSITES: return self.t.project(getattr(self, name)(arguments))
        return super().invoke(name, arguments)


def run_end_turn(tools, a, *, raw_fn=None, stage_fn=None):
    events = tools.session.backend.task_events(); max_ticks = int((a or {}).get('max_ticks', 400)); stages = []
    raw_call = raw_fn or tools._invoke_inner
    def _stage(label, name, args):
        if stage_fn is not None:
            return stage_fn(stages, label, name, args)
        try:
            st = status(raw_call(name, args))
        except Exception as exc:
            st = {'action_id': None, 'execution_status': 'refused', 'failure_code': str(getattr(exc, 'code', type(exc).__name__)), 'physics_steps': 0}
        stages.append({'stage': label, **st})
        return st
    turns, queue = events.opponent_turns, events.opponent_queue_len
    t0 = turns()
    with (tools.lazy_publish() if hasattr(tools, 'lazy_publish') else nullcontext()):
        _stage('home', 'recover_pose', {'targets': {'left': 'home', 'right': 'home'}})
        used = 0; started = turns() > t0
        while used < max_ticks:
            if not queue() and (started or used >= 60): break
            n = min(20, max_ticks - used)
            _stage('wait', 'wait_ticks', {'ticks': n}); used += n
            started = started or turns() > t0
    if getattr(tools, '_lazy_publish_depth', 0) == 1 and getattr(tools, '_lazy_dirty', False) and hasattr(tools, '_flush_lazy_publish'):
        tools._flush_lazy_publish()
    obs_id = tools.publisher.current['observation_id']
    return {'stages': stages, 'ticks_advanced': used, 'opponent_moved': started, 'opponent_queue_empty': queue() == 0,
            'observation_id': obs_id}
