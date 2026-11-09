"""Harness v2 (2026-11-10): composite tools and step-saving behaviours.

Robot-generic and task/seed-independent. Inputs are the policy's own estimates
from this run's sensors (or scene_truth in oracle configs); outputs are the
robot's own measured execution feedback. Nothing here reads hidden scene
state, except end_turn, which waits for the task's own scripted opponent to
finish moving (an observable turn-taking event in interactive tasks).
"""
import json
from copy import deepcopy

import numpy as np

V2_NOTES = (
    'Harness v2 tools: grasp_and_verify (close, short lift, hold, measured-finger holding estimate; auto-opens if the '
    'jaws closed on nothing), place_and_release (move above a point, descend until contact or a clearance above the '
    'support you specify, open, retreat), and end_turn in interactive tasks. Repeating an identical gripper command '
    'with no motion in between is a no-op. Identical read-only reach_map calls in an unchanged state return the cached '
    'answer; at most 6 distinct reach_map calls per state. A move_pose/move_to that fails IK before any motion is '
    'retried automatically at 66% and 40% of the requested displacement (reported as auto_degraded). Action results '
    'are returned directly, so action_query is not provided.')
REACH_PER_STATE = 6
DEGRADE_FRACTIONS = (.66, .4)
CONTACT_LAG_M = .004  # measured controlled-point height above the command that indicates contact
FINGERTIP = {'b601': .0075, 'arx_x5': .1576}
CLOSED_FINGER_SUM_M = {'b601': .004, 'arx_x5': .004}  # sum of both finger joint positions below this = closed on nothing


def definitions(definition, interactive):
    arm = {'type': 'string', 'enum': ['left', 'right']}
    xyz = {'type': 'array', 'items': {'type': 'number'}, 'minItems': 3, 'maxItems': 3}
    defs = [
        definition('grasp_and_verify', 'Composite: close the named gripper at its current pose, lift straight up by lift_m '
                   '(automatically shortened if IK fails), hold hold_ticks, then report measured finger positions and a '
                   'holding estimate (jaws stopped open = something between them). If the jaws closed fully on nothing the '
                   'gripper is reopened. A holding estimate is not proof of a grasp; verify following from fresh RGB-D.',
                   {'arm': arm, 'lift_m': {'type': 'number', 'minimum': .01, 'maximum': .12},
                    'hold_ticks': {'type': 'integer', 'minimum': 0, 'maximum': 20}}, ['arm']),
        definition('place_and_release', 'Composite: keep the current gripper orientation, move the controlled point above '
                   'target_xy at its current height, descend in 1 cm contact-approach steps until contact (controller stop, or measured height lagging the command by >4 mm) or the '
                   'held object bottom reaches support_surface_z_m + clearance_m (give held_below_fingertip_m), open the gripper, then retreat up by retreat_m. '
                   'support_surface_z_m is your own estimate of the surface height under the release point. Reports each '
                   'stage; verify placement from fresh RGB-D.',
                   {'arm': arm, 'target_xy': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 2, 'maxItems': 2},
                    'support_surface_z_m': {'type': 'number'}, 'fingertip_offset_m': {'type': 'number', 'minimum': -.05, 'maximum': .3,
                    'description': 'Optional: distance from the controlled point to the fingertip along the approach axis; default is this robot\'s manual value.'},
                    'clearance_m': {'type': 'number', 'minimum': 0, 'maximum': .05},
                    'held_below_fingertip_m': {'type': 'number', 'minimum': 0, 'maximum': .2, 'description': 'Your estimate of how far the held object extends below the fingertips (default 0). The descent stops when the object bottom would be clearance_m above the support.'}, 'retreat_m': {'type': 'number', 'minimum': .02, 'maximum': .15}},
                   ['arm', 'target_xy', 'support_surface_z_m'])]
    if interactive:
        defs.append(definition('end_turn', 'Interactive tasks: return both arms to their episode-start poses, then advance '
                               'physics until the scripted opponent/support arm finishes any move it starts (bounded). The '
                               'opponent only moves when it is its turn under the task rules and your arms are back near '
                               'their start poses.', {'max_ticks': {'type': 'integer', 'minimum': 20, 'maximum': 600}}))
    return defs


class V2:
    def __init__(self, tools):
        self.t = tools; self.s = tools.session; self.gen = 0
        self.reach_cache = {}; self.reach_count = 0; self.last_grip = {}
        self.robot = self.s.config.get('robot', 'b601')

    # -- state bookkeeping -------------------------------------------------
    def bump(self):
        self.gen += 1; self.reach_cache.clear(); self.reach_count = 0

    def ee(self, arm):
        return self.s._proprioception()['end_effectors'][arm]

    # -- wrappers around existing tools ------------------------------------
    def reach_map(self, args, call):
        key = json.dumps(args, sort_keys=True)
        if key in self.reach_cache:
            return dict(self.reach_cache[key], cached=True, note='identical query in an unchanged state; cached answer')
        if self.reach_count >= REACH_PER_STATE:
            return {'refused': True, 'reason': f'{REACH_PER_STATE} distinct reach_map queries already made since the last motion; '
                    'act on the existing answers or move first', 'physics_advanced': False}
        self.reach_count += 1
        out = call(args); self.reach_cache[key] = deepcopy(out)
        return out

    def set_gripper(self, args, call):
        targets = {k: v for k, v in (args.get('targets') or {}).items() if v}
        fresh = {k: v for k, v in targets.items() if self.last_grip.get(k) != (v, self.gen)}
        if targets and not fresh:
            return {'no_op': True, 'reason': 'identical gripper command already applied with no motion since; fingers unchanged',
                    'measured': {a: self.ee(a).get('gripper_finger_qpos') for a in targets}, 'physics_advanced': False}
        out = call(dict(args, targets=fresh) if fresh != targets else args)
        self.bump()
        for k, v in fresh.items(): self.last_grip[k] = (v, self.gen)
        return out

    def move(self, name, args, call):
        out = call(args); self.bump()
        res = (out or {}).get('action_result') or {}
        inner = res.get('result') or res
        code = str(inner.get('failure_code') or '')
        if not (code.startswith('ik_failed') or 'branch_jump' in code) or (res.get('executed_physics_steps') or 0) > 0:
            return out
        tried = []
        for f in DEGRADE_FRACTIONS:
            scaled = self.scale(name, args, f)
            if scaled is None: break
            again = call(scaled); self.bump()
            r2 = (again or {}).get('action_result') or {}; i2 = r2.get('result') or r2
            tried.append({'fraction': f, 'execution_status': i2.get('execution_status'), 'failure_code': i2.get('failure_code')})
            if i2.get('execution_status') in ('reached', 'completed') or (r2.get('executed_physics_steps') or 0) > 0:
                return {'auto_degraded': {'original_failure': code, 'attempts': tried, 'applied_fraction': f,
                        'note': 'the full displacement was IK-infeasible; this shorter displacement was executed instead'},
                        'original_result': out, 'tool_result': again}
        return {'auto_degraded': {'original_failure': code, 'attempts': tried, 'applied_fraction': None}, 'original_result': out}

    def scale(self, name, args, f):
        targets = {}
        for arm, tgt in (args.get('targets') or {}).items():
            if not tgt: continue
            tgt = deepcopy(tgt); cur = np.array(self.ee(arm)['pose_xyz_xyzw'][:3])
            if name == 'move_to' or tgt.get('position_mode') == 'absolute':
                tgt['position_m'] = (cur + f*(np.array(tgt['position_m']) - cur)).round(5).tolist()
            elif tgt.get('position_mode') == 'delta':
                tgt['translation_m'] = (np.array(tgt['translation_m'])*f).round(5).tolist()
            else:
                return None
            targets[arm] = tgt
        return dict(args, targets=targets) if targets else None

    # -- composite tools -----------------------------------------------------
    def status(self, out):
        res = (out or {}).get('action_result') or (out or {}).get('tool_result', {}).get('action_result') or {}
        inner = res.get('result') or res
        return {'action_id': res.get('action_id'), 'execution_status': inner.get('execution_status'), 'failure_code': inner.get('failure_code'),
                'auto_degraded': (out or {}).get('auto_degraded')}

    def grasp_and_verify(self, a):
        arm = a['arm']; lift = float(a.get('lift_m', .04)); hold = int(a.get('hold_ticks', 8)); stages = []
        stages.append(('close', self.status(self.t.invoke('set_gripper', {'targets': {arm: 'close'}}))))
        z0 = self.ee(arm)['pose_xyz_xyzw'][2]
        lifted = self.t.invoke('move_pose', {'targets': {arm: {'position_mode': 'delta', 'translation_m': [0, 0, lift],
                               'position_frame': 'world', 'orientation_mode': 'hold_current'}}})
        stages.append(('lift', self.status(lifted)))
        if hold: stages.append(('hold', self.status(self.t.invoke('wait_ticks', {'ticks': hold}))))
        st = self.ee(arm); fingers = [float(x) for x in st.get('gripper_finger_qpos', [])]
        gap = float(sum(abs(x) for x in fingers)); empty = gap < CLOSED_FINGER_SUM_M.get(self.robot, .004)
        if empty: stages.append(('reopen_empty', self.status(self.t.invoke('set_gripper', {'targets': {arm: 'open'}}))))
        return {'arm': arm, 'stages': [{'stage': n, **v} for n, v in stages],
                'lift_achieved_m': round(st['pose_xyz_xyzw'][2] - z0, 4), 'finger_qpos_m': fingers, 'finger_sum_m': round(gap, 4),
                'holding_estimate': not empty,
                'claim_boundary': 'measured fingers stopped open after closing and lifting; not proof of a grasp — verify the object '
                                  'left its support and follows the gripper in fresh RGB-D', 'observation_id': self.t.publisher.current['observation_id']}

    def place_and_release(self, a):
        arm = a['arm']; tip = float(a.get('fingertip_offset_m', FINGERTIP.get(self.robot, .0075))); clear = float(a.get('clearance_m', .004)); up = float(a.get('retreat_m', .06))
        p = self.ee(arm)['pose_xyz_xyzw']; q = np.array(p[3:]); approach = __import__('scipy.spatial.transform', fromlist=['Rotation']).Rotation.from_quat(q).as_matrix()[:, 0]
        stages = []
        x, y = a['target_xy']; z = p[2]
        stages.append(('above', self.status(self.t.invoke('move_to', {'targets': {arm: {'position_m': [x, y, z]}}}))))
        # fingertip z = controlled z + tip * approach_z (approach usually points down, approach_z ~ -1)
        floor = float(a['support_surface_z_m']) + clear + float(a.get('held_below_fingertip_m', 0)) - tip*approach[2]
        contact = False
        for _ in range(20):
            cz = self.ee(arm)['pose_xyz_xyzw'][2]
            if cz <= floor + .001: break
            nz = max(floor, cz - .01)
            out = self.t.invoke('move_pose', {'targets': {arm: {'position_mode': 'absolute', 'position_m': [x, y, nz],
                                'orientation_mode': 'hold_current', 'interaction': 'contact_approach'}}})
            s = self.status(out); lag = self.ee(arm)['pose_xyz_xyzw'][2] - nz
            s['measured_lag_m'] = round(lag, 4); stages.append(('descend', s))
            # Contact: the controller stopped, or the measured height lags the command (held object resting on something).
            if s['execution_status'] not in ('reached', 'completed') or lag > CONTACT_LAG_M:
                contact = True; break
        stages.append(('open', self.status(self.t.invoke('set_gripper', {'targets': {arm: 'open'}}))))
        stages.append(('retreat', self.status(self.t.invoke('move_pose', {'targets': {arm: {'position_mode': 'delta',
                       'translation_m': [0, 0, up], 'position_frame': 'world', 'orientation_mode': 'hold_current'}}}))))
        return {'arm': arm, 'stages': [{'stage': n, **v} for n, v in stages], 'stopped_by_contact_or_limit': contact,
                'release_controlled_point_z_m': round(self.ee(arm)['pose_xyz_xyzw'][2] - up, 4), 'descent_floor_z_m': round(floor, 4),
                'claim_boundary': 'stages executed; verify the object stays placed in fresh RGB-D', 'observation_id': self.t.publisher.current['observation_id']}

    def end_turn(self, a):
        env = self.s.environment; max_ticks = int(a.get('max_ticks', 400)); stages = []
        turns = lambda: int(getattr(env, 'query_support_times', [0])[0])
        t0 = turns()
        stages.append(('home', self.status(self.t.invoke('recover_pose', {'targets': {'left': 'home', 'right': 'home'}}))))
        used = 0
        queue = lambda: len(getattr(env, 'support_arm_action', [[]])[0])
        started = turns() > t0
        while used < max_ticks:
            if not queue() and (started or used >= 60): break
            n = 20 if used + 20 <= max_ticks else max_ticks - used
            self.t.invoke('wait_ticks', {'ticks': n}); used += n
            started = started or turns() > t0
        return {'stages': [{'stage': n, **v} for n, v in stages], 'ticks_advanced': used, 'opponent_moved': started,
                'opponent_queue_empty': queue() == 0,
                'note': 'the opponent moves only when the task rules make it its turn (see task protocol); observe the board next',
                'observation_id': self.t.publisher.current['observation_id']}
