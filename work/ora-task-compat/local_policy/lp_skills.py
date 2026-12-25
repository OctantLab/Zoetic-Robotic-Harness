"""Skill surface for a small local VLM policy (排演场 local-policy layer).

Why this exists: the v0.3 tool surface was written for a strong CLI agent. Its schemas are nested
(`targets.left.position_mode ...`), its results are tens of kilobytes, and it assumes the policy can run
its own Python on the depth arrays. A 27B open-weights model has none of that. This module gives it
a dozen flat skills, returns a few short fields per call, and does the sensor geometry on the host.

Boundaries (same as the rest of the harness):
- inputs are this run's public observations, the robot's own state and the policy's own choices;
- every skill goes through the existing TaskTools.invoke, so clearance, IK, the action channel, the
  private recorder and the offline evaluation behave exactly as for any other policy;
- object positions are estimates from mask + depth and are labelled as such; nothing here reads
  hidden scene state.
"""
import json
import re

import numpy as np
from scipy.spatial.transform import Rotation

VIEWS = ['head', 'left_wrist', 'right_wrist']
ARM = {'type': 'string', 'enum': ['left', 'right']}
NAME = {'type': 'string', 'pattern': '^[a-z][a-z0-9_]{0,23}$'}
READ_ONLY = ('look', 'find', 'point', 'note')
NEEDS = ('vision_ground', 'grasp_plan', 'grasp_execute', 'grasp_and_verify', 'carry_to', 'place_and_release',
         'move_to', 'move_pose', 'set_gripper', 'recover_pose', 'wait_ticks', 'observe', 'finish_episode')


def num(lo, hi):
    return {'type': 'number', 'minimum': lo, 'maximum': hi}


def spec(doc, args, required=()):
    return {'doc': doc, 'args': args, 'required': list(required)}


SKILLS = {
    'look': spec('Take fresh camera images (no robot motion). You see them in the next step.',
                 {'views': {'type': 'array', 'items': {'type': 'string', 'enum': VIEWS}, 'minItems': 1, 'maxItems': 3}}, ['views']),
    'find': spec('Locate a visible object by a short description and remember it under a name. Returns its estimated '
                 'centre, size and the height of what it rests on. If several things match, they are marked T0, T1, T2 in '
                 'the overlay image; pass candidate to keep another one.',
                 {'name': NAME, 'description': {'type': 'string', 'minLength': 2, 'maxLength': 80},
                  'camera': {'type': 'string', 'enum': VIEWS}, 'candidate': {'type': 'integer', 'minimum': 0, 'maximum': 2}},
                 ['name', 'description']),
    'point': spec('Remember a spot you point at in a camera image (for example an empty place to put something). '
                  '{{PIXELS}}',
                  {'name': NAME, 'camera': {'type': 'string', 'enum': VIEWS}, 'u': num(0, 1000), 'v': num(0, 1000)},
                  ['name', 'camera', 'u', 'v']),
    'note': spec('Save a short note for yourself. Notes stay on the card for the rest of the run.',
                 {'text': {'type': 'string', 'minLength': 1, 'maxLength': 200}}, ['text']),
    'pick': spec('Grasp a remembered object and lift it a few centimetres. Leave arm out to let the harness try the '
                 'nearer arm first. Reports grip_state from the measured fingers; you still have to check the images.',
                 {'name': NAME, 'arm': ARM}, ['name']),
    'move': spec('Move one arm so its fingertip is above a remembered object or spot (to + above_m), or at xyz. '
                 'A held object is carried gently.',
                 {'arm': ARM, 'to': NAME, 'above_m': num(0.0, 0.3),
                  'xyz': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 3, 'maxItems': 3}}, ['arm']),
    'place': spec('Put the held object down on a remembered object or spot (on), or at xy with surface_z, then open and '
                  'retreat. If the arm cannot get there, nothing is released.',
                  {'arm': ARM, 'on': NAME, 'xy': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 2, 'maxItems': 2},
                   'surface_z': num(-0.5, 1.5), 'held_below_m': num(0.0, 0.2)}, ['arm']),
    'nudge': spec('Small straight move of one fingertip, in metres along world x, y, z.',
                  {'arm': ARM, 'dx': num(-0.12, 0.12), 'dy': num(-0.12, 0.12), 'dz': num(-0.12, 0.12)}, ['arm']),
    'gripper': spec('Open or close one gripper. Opening drops what it holds.',
                    {'arm': ARM, 'state': {'type': 'string', 'enum': ['open', 'close']}}, ['arm', 'state']),
    'turn': spec('Rotate one gripper in place: roll_deg turns the jaws around the approach direction, pitch_deg tilts it.',
                 {'arm': ARM, 'roll_deg': num(-180, 180), 'pitch_deg': num(-180, 180)}, ['arm']),
    'home': spec('Send arms back to their start pose (does not open the gripper).',
                 {'arms': {'type': 'string', 'enum': ['left', 'right', 'both']}}, ['arms']),
    'wait': spec('Let simulated time pass while everything holds still. One tick is 0.04 s.',
                 {'ticks': {'type': 'integer', 'minimum': 1, 'maximum': 20}}, ['ticks']),
    'end_turn': spec('Turn-taking tasks only: send both arms home and wait for the other player to move.', {}, []),
    'finish': spec('Stop the episode. This does not check or confirm success.',
                   {'reason': {'type': 'string', 'minLength': 1, 'maxLength': 200}}, ['reason']),
}


def validate(schema, value, where='args'):
    """Small JSON-schema subset check. Returns a one-line reason, or None when the value fits."""
    kind = schema.get('type')
    if kind == 'object' or 'properties' in schema:
        if not isinstance(value, dict): return f'{where} must be an object'
        props = schema.get('properties', {})
        extra = sorted(set(value) - set(props))
        if extra: return f'{where} has unknown field {extra[0]!r}; allowed: {sorted(props)}'
        for key in schema.get('required', []):
            if key not in value: return f'{where} is missing {key!r}'
        for key, item in value.items():
            err = validate(props[key], item, key)
            if err: return err
        return None
    if kind == 'string':
        if not isinstance(value, str): return f'{where} must be text'
        if 'enum' in schema and value not in schema['enum']: return f'{where} must be one of {schema["enum"]}'
        if len(value) < schema.get('minLength', 0): return f'{where} is too short'
        if len(value) > schema.get('maxLength', 10**6): return f'{where} is longer than {schema["maxLength"]} characters'
        if 'pattern' in schema and not re.match(schema['pattern'], value):
            return f'{where} must be a short lowercase name like red_block'
        return None
    if kind in ('number', 'integer'):
        if isinstance(value, bool) or not isinstance(value, (int, float)): return f'{where} must be a number'
        if kind == 'integer' and int(value) != value: return f'{where} must be a whole number'
        if not np.isfinite(value): return f'{where} must be finite'
        if value < schema.get('minimum', -np.inf) or value > schema.get('maximum', np.inf):
            return f'{where} must be between {schema.get("minimum")} and {schema.get("maximum")}'
        return None
    if kind == 'array':
        if not isinstance(value, list): return f'{where} must be a list'
        if not schema.get('minItems', 0) <= len(value) <= schema.get('maxItems', 10**6):
            return f'{where} must have {schema.get("minItems", 0)} to {schema.get("maxItems")} items'
        for item in value:
            err = validate(schema['items'], item, where + ' item')
            if err: return err
        return None
    return None


def deep(value, key):
    """First value stored under `key` anywhere in a nested tool result."""
    if isinstance(value, dict):
        if key in value and value[key] is not None: return value[key]
        for item in value.values():
            found = deep(item, key)
            if found is not None: return found
    elif isinstance(value, list):
        for item in value:
            found = deep(item, key)
            if found is not None: return found
    return None


def r3(values):
    return [round(float(x), 3) for x in values]


def motion(out):
    """Short measured outcome of one underlying motion tool call."""
    res = (out or {}).get('action_result') or {}
    inner = res.get('result') or {}
    status = inner.get('execution_status') or res.get('state') or ('no_op' if (out or {}).get('no_op') else None)
    code = inner.get('failure_code') or (res.get('error') or {}).get('code')
    brief = {'status': status}
    if code: brief['failure'] = str(code)
    degraded = (out or {}).get('auto_degraded')
    if degraded: brief['shortened_to'] = degraded.get('applied_fraction')
    return brief


class SkillSet:
    def __init__(self, tools, ledger, run, pixels='norm1000'):
        self.t = tools; self.l = ledger; self.run = run; self.pixels = pixels
        self.inner = tools.invoke          # the real policy-facing entry, captured before the worker sees ours
        present = {d['name'] for d in tools.definitions()}
        missing = sorted(set(NEEDS) - present)
        if missing:
            raise RuntimeError('local policy needs --toolset composite and --model-backends isolated; missing tools: ' + ', '.join(missing))
        self.names = [n for n in SKILLS if n != 'end_turn' or 'end_turn' in present]

    # -- robot's own state -------------------------------------------------------
    def ee(self, arm):
        return self.t.session.backend.proprioception()['end_effectors'][arm]

    def clock(self):
        return self.t.session.backend.physics_step()

    def fingertip(self, arm):
        pose = self.ee(arm)['pose_xyz_xyzw']
        axis = Rotation.from_quat(pose[3:]).as_matrix()[:, 0]
        return np.array(pose[:3], float) + self.t.profile.fingertip * axis, axis

    # -- checks that cost a step, not a round --------------------------------------
    def check(self, name, args):
        """Reason this call should not run, or None. No side effects except the one-time finish bounce."""
        if name not in self.names:
            return f'unknown skill {name!r}; use one of {self.names}'
        s = SKILLS[name]
        err = validate({'type': 'object', 'properties': s['args'], 'required': s['required']}, args)
        if err: return f'{name}: {err}'
        L = self.l
        repeat = L.failed.get(L.key(name, args))
        if repeat and repeat['gen'] == L.world_gen:
            return (f'{name} with these arguments already failed in round {repeat["round"] + 1} ({repeat["why"]}) and nothing has '
                    'moved since. Change something: another arm, another target, find again, or nudge first.')
        for field in ('name',) if name == 'pick' else ('to', 'on'):
            ref = args.get(field)
            if ref is not None and ref not in L.objects:
                return f'{name}: nothing remembered as {ref!r}. Known names: {sorted(L.objects) or "none yet; use find or point"}'
        if name == 'pick':
            if L.objects[args['name']]['kind'] != 'object': return 'pick needs an object found with find, not a pointed spot'
            if args.get('arm') and L.holding.get(args['arm']):
                return f'the {args["arm"]} gripper already holds {L.holding[args["arm"]]}; place it first or use the other arm'
        if name == 'move' and ('to' in args) == ('xyz' in args): return 'move needs exactly one of to or xyz'
        if name == 'place':
            if ('on' in args) == ('xy' in args): return 'place needs exactly one of on or xy'
            if 'xy' in args and 'surface_z' not in args: return 'place with xy also needs surface_z (height of the surface there)'
        if name == 'nudge' and not any(abs(args.get(k, 0)) > 1e-4 for k in ('dx', 'dy', 'dz')): return 'nudge needs a non-zero dx, dy or dz'
        if name == 'turn' and ('roll_deg' in args) == ('pitch_deg' in args): return 'turn needs exactly one of roll_deg or pitch_deg'
        if name == 'finish' and not L.finish_bounced:
            open_items = L.unfinished_business(self.t)
            if open_items:
                L.finish_bounced = True
                return 'before finish: ' + '; '.join(open_items) + '. Fix these, or call finish again to stop anyway.'
        return None

    # -- dispatch ------------------------------------------------------------------
    def invoke(self, name, args):
        """Drop-in for TaskTools.invoke: skills run here, any other tool name goes to the real entry."""
        if name not in SKILLS: return self.inner(name, args)
        before = self.clock()
        try:
            out = getattr(self, '_' + name)(args)
        except Exception as exc:  # the policy gets a code, the host keeps the detail
            code = str(getattr(exc, 'code', type(exc).__name__))
            self.l.private_error(name, args, exc)
            out = {'ok': False, 'error': 'refused by the robot tools: ' + code}
        out['physics_advanced'] = self.clock() != before
        self.l.record(name, args, out)
        return out

    # -- read-only skills ------------------------------------------------------------
    def _look(self, a):
        self.inner('observe', {'views': a['views']})
        self.l.views = list(a['views'])
        return {'ok': True, 'views': a['views'], 'note': 'fresh images are attached to the next step'}

    def _note(self, a):
        self.l.add_note(a['text'])
        return {'ok': True}

    def ground(self, camera, text):
        out = self.inner('vision_ground', {'camera': camera, 'text': text, 'max_candidates': 3})
        found = []
        for c in out.get('candidates') or []:
            loc = c.get('localization') or {}
            if loc.get('status') != 'localized' or not loc.get('center_xyz_m'): continue
            top = (loc.get('aabb_max_xyz_m') or loc['center_xyz_m'])[2]
            found.append({'label': c.get('candidate_id'), 'target_ref': c.get('target_ref'), 'center': r3(loc['center_xyz_m']),
                          'size': r3(loc.get('extent_xyz_m') or [0, 0, 0]), 'top_z': round(float(top), 3),
                          'support_z': None if loc.get('support_z_m') is None else round(float(loc['support_z_m']), 3),
                          'height': None if loc.get('height_above_support_m') is None else round(float(loc['height_above_support_m']), 3)})
        return out, found

    def _find(self, a):
        camera = a.get('camera', 'head')
        out, found = self.ground(camera, a['description'])
        if not found:
            return {'ok': False, 'error': 'nothing matching that description could be located in depth; try other words or another camera'}
        index = a.get('candidate', 0)
        if index >= len(found): return {'ok': False, 'error': f'only {len(found)} candidate(s) were found'}
        self.l.remember(a['name'], 'object', found[index], description=a['description'], camera=camera,
                        observation_id=self.t.publisher.current['observation_id'])
        previews = out.get('public_previews') or []
        if previews: self.l.overlay = ('find ' + a['name'] + ' overlay', previews[0]['path'])
        return {'ok': True, 'remembered': a['name'], 'kept_candidate': index,
                'candidates': [{k: c[k] for k in ('label', 'center', 'size')} for c in found],
                'note': 'estimates from mask and depth; check in the overlay that the mask is on the object you meant'}

    def _point(self, a):
        from formal_io import read_depth_bytes
        packet = self.t.publisher.current; public = self.t.publisher.public
        files = packet['cameras'][a['camera']]['files']
        depth = read_depth_bytes((public/files['depth']['path'].lstrip('/')).read_bytes())
        cal = json.loads((public/files['calibration']['path'].lstrip('/')).read_text())
        h, w = depth.shape
        if self.pixels == 'norm1000': u, v = int(round(a['u']/1000*(w - 1))), int(round(a['v']/1000*(h - 1)))
        else: u, v = int(round(a['u'])), int(round(a['v']))
        if not (0 <= u < w and 0 <= v < h): return {'ok': False, 'error': 'that pixel is outside the image'}
        window = depth[max(0, v - 2):v + 3, max(0, u - 2):u + 3]
        valid = window[np.isfinite(window) & (window > 0)]
        if valid.size < 5: return {'ok': False, 'error': 'no valid depth at that pixel; point somewhere nearby'}
        z = float(np.median(valid))
        ray = np.linalg.solve(np.asarray(cal['intrinsic_cv'], float), [u, v, 1.]) * z
        world = (np.asarray(cal['cam2world_cv'], float) @ np.r_[ray, 1.])[:3]
        self.l.remember(a['name'], 'point', {'center': r3(world), 'size': [0, 0, 0], 'top_z': round(float(world[2]), 3),
                                             'support_z': round(float(world[2]), 3), 'height': 0.0},
                        camera=a['camera'], observation_id=packet['observation_id'])
        return {'ok': True, 'remembered': a['name'], 'xyz': r3(world), 'pixel': [u, v],
                'note': 'surface point from depth at that pixel; an estimate'}

    # -- skills that move the robot ---------------------------------------------------
    def arm_order(self, centre):
        from formal_tools import mounting_origin
        def distance(arm):
            origin = mounting_origin(self.t.session, arm)
            base = np.array(origin[:2], float) if origin else self.fingertip(arm)[0][:2]
            return float(np.linalg.norm(base - np.array(centre[:2], float)))
        return sorted(('left', 'right'), key=distance)

    def _pick(self, a):
        obj = self.l.objects[a['name']]
        _, found = self.ground(obj['camera'], obj['description'])
        if not found: return {'ok': False, 'error': f'{a["name"]} is not visible to the {obj["camera"]} camera right now; look and find it again'}
        now = min(found, key=lambda c: float(np.linalg.norm(np.array(c['center']) - np.array(obj['center']))))
        self.l.remember(a['name'], 'object', now, description=obj['description'], camera=obj['camera'],
                        observation_id=self.t.publisher.current['observation_id'])
        tried = []; chosen = None; arm = None
        for arm in ([a['arm']] if a.get('arm') else self.arm_order(now['center'])):
            if self.l.holding.get(arm):
                tried.append({'arm': arm, 'skipped': 'already holding ' + self.l.holding[arm]}); continue
            plan = self.inner('grasp_plan', {'arm': arm, 'target_ref': now['target_ref'], 'max_candidates': 3})
            candidates = plan.get('candidates') or []
            reachable = [c for c in candidates if (c.get('ik_reachability') or {}).get('reachable') is True]
            unknown = [c for c in candidates if (c.get('ik_reachability') or {}).get('reachable') is None]
            tried.append({'arm': arm, 'grasps_proposed': len(candidates), 'reachable': len(reachable)})
            if reachable or unknown:
                chosen = (reachable or unknown)[0]; break
        if chosen is None:
            return {'ok': False, 'error': 'no reachable grasp was found', 'tried': tried,
                    'hint': 'the object may be out of reach from here or badly segmented; try the other arm, find it again, or pick something else'}
        start = self.clock()
        result = self.inner('grasp_execute', {'candidate_id': chosen['candidate_id'], 'rationale': 'first reachable candidate for ' + a['name']})
        if self.clock() == start:
            return {'ok': False, 'arm': arm, 'error': 'the grasp was refused before any motion',
                    'failure': str(deep(result, 'failure_code') or deep(result, 'status') or 'refused'), 'tried': tried}
        verify = self.inner('grasp_and_verify', {'arm': arm, 'lift_m': .05, 'hold_ticks': 8})
        state = verify.get('grip_state')
        held = state in ('holding', 'thin_or_uncertain')
        if held:
            self.l.holding[arm] = a['name']
            self.l.pending = f'check the images: is {a["name"]} between the {arm} fingers and off its support?'
        return {'ok': held, 'arm': arm, 'grip_state': state, 'finger_gap_mm': None if verify.get('finger_sum_m') is None else round(1000*verify['finger_sum_m'], 1),
                'lifted_m': verify.get('lift_achieved_m'), 'tried': tried,
                'note': 'grip_state comes from the finger joints; it is not proof of a grasp'}

    def _move(self, a):
        arm = a['arm']
        if 'to' in a:
            obj = self.l.objects[a['to']]
            target = np.array([obj['center'][0], obj['center'][1], obj['top_z'] + a.get('above_m', .10)], float)
        else:
            target = np.array(a['xyz'], float)
        tip, axis = self.fingertip(arm)
        controlled = (target - self.t.profile.fingertip * axis).round(4).tolist()
        if self.l.holding.get(arm):
            out = self.inner('carry_to', {'arm': arm, 'position_m': controlled})
            brief = {'status': 'reached' if out.get('reached') else 'stopped_short', 'remaining_m': out.get('remaining_m')}
            failed = (out.get('failed_step') or {}).get('failure_code')
            if failed: brief['failure'] = str(failed)
        else:
            brief = motion(self.inner('move_to', {'targets': {arm: {'position_m': controlled}}}))
        end = self.fingertip(arm)[0]
        return {'ok': brief['status'] in ('reached', 'completed'), **brief, 'fingertip_now': r3(end),
                'off_target_m': round(float(np.linalg.norm(end - target)), 3)}

    def _place(self, a):
        arm = a['arm']; held = self.l.holding.get(arm)
        if 'on' in a:
            spot = self.l.objects[a['on']]; xy = spot['center'][:2]; surface = spot['top_z']
        else:
            xy = a['xy']; surface = a['surface_z']
        below = a.get('held_below_m')
        if below is None:
            height = (self.l.objects.get(held) or {}).get('height') if held else None
            below = round(min(.1, max(.005, .5*height)), 3) if height else .02
        out = self.inner('place_and_release', {'arm': arm, 'target_xy': [float(xy[0]), float(xy[1])], 'support_surface_z_m': float(surface),
                                               'held_below_fingertip_m': float(below), 'clearance_m': .004, 'retreat_m': .08})
        # v0.4.22+: place_and_release reports gripper_opened (measured finger opening grew), not released.
        if out.get('gripper_opened'):
            self.l.holding[arm] = None
            if held: self.l.moved(held, out.get('release_fingertip_m'))
            self.l.pending = f'check the images: did {held or "the object"} stay where it was put after the arm moved away?'
            return {'ok': True, 'gripper_opened': True, 'retreated': out.get('retreated'), 'stopped_by': out.get('stop_reason'),
                    'released_at': out.get('release_fingertip_m'), 'assumed_below_fingertip_m': below}
        return {'ok': False, 'gripper_opened': False, 'error': str(out.get('reason')), 'note': 'the gripper was not opened; its command is unchanged'}

    def _nudge(self, a):
        arm = a['arm']; delta = [float(a.get(k, 0)) for k in ('dx', 'dy', 'dz')]
        brief = motion(self.inner('move_pose', {'targets': {arm: {'position_mode': 'delta', 'translation_m': delta, 'position_frame': 'world',
                                                                 'orientation_mode': 'hold_current', 'interaction': 'precision'}}}))
        return {'ok': brief['status'] in ('reached', 'completed'), **brief, 'fingertip_now': r3(self.fingertip(arm)[0])}

    def _gripper(self, a):
        arm = a['arm']
        brief = motion(self.inner('set_gripper', {'targets': {arm: a['state']}}))
        if a['state'] == 'open' and self.l.holding.get(arm):
            self.l.moved(self.l.holding[arm], None); self.l.holding[arm] = None
        fingers = [float(x) for x in self.ee(arm).get('gripper_finger_qpos', [])]
        return {'ok': brief['status'] not in ('failed', 'refused', 'cancelled'), **brief,
                'finger_gap_mm': round(1000*sum(abs(x) for x in fingers), 1)}

    def _turn(self, a):
        arm = a['arm']
        tool, value = ('rotate_wrist', a['roll_deg']) if 'roll_deg' in a else ('rotate_pitch', a['pitch_deg'])
        brief = motion(self.inner(tool, {'targets': {arm: float(value)}}))
        return {'ok': brief['status'] in ('reached', 'completed'), **brief}

    def _home(self, a):
        arms = ['left', 'right'] if a['arms'] == 'both' else [a['arms']]
        brief = motion(self.inner('recover_pose', {'targets': {arm: 'home' for arm in arms}}))
        return {'ok': brief['status'] in ('reached', 'completed'), **brief, 'at_home': self.l.at_home(self.t)}

    def _wait(self, a):
        return {'ok': True, **motion(self.inner('wait_ticks', {'ticks': int(a['ticks'])}))}

    def _end_turn(self, a):
        out = self.inner('end_turn', {})
        return {'ok': True, 'opponent_moved': out.get('opponent_moved'), 'ticks': out.get('ticks_advanced')}

    def _finish(self, a):
        out = self.inner('finish_episode', {'declaration': a['reason'], 'reason': a['reason']})
        return {'ok': bool(out.get('accepted')), 'evaluated': False}
