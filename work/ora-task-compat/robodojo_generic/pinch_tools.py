"""Generic thin-object tools: robot-kinematics reach map and surface pinch.

Task- and seed-independent. Inputs come from the policy (its own estimates
from this run's RGB-D); outputs are the robot's own IK answers and measured
execution feedback. No scene truth, object identity or success is reported.
"""
import uuid
import numpy as np
from scipy.spatial.transform import Rotation
from formal_io import sha
from prompt_mode import guide

# Default only; formal_tools sets this from the robot profile (B601: 0, the finger mesh ends at gripper_end X = 0).
FINGERTIP_M = 0.
# gripper_end +X pointing down (world -Z), jaw axis +Y horizontal.
_DOWN = np.array([[0., 1., 0.], [0., 0., -1.], [-1., 0., 0.]])
YAWS = (0, 90, 180, 270)
TILTS = (0, 20, 35)
MAX_POINTS = 25
MAX_SOLVES = 150
PER_POINT_HITS = 3


DONE = ('reached', 'completed')


# A press step is a short move into the support. It may end not_reached and still be followed by closing, but only when
# the arm was stopped while carrying out a complete plan: held back by what it pressed on, or a little short of the end.
PRESS_MAY_CONTINUE = ('controller_stalled', 'endpoint_residual_exceeded')


def _num(value, decimals=6):
    """A number to the given decimals, or 'unknown'."""
    try: return round(float(value), decimals)
    except (TypeError, ValueError): return 'unknown'


def stage_allows_next(name, status, code=None, complete_plan=None):
    """Whether surface_pinch goes on after a stage that ended with this execution status and failure code.

    v0.4.35 (Codex review 2026-11-16 R07): until v0.4.34 every not_reached press step was let through whatever its
    reason, so a press the planner cut short (line_partial:self_collision_path, no_valid_endpoint, a joint branch change),
    one that ran out of the action budget, or one during which the episode ended was still followed by close and lift and
    reported as completed. Now only the two codes above continue. controller_stalled is decided before "plan incomplete"
    in line_motion, so a stall on a plan that was itself cut short does not count as pressing on the support:
    complete_plan False stops the sequence (None = not reported, as from executors other than line_motion)."""
    if status in DONE: return True
    if not (name.startswith('press_') and status == 'not_reached'): return False
    return code in PRESS_MAY_CONTINUE and complete_plan is not False


def _allows(stage):
    return stage_allows_next(stage['stage'], stage['execution_status'], stage.get('failure_code'), stage.get('complete_plan'))


def completed_all(stages, planned):
    """All planned stages were run, each ended in a way that lets the sequence go on, and the last one was reached."""
    return len(stages) == planned and all(_allows(s) for s in stages) and stages[-1]['execution_status'] in DONE


def definitions(definition):
    xyz = {'type': 'array', 'items': {'type': 'number'}, 'minItems': 3, 'maxItems': 3}
    arm = {'type': 'string', 'enum': ['left', 'right']}
    return [
        definition('reach_map', 'Read-only. Robot IK over a horizontal grid for one arm. For each point, lists which '
                   'gripper orientation families (vertical approach at 4 jaw yaws; approach tilted 20 or 35 deg outward, away from '
                   'the arm base) are IK-admitted with the fingertip at the given height. Uses only robot kinematics; no scene, '
                   'collision or grasp certificate. At most 25 points; stops after 3 admitted families per point and 150 IK solves per call (reported as truncated).',
                   {'arm': arm, 'x_range_m': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 2, 'maxItems': 2},
                    'y_range_m': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 2, 'maxItems': 2},
                    'fingertip_z_m': {'type': 'number'}, 'step_m': {'type': 'number', 'minimum': .02, 'maximum': .2},
                    'orientations_xyzw': {'type': 'array', 'maxItems': 8, 'description': 'Optional: also test these {{LINK}} orientations (e.g. for re-orienting a held item); each is reported as custom_<index>.',
                                          'items': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 4, 'maxItems': 4}}},
                   ['arm', 'x_range_m', 'y_range_m', 'fingertip_z_m', 'step_m']),
        definition('surface_pinch', 'Pinch a thin or flat item lying on a support surface (cloth, paper, cable). You supply '
                   'your own estimate of the item top-surface point. The tool opens, moves 5 cm above, descends until the '
                   'fingertips are press_m below that estimate (touching the support is permitted for the fingertips only), '
                   'closes, lifts lift_m straight up and returns measured feedback per stage. If orientation_xyzw is omitted '
                   'the first IK-admitted family from reach_map is used. Finger closure is not a grasp[[guide]]: verify lift-off and '
                   'following in fresh observations[[/guide]]. Arm-body clearance is not certified.',
                   {'arm': arm, 'surface_point_m': xyz,
                    'press_m': {'type': 'number', 'minimum': 0, 'maximum': .015},
                    'lift_m': {'type': 'number', 'minimum': .02, 'maximum': .15},
                    'orientation_xyzw': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 4, 'maxItems': 4}},
                   ['arm', 'surface_point_m'])]


def families(base_xy, point_xy):
    """(label, quaternion xyzw) for each orientation family at a point."""
    toward = np.asarray(base_xy, float) - np.asarray(point_xy, float)
    toward = toward / (np.linalg.norm(toward) + 1e-9)
    out = []
    for tilt in TILTS:
        for yaw in (YAWS if tilt == 0 else (0, 90)):
            R = Rotation.from_euler('z', yaw, degrees=True).as_matrix() @ _DOWN
            if tilt:
                # Lean the approach (+X) outward, away from the arm base, by `tilt`.
                down = np.array([0., 0., -1.]); d = np.cos(np.radians(tilt)) * down + np.sin(np.radians(tilt)) * np.r_[-toward, 0.]
                axis = np.cross(down, d); axis = axis / (np.linalg.norm(axis) + 1e-9)
                R = Rotation.from_rotvec(np.radians(tilt) * axis).as_matrix() @ R
            out.append((f'tilt{tilt}_yaw{yaw}', Rotation.from_matrix(R).as_quat().tolist()))
    return out


def ee_for_tip(tip, quat):
    return np.asarray(tip, float) - FINGERTIP_M * Rotation.from_quat(quat).as_matrix()[:, 0]


def reach_map(session, base_origin, args):
    kin = session.backend.kinematics()   # T2 step 10
    xs = np.arange(min(args['x_range_m']), max(args['x_range_m']) + 1e-9, args['step_m'])
    ys = np.arange(min(args['y_range_m']), max(args['y_range_m']) + 1e-9, args['step_m'])
    if len(xs) * len(ys) > MAX_POINTS: raise ValueError(f'grid has {len(xs)*len(ys)} points; at most {MAX_POINTS}')
    base = base_origin(args['arm']) or [0., 0., 0.]
    rows = []; solves = 0; truncated = False
    endpoint = endpoint_checker(session, args['arm']) if session.config.get('line_motion') else None
    for x in xs:
        for y in ys:
            tip = [float(x), float(y), float(args['fingertip_z_m'])]; ok = []
            if solves >= MAX_SOLVES:
                truncated = True; rows.append({'fingertip_m': tip, 'admitted': None, 'not_tested': True}); continue
            custom = [(f'custom_{i}', list(np.asarray(q, float) / np.linalg.norm(q))) for i, q in enumerate(args.get('orientations_xyzw') or [])]
            for label, q in custom + families(base[:2], tip[:2]):
                if len(ok) >= PER_POINT_HITS or solves >= MAX_SOLVES: break
                solves += 1
                if endpoint is not None:
                    hit = endpoint([*ee_for_tip(tip, q), *q])
                    if hit is not None: ok.append({'family': label, 'orientation_xyzw': q, **hit})
                elif kin.solve(args['arm'], [*ee_for_tip(tip, q), *q])['ik_status'] == 'Success':
                    ok.append({'family': label, 'orientation_xyzw': q})
            rows.append({'fingertip_m': tip, 'admitted': ok})
    return {'arm': args['arm'], 'source': 'robot IK only', 'fingertip_offset_m': FINGERTIP_M, 'points': rows,
            'ik_solves': solves, 'truncated': truncated, 'per_point_stop_after_admitted': PER_POINT_HITS,
            'collision_certified': False,
            **({'check': 'endpoint only: a valid arm configuration exists at the pose (joint limits, the arm against itself and against the '
                         'other arm where it is now). The straight path from the current pose is checked when move_pose runs; it executes the part '
                         'it can and reports what stopped it. joint_margin_rad is the smallest distance of any joint to its limit in that configuration '
                         '(tightest_joint names that joint).'} if endpoint is not None else {})}


def endpoint_checker(session, arm):
    """Endpoint-only admission: every SDK IK seed, joint limits, FK residual, self clearance and clearance to the other arm as measured.

    v0.4: the path from the current joints is no longer screened here (that took 3-7 s per pose for far targets and is what
    move_pose's line planner answers anyway).
    """
    kin = session.backend.kinematics()   # T2 step 10: the same queries, through the backend's handle
    current = kin.measured_joints(arm); limits = kin.limits(arm)
    model = kin.self_model(arm)
    other = kin.other_arm(arm); screen = held = None
    if other is not None:
        screen = kin.inter_arm_screen(); held = kin.measured_joints(other)

    def clearance(q):
        gap, pair = model.clearance(np.asarray(q, float))
        if gap < 0: return {'status': 'self_collision', 'min_clearance_m': gap, 'limiting_pair': list(pair)}
        if screen is not None:
            between, links = screen.clearance({arm: np.asarray(q, float), other: np.asarray(held, float)})
            if between < screen.minimum_clearance_m:
                return {'status': 'inter_arm_collision', 'inter_arm': {'min_clearance_m': between, 'limiting_links': links}}
        return {'status': 'clear', 'min_clearance_m': gap}

    def check(pose):
        candidates = kin.ik_candidates(arm, current, pose)
        solved = kin.select(arm, candidates=candidates, current=current, limits=limits, target=pose, jump_limit_rad=4 * np.pi,
                            path_clearance=clearance, canonical_jump_limit_rad=4 * np.pi)
        if solved['joint_target'] is None or solved['ik_selection']['outcome'] != 'admitted': return None
        q = np.asarray(solved['joint_target'], float); bounds = np.asarray(limits, float)
        margin = np.minimum(q - bounds[:, 0], bounds[:, 1] - q); i = int(np.argmin(margin))
        return {'joint_margin_rad': round(float(margin[i]), 6), 'tightest_joint': solved['joint_names'][i]}

    return check


def surface_pinch(session, base_origin, publisher, refresh, channel, args):
    kin = session.backend.kinematics()   # T2 step 10
    arm = args['arm']; press = float(args.get('press_m', .006)); lift = float(args.get('lift_m', .06))
    top = np.asarray(args['surface_point_m'], float); tip = top - [0, 0, press]
    base = base_origin(arm) or [0., 0., 0.]
    if 'orientation_xyzw' in args:
        q = list(np.asarray(args['orientation_xyzw'], float) / np.linalg.norm(args['orientation_xyzw'])); chosen = 'supplied'
    else:
        q = chosen = None; tested = 0
        for label, cand in families(base[:2], tip[:2]):
            tested += 1
            low = ee_for_tip(tip, cand)
            if all(kin.solve(arm, [*p, *cand])['ik_status'] == 'Success' for p in (low, low + [0, 0, .05], low + [0, 0, lift])):
                q, chosen = cand, label; break
        if q is None:
            return {'executed': False, 'reason': 'no orientation family IK-admitted at approach, contact and lift poses',
                    'orientation_families_tested': tested, 'poses_solved_per_family': 3, 'physics_advanced': False}
    low = ee_for_tip(tip, q); stages = []

    def act(kind, arguments):
        publisher.publish(); refresh(); raw, source = publisher.raw
        cmd = {'schema': 'ora-motion-action.v3', 'action_id': 'act-' + uuid.uuid4().hex, 'action': kind, 'arguments': arguments,
               'observation_id': raw['observation_id'], 'bound_observation_sha256': sha(source/'observation.json')}
        result = channel.execute(cmd); publisher.publish(result); refresh()
        return result

    commanded = {}

    def move(p, interaction, name=None):
        commanded[name] = [float(v) for v in p]
        return act('move_pose', {'targets': {arm: {'position_m': [float(v) for v in p], 'orientation_xyzw': q}},
                                 'interactions': {arm: interaction}})

    # contact_approach admits only short local moves (one IK solve within the
    # local joint-jump bound), so the final approach is split into short steps.
    plan = [('open', lambda: act('set_gripper', {'targets': {arm: 'open'}})),
            ('above', lambda: move(low + [0, 0, .05], 'precision', 'above')),
            ('near', lambda: move(low + [0, 0, .015], 'precision', 'near'))]
    for k, dz in enumerate((.008, .0)):
        plan.append((f'press_{k}', lambda dz=dz, k=k: move(low + [0, 0, dz], 'contact_approach', f'press_{k}')))
    plan += [('close', lambda: act('set_gripper', {'targets': {arm: 'close'}})),
             ('lift', lambda: move(low + [0, 0, lift], 'free_space', 'lift'))]
    for name, step in plan:
        result = step(); inner = result.get('result', result) if isinstance(result, dict) else {}
        status = inner.get('execution_status')
        after = (inner.get('after') or {}).get(arm, {})
        stages.append({'stage': name, 'action_id': result.get('action_id'), 'execution_status': status,
                       'failure_code': inner.get('failure_code'),
                       'complete_plan': (inner.get('line_motion') or {}).get('complete_plan') if isinstance(inner.get('line_motion'), dict) else None,
                       'measured_pose_xyz_xyzw': after.get('pose_xyz_xyzw'),
                       'finger_qpos_m': after.get('gripper_finger_qpos'),
                       'gripper_opening_normalized': after.get('gripper')})
        # v0.4.51 (user 2026-11-17): the numbers behind each stage status, from the robot's own readings.
        row = stages[-1]; pose = after.get('pose_xyz_xyzw'); fingers = after.get('gripper_finger_qpos')
        row['finger_sum_m'] = round(sum(abs(float(x)) for x in fingers), 6) if fingers is not None else 'unknown'
        if name in commanded:
            row['commanded_gripper_end_m'] = commanded[name]
            error = (((inner.get('arms') or {}).get(arm) or {}).get('pose_error')) if isinstance(inner, dict) else None
            error = error if isinstance(error, dict) else {}
            row['position_error_m'] = _num(error.get('translation_m'))
            row['rotation_error_deg'] = _num(np.degrees(error['orientation_rad']), 4) if isinstance(error.get('orientation_rad'), (int, float)) else 'unknown'
            row['position_error_m_source'] = 'measured: robot end-effector reading after the stage, against the commanded pose (action receipt)'
            row['commanded_minus_measured_xyz_m'] = ([round(c - float(v), 6) for c, v in zip(commanded[name], pose[:3])]
                                                     if pose is not None else 'unknown')
        # A short contact step that stops early on the support (not_reached) still allows closing from where the fingers
        # actually are; it is reported as-is. v0.4.32 (Codex review F01): every other ending of a press step - cancelled,
        # failed, refused, no result - stops the sequence like it does for the other stages. Until v0.4.31 any ending of a
        # press step was let through, so a cancelled press was followed by close and lift and reported as completed.
        # v0.4.35 (R07): a press step goes on only for the codes in PRESS_MAY_CONTINUE; its own failure code stays in the stage record.
        if not _allows(stages[-1]): break
    z = {r['stage']: (r['measured_pose_xyz_xyzw'] or [None]*3)[2] for r in stages}
    lifted = (round(float(z['lift']) - float(z['close']), 6) if isinstance(z.get('lift'), (int, float)) and isinstance(z.get('close'), (int, float))
              else 'unknown')
    return {'executed': True, 'orientation_family': chosen, 'orientation_xyzw': q,
            'lift_requested_m': lift, 'lift_achieved_m': lifted,
            'lift_achieved_m_source': 'measured: robot end-effector height after the lift stage minus after the close stage'
                                      if lifted != 'unknown' else 'unknown: the lift or close stage did not run or reported no pose',
            'commanded_fingertip_m': tip.tolist(), 'commanded_gripper_end_m': low.tolist(), 'stages': stages,
            'completed_all_stages': completed_all(stages, len(plan)),
            **({} if len(stages) == len(plan) else {'stopped_at_stage': stages[-1]['stage'], 'stages_not_run': [n for n, _ in plan[len(stages):]]}),
            'observation_id': publisher.current['observation_id'],
            'note': guide('Measured feedback only. Verify lift-off and following from fresh RGB-D; closure is not a grasp.', 'Measured feedback only; closure is not a grasp.')}
