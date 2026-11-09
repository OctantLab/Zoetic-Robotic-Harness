"""Host-only scripted acceptance of harness v2 and the scene_truth fix (no LLM).

Uses scene_truth (privileged run) to script one pick-and-place, then checks the
v2 behaviours. Results are host diagnostics, never shown to a policy.
"""
import json
import math
import numpy as np
from scipy.spatial.transform import Rotation
from formal_io import save
from harness_v2 import FINGERTIP

DOWN = np.array([[0., 1., 0.], [0., 0., -1.], [-1., 0., 0.]])


def run_checks(run, session, publisher, tools, channel, recorder):
    checks = {}; log = []
    robot = session.config.get('robot', 'b601'); tip = FINGERTIP[robot]
    def record(name, value):
        checks[name] = value; save(run/'v2-checks.json', checks); print('CHECK', name, json.dumps(value, default=str)[:600], flush=True)
    def call(name, args):
        out = tools.invoke(name, args); log.append({'tool': name, 'args': args, 'result': out}); save(run/'v2-check-calls.json', log)
        return out
    def truth():
        return {o['label']: o for o in tools.invoke('scene_truth', {})['objects']}
    def block(label):
        b = next((b for b in recorder.blocks() if b['label'] == label), None)
        return np.array(b['position_m']) if b else None
    def bottom_top(o):
        R = Rotation.from_quat([o['orientation_wxyz'][1], o['orientation_wxyz'][2], o['orientation_wxyz'][3], o['orientation_wxyz'][0]])
        v = np.asarray(o['geometry']['oriented_bbox']['vertices'], float) * np.asarray((o.get('layout') or {}).get('scale') or [1, 1, 1], float)
        w = R.apply(v) + np.asarray(o['position_m'])
        return w[:, 2].min(), w[:, 2].max(), w
    def quat_for(jaw_xy):
        yaw = math.atan2(jaw_xy[1], jaw_xy[0])
        return Rotation.from_matrix(Rotation.from_euler('z', yaw).as_matrix() @ DOWN).as_quat().tolist()
    def pose_target(arm, xyz, q, interaction='free_space'):
        return {'targets': {arm: {'position_mode': 'absolute', 'position_m': [float(x) for x in xyz],
                'orientation_mode': 'absolute_quaternion', 'orientation_xyzw': q, 'interaction': interaction}}}
    def st(out):
        r = (out or {}).get('action_result') or ((out or {}).get('tool_result') or {}).get('action_result') or {}
        i = r.get('result') or r
        return i.get('execution_status'), i.get('failure_code')

    # 1. scene_truth coverage incl. fixed geometry objects
    T = truth()
    errs = {k: v.get('error') for k, v in T.items() if v.get('error') or 'position_m' not in v}
    frames = sum(1 for v in T.values() for p in v.get('functional_points_world', []) if 'world_orientation_wxyz' in p)
    geo = {k: v.get('position_m') for k, v in T.items() if v.get('type') == 'geometry'}
    record('scene_truth_fixed_objects', {'passed': not errs and bool(geo), 'errors': errs, 'geometry_objects': geo, 'world_frames': frames})

    # 2. tool surface
    names = {d['name'] for d in tools.definitions()}
    record('v2_tool_surface', {'passed': 'action_query' not in names and {'grasp_and_verify', 'place_and_release'} <= names,
                               'end_turn_present': 'end_turn' in names})

    # 3. gripper idempotency
    a = call('set_gripper', {'targets': {'left': 'open', 'right': 'open'}}); b = call('set_gripper', {'targets': {'left': 'open', 'right': 'open'}})
    record('gripper_idempotent', {'passed': bool(b.get('no_op')) and not a.get('no_op')})

    # 4. reach_map cache and cap
    q = {'arm': 'left', 'x_range_m': [-.3, -.2], 'y_range_m': [-.2, -.1], 'step_m': .1, 'fingertip_z_m': .80}
    r1 = call('reach_map', q); r2 = call('reach_map', q)
    for i in range(5): call('reach_map', dict(q, fingertip_z_m=.81 + .01*i))
    r8 = call('reach_map', dict(q, fingertip_z_m=.9))
    record('reach_map_cache_cap', {'passed': bool(r2.get('cached')) and bool(r8.get('refused')), 'second_cached': r2.get('cached'), 'seventh_distinct': r8})

    # 5. IK auto-degrade on an infeasible far target
    cur = session._proprioception()['end_effectors']['left']['pose_xyz_xyzw']
    far = call('move_to', {'targets': {'left': {'position_m': [cur[0], cur[1] - 0.9, cur[2] + 0.5]}}})
    record('ik_auto_degrade', {'passed': 'auto_degraded' in far, 'detail': far.get('auto_degraded'), 'status': st(far)})
    call('recover_pose', {'targets': {'left': 'home', 'right': 'home'}})

    return checks, T, dict(call=call, truth=truth, block=block, bottom_top=bottom_top, quat_for=quat_for, pose_target=pose_target, st=st, record=record, tip=tip)


def pick_place(run, session, publisher, tools, channel, recorder, label, dest_xy, support_z, h, name):
    """Scripted vertical pinch of `label` (centre, then 4 wall points for hollow parts), grasp_and_verify, place_and_release."""
    T = h['truth'](); o = T[label]; bot, top, w = h['bottom_top'](o)
    c = np.asarray(o['position_m']); arm = 'left' if c[0] < 0 else 'right'
    R = Rotation.from_quat([o['orientation_wxyz'][1], o['orientation_wxyz'][2], o['orientation_wxyz'][3], o['orientation_wxyz'][0]])
    ext = np.asarray(o['geometry']['oriented_bbox'].get('extents') or (w.max(0) - w.min(0)))
    ax = R.apply(np.eye(3)); order = sorted(range(2), key=lambda i: ext[i]); short = ax[order[0]][:2]
    centre = w.mean(0); tipz = max(float(bot + .55*(top - bot)), float(bot) + .006)
    cands = [(centre[:2], short)]
    rad = .42 * float(max(ext[0], ext[1]))
    for ang in (0, 90, 180, 270):
        d = Rotation.from_euler('z', ang, degrees=True).apply([1, 0, 0])[:2]
        cands.append((centre[:2] + rad*d, d))  # wall point, jaw radial
    result = {'label': label, 'arm': arm, 'attempts': []}
    z0 = h['block'](label); g = None
    for xy, jaw in cands:
        att = {'xy': [round(float(x), 4) for x in xy]}
        q = None
        for flip in (0, math.pi):
            jw = Rotation.from_euler('z', flip).apply([jaw[0], jaw[1], 0])[:2]; qq = h['quat_for'](jw)
            s1 = h['st'](h['call']('move_pose', h['pose_target'](arm, [xy[0], xy[1], tipz + h['tip'] + .08], qq)))
            if s1[0] in ('reached', 'completed'): q = qq; break
        att['above'] = s1
        if q is None: result['attempts'].append(att); continue
        h['call']('set_gripper', {'targets': {arm: 'open'}})
        att['descend'] = h['st'](h['call']('move_pose', h['pose_target'](arm, [xy[0], xy[1], tipz + h['tip']], q, 'contact_approach')))
        ee = np.asarray(session._proprioception()['end_effectors'][arm]['pose_xyz_xyzw'][:3])
        g = h['call']('grasp_and_verify', {'arm': arm, 'lift_m': .05, 'hold_ticks': 8})
        z1 = h['block'](label)
        att['holding_estimate'] = g.get('holding_estimate'); att['object_rise_mm'] = round(float(z1[2] - z0[2]) * 1000, 1)
        result['attempts'].append(att)
        if g.get('holding_estimate') and att['object_rise_mm'] > 20:
            offset = z1[:2] - ee[:2]; break
        h['call']('move_pose', {'targets': {arm: {'position_mode': 'delta', 'translation_m': [0, 0, .06], 'position_frame': 'world', 'orientation_mode': 'hold_current'}}})
    else:
        h['record'](name, {'passed': False, **result}); return result
    result['grasp_and_verify'] = {k: g.get(k) for k in ('holding_estimate', 'lift_achieved_m', 'finger_sum_m')}
    below = max(0., float(tipz - bot))  # scripted check knows the grasp height above the object's bottom
    p = h['call']('place_and_release', {'arm': arm, 'target_xy': list(dest_xy), 'support_surface_z_m': float(support_z), 'clearance_m': .004,
                                        'held_below_fingertip_m': round(below, 4)})
    z2 = h['block'](label); expected = np.asarray(dest_xy) + offset
    result['place_and_release'] = {k: p.get(k) for k in ('stages', 'stopped_by_contact_or_limit', 'descent_floor_z_m')}
    result['object_final'] = z2.round(4).tolist(); result['expected_object_xy'] = expected.round(4).tolist()
    result['object_xy_error_mm'] = round(float(np.linalg.norm(z2[:2] - expected)) * 1000, 1)
    result['object_final_rise_mm'] = round(float(z2[2] - z0[2]) * 1000, 1)
    passed = result['object_xy_error_mm'] < 25 and abs(float(z2[2]) - float(support_z) - (float(z0[2]) - float(bot))) < .015
    h['record'](name, {'passed': bool(passed), **result})
    return result

def scenario(run, session, publisher, tools, channel, recorder):
    checks, T, h = run_checks(run, session, publisher, tools, channel, recorder)
    task = session.config['task']
    table_z = float(tools.invoke('scene_truth', {}).get('table', {}).get('height', .765))
    if task == 'play_tic_tac_toe':
        board = next(v for v in T.values() if 'checkerboard' in v['label'])
        cells = {p['key']: p['world'] for p in board.get('functional_points_world', []) if 'cell' in p['key']}
        h['record']('board_cells_from_truth', {'passed': len(cells) >= 9, 'n': len(cells), 'sample': dict(list(cells.items())[:2])})
        target = next((w for k, w in cells.items() if '/cell/4/' in k), None) or list(cells.values())[0]
        piece = next(k for k in T if k.startswith('player_piece'))
        pick_place(run, session, publisher, tools, channel, recorder, piece, target[:2], target[2], h, 'pick_place_piece_on_cell')
        before = {k: h['block'](k) for k in T if k.startswith('opponent_piece')}
        e = h['call']('end_turn', {'max_ticks': 500})
        after = {k: h['block'](k) for k in before}
        moved = {k: round(float(np.linalg.norm(after[k] - before[k])) * 1000) for k in before if before[k] is not None and after[k] is not None}
        h['record']('end_turn_opponent_moves', {'passed': bool(e.get('opponent_moved')) and max(moved.values() or [0]) > 30,
                                                'end_turn': {k: e.get(k) for k in ('ticks_advanced', 'opponent_moved', 'opponent_queue_empty')},
                                                'opponent_piece_displacement_mm': moved})
    else:
        label = next(k for k, v in T.items() if v.get('type') == 'rigid')
        c = np.asarray(T[label]['position_m'])
        pick_place(run, session, publisher, tools, channel, recorder, label, (c[0], c[1] - .07), table_z, h, 'pick_place_object')
    required = [k for k in checks]
    return checks
