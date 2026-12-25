"""Host-only scripted acceptance of the composite tool set and scene_read (no LLM; harness v0.3).

Uses scene_read (coordinates-open run) to script contact and pick-and-place, then checks each
behaviour the v0.3 fixes are about. Results are host diagnostics, never shown to a policy.
"""
import json
import math
import re
import numpy as np
from scipy.spatial.transform import Rotation
from formal_io import save

DOWN = np.array([[0., 1., 0.], [0., 0., -1.], [-1., 0., 0.]])


def helpers(run, session, publisher, tools, channel, recorder):
    checks = {}; log = []
    tip = tools.profile.fingertip
    def record(name, value):
        checks[name] = value; save(run/'acceptance-checks.json', checks); print('CHECK', name, json.dumps(value, default=str)[:600], flush=True)
    def call(name, args):
        out = tools.invoke(name, args); log.append({'tool': name, 'args': args, 'result': out}); save(run/'acceptance-calls.json', log)
        return out
    def _scene_read():
        if getattr(tools, 'registry', None) is not None and tools.registry.definition('scene_read') is not None:
            return tools.invoke('scene_read', {})
        import truth_tools
        return tools.project(truth_tools.scene_truth(session, {}, host_bench=True))
    def truth(): return {o['label']: o for o in _scene_read()['objects']}
    def block(label):
        b = next((b for b in recorder.blocks() if b['label'] == label), None)
        return np.array(b['position_m']) if b else None
    def bottom_top(o):
        R = Rotation.from_quat([o['orientation_wxyz'][1], o['orientation_wxyz'][2], o['orientation_wxyz'][3], o['orientation_wxyz'][0]])
        v = np.asarray(o['geometry']['oriented_bbox']['vertices'], float) * np.asarray((o.get('layout') or {}).get('scale') or [1, 1, 1], float)
        w = R.apply(v) + np.asarray(o['position_m'])
        return w[:, 2].min(), w[:, 2].max(), w
    def quat_for(jaw_xy):
        return Rotation.from_matrix(Rotation.from_euler('z', math.atan2(jaw_xy[1], jaw_xy[0])).as_matrix() @ DOWN).as_quat().tolist()
    def pose_target(arm, xyz, q, interaction='free_space'):
        return {'targets': {arm: {'position_mode': 'absolute', 'position_m': [float(x) for x in xyz],
                'orientation_mode': 'absolute_quaternion', 'orientation_xyzw': q, 'interaction': interaction}}}
    def st(out):
        r = (out or {}).get('action_result') or {}; i = r.get('result') or {}
        return i.get('execution_status') or r.get('state'), i.get('failure_code')
    def ee(arm): return session._proprioception()['end_effectors'][arm]
    return checks, dict(record=record, call=call, calls=log, scene_read=_scene_read, truth=truth, block=block, bottom_top=bottom_top, quat_for=quat_for,
                        pose_target=pose_target, st=st, ee=ee, tip=tip)


def basic_checks(session, tools, h):
    record, call, ee = h['record'], h['call'], h['ee']
    T = h['truth']()
    errs = {k: v.get('error') for k, v in T.items() if v.get('error') or 'position_m' not in v}
    geo = {k: v.get('position_m') for k, v in T.items() if v.get('type') == 'geometry'}
    linked = [p['key'] for v in T.values() for p in v.get('functional_points_world', []) if '@' in p['key']]
    art = [k for k, v in T.items() if v.get('type') == 'articulation']
    record('scene_truth_fixed_objects', {'passed': not errs, 'errors': errs, 'geometry_objects': geo,
                                         'articulations': art, 'link_frame_points': linked[:8], 'link_frame_points_ok': (not art) or bool(linked) or None})
    names = {d['name'] for d in tools.definitions()}
    record('tool_surface', {'passed': not ({'action_query', 'action_cancel'} & names) and {'grasp_and_verify', 'place_and_release'} <= names,
                            'end_turn_present': 'end_turn' in names, 'toolset': tools.toolset,
                            'profile_matches_ora_descriptor': tools.profile.verify_against_ora().get('passed')})
    a = call('set_gripper', {'targets': {'left': 'open', 'right': 'open'}}); b = call('set_gripper', {'targets': {'left': 'open', 'right': 'open'}})
    record('gripper_idempotent', {'passed': bool(b.get('no_op')) and not a.get('no_op')})
    q = {'arm': 'left', 'x_range_m': [-.3, -.2], 'y_range_m': [-.2, -.1], 'step_m': .1, 'fingertip_z_m': .80}
    call('reach_map', q); r2 = call('reach_map', q)
    import composite_tools as _ct
    _cap = _ct.REACH_PER_STATE_FAST if tools.session.config.get('line_motion') else _ct.REACH_PER_STATE
    for i in range(_cap - 1): call('reach_map', dict(q, fingertip_z_m=.81 + .003*i))
    r8 = call('reach_map', dict(q, fingertip_z_m=.9))
    record('reach_map_cache_cap', {'passed': bool(r2.get('cached')) and bool(r8.get('refused'))})
    # A far, infeasible target must NOT move the arm (v0.2 moved it 40% of the way).
    before = np.array(ee('left')['pose_xyz_xyzw'][:3])
    try: far = call('move_to', {'targets': {'left': {'position_m': [float(before[0]), float(before[1] - .9), float(before[2])]}}})
    except Exception as exc: far = {'refused_before_submission': type(exc).__name__}; tools.composite.interrupt_round = tools.composite.interrupt_round or 'refused before submission'
    moved = float(np.linalg.norm(np.array(ee('left')['pose_xyz_xyzw'][:3]) - before))
    if tools.session.config.get('line_motion'):
        # v0.4 line executor: the feasible part of the straight segment is executed by design. What must hold instead: the action is
        # reported as not reached with a line_* code, the arm stopped on the requested line, and the rest of the round is interrupted.
        inner = ((far.get('action_result') or {}).get('result') or {}); code = str(inner.get('failure_code') or '')
        after = np.array(ee('left')['pose_xyz_xyzw'][:3]); direction = np.array([0., -1., 0.])
        off_line = float(np.linalg.norm((after - before) - np.dot(after - before, direction)*direction))
        record('far_infeasible_move_not_executed', {'passed': inner.get('execution_status') != 'reached' and (code.startswith('line_') or 'stall' in code)
               and off_line < .02 and moved < .85 and bool(tools.composite.interrupt_round),
               'semantics': 'line executor: partial execution along the requested segment, reported as not reached',
               'moved_m': round(moved, 4), 'off_line_m': round(off_line, 4), 'failure_code': code,
               'line_motion': {k: (inner.get('line_motion') or {}).get(k) for k in ('planned_fraction', 'blocked', 'path')},
               'interrupt_round': tools.composite.interrupt_round})
    else:
        record('far_infeasible_move_not_executed', {'passed': moved < .005 and (far.get('auto_degraded') or {}).get('applied_fraction') is None
                                                    and bool(tools.composite.interrupt_round),
                                                    'moved_m': round(moved, 4), 'auto_degraded': far.get('auto_degraded'),
                                                    'interrupt_round': tools.composite.interrupt_round})
    tools.composite.interrupt_round = None
    # Closing on nothing: reported empty, gripper stays closed unless asked; placement that cannot get above its target releases nothing.
    g = call('grasp_and_verify', {'arm': 'right', 'lift_m': .02, 'hold_ticks': 2})
    fingers_closed = [float(x) for x in ee('right').get('gripper_finger_qpos', [])]
    p = call('place_and_release', {'arm': 'right', 'target_xy': [float(ee('right')['pose_xyz_xyzw'][0] + 1.5), 0.0], 'support_surface_z_m': .765})
    fingers_after = [float(x) for x in ee('right').get('gripper_finger_qpos', [])]
    g2 = call('grasp_and_verify', {'arm': 'right', 'lift_m': .02, 'hold_ticks': 2, 'reopen_if_empty': True})
    record('empty_close_and_safe_abort', {'passed': g.get('grip_state') == 'empty' and not any(s['stage'] == 'reopen_empty' for s in g['stages'])
                                          and p.get('gripper_opened', p.get('released')) is False and np.allclose(fingers_closed, fingers_after, atol=.002)
                                          and any(s['stage'] == 'reopen_empty' for s in g2['stages']),
                                          'grip_state': g.get('grip_state'), 'finger_sum_m': g.get('finger_sum_m'),
                                          'place_reason': p.get('reason'), 'fingers_before_after': [fingers_closed, fingers_after]})
    tools.composite.interrupt_round = None
    call('recover_pose', {'targets': {'left': 'home', 'right': 'home'}})
    return T


def pick_place(session, tools, recorder, label, dest_xy, support_z, h, name, *, socket_read=None, basket_clearance=None, choose_slot=None):
    """Scripted vertical pinch of `label` (centre, then 4 wall points for hollow parts), grasp_and_verify, place_and_release."""
    T = h['truth'](); o = T[label]; bot, top, w = h['bottom_top'](o); call = h['call']
    c = np.asarray(o['position_m']); arm = 'left' if c[0] < 0 else 'right'
    R = Rotation.from_quat([o['orientation_wxyz'][1], o['orientation_wxyz'][2], o['orientation_wxyz'][3], o['orientation_wxyz'][0]])
    ext = np.asarray(o['geometry']['oriented_bbox'].get('extents') or (w.max(0) - w.min(0)))
    ax = R.apply(np.eye(3)); order = sorted(range(2), key=lambda i: ext[i]); short = ax[order[0]][:2]
    centre = w.mean(0); tipz = max(float(bot + .55*(top - bot)), float(bot) + .006)
    cands = [(centre[:2], short)]; rad = .42 * float(max(ext[0], ext[1]))
    for ang in (0, 90, 180, 270):
        d = Rotation.from_euler('z', ang, degrees=True).apply([1, 0, 0])[:2]; cands.append((centre[:2] + rad*d, d))
    result = {'label': label, 'arm': arm, 'attempts': []}
    z0 = h['block'](label); g = None; offset = None
    for xy, jaw in cands:
        att = {'xy': [round(float(x), 4) for x in xy]}; q = None; s1 = (None, None)
        # Orientations: the jaw-aligned vertical pinch first, then whatever the robot's own reach_map admits here
        # (B601 often needs an outward tilt). Controlled point = fingertip point - fingertip offset along the approach axis.
        options = [h['quat_for'](Rotation.from_euler('z', flip).apply([jaw[0], jaw[1], 0])[:2]) for flip in (0, math.pi)]
        try:
            rm = tools._invoke_inner('reach_map', {'arm': arm, 'x_range_m': [float(xy[0]), float(xy[0])], 'y_range_m': [float(xy[1]), float(xy[1])],
                                                   'step_m': .05, 'fingertip_z_m': float(tipz)})
            options += [f['orientation_xyzw'] for pt in rm.get('points', []) for f in (pt.get('admitted') or [])]
        except Exception as exc: att['reach_map_error'] = type(exc).__name__
        tip_point = np.array([xy[0], xy[1], tipz], float)
        for qq in options:
            approach = Rotation.from_quat(qq).as_matrix()[:, 0]
            if approach[2] > -.5: continue
            ctrl = tip_point - h['tip']*approach
            s1 = h['st'](call('move_pose', h['pose_target'](arm, ctrl + [0, 0, .08], qq)))
            tools.composite.interrupt_round = None
            if s1[0] in ('reached', 'completed'): q = qq; break
        att['above'] = s1; att['options_tried'] = len(options)
        if q is None: result['attempts'].append(att); continue
        att['approach_z'] = round(float(approach[2]), 3)
        call('set_gripper', {'targets': {arm: 'open'}})
        att['descend'] = h['st'](call('move_pose', h['pose_target'](arm, ctrl, q, 'contact_approach')))
        tools.composite.interrupt_round = None
        lift = .05 if basket_clearance is None else min(.12, max(.05, .015-basket_clearance()))
        g = call('grasp_and_verify', {'arm': arm, 'lift_m': lift, 'hold_ticks': 8})
        z1 = h['block'](label); pose_now = h['ee'](arm)['pose_xyz_xyzw']
        tipxy = np.array(pose_now[:2]) + h['tip']*Rotation.from_quat(pose_now[3:]).as_matrix()[:2, 0]
        att['grip_state'] = g.get('grip_state'); att['object_rise_mm'] = round(float(z1[2] - z0[2]) * 1000, 1)
        result['attempts'].append(att)
        if g.get('grip_state') in ('holding', 'thin_or_uncertain') and att['object_rise_mm'] > 20:
            offset = z1[:2] - tipxy; break
        call('set_gripper', {'targets': {arm: 'open'}})
        call('move_pose', {'targets': {arm: {'position_mode': 'delta', 'translation_m': [0, 0, .06], 'position_frame': 'world', 'orientation_mode': 'hold_current'}}})
        tools.composite.interrupt_round = None
    if offset is None:
        h['record'](name, {'passed': False, **result}); return result
    result['grasp_and_verify'] = {k: g.get(k) for k in ('grip_state', 'lift_achieved_m', 'finger_sum_m')}
    if basket_clearance is not None:
        clearance = basket_clearance()
        result['basket_clearance_adjustments'] = []
        for _ in range(3):
            if clearance >= .01:
                break
            delta = min(.03, .022-clearance)
            step = call('move_pose', {'targets': {arm: {'position_mode': 'delta', 'translation_m': [0,0,delta],
                        'position_frame': 'world', 'orientation_mode': 'hold_current', 'interaction': 'precision'}}})
            call('wait_ticks', {'ticks': 4})
            measured = basket_clearance()
            result['basket_clearance_adjustments'].append({'requested_rise_m': delta, 'action': h['st'](step),
                                                            'before_m': clearance, 'after_m': measured})
            progress = measured - clearance
            clearance = measured
            if progress <= .001:
                break
        result['egg_bottom_above_basket_rim_m'] = clearance
        if clearance < .01:
            h['record'](name, {'passed': False, 'reason': 'insufficient_basket_clearance', **result})
            return result
    below = max(0., float(tipz - bot))
    if choose_slot is not None:
        selection = choose_slot(arm)
        if selection.get('center') is None:
            h['record'](name, {'passed': False, 'reason': selection['reason'], **result})
            return result
        dest_xy, support_z = selection['center'][:2], selection['center'][2]
        offset = selection['egg_minus_tip_xy']
        below = selection['held_below_fingertip_m']
        dest_xy = np.asarray(dest_xy) - offset
    p = call('place_and_release', {'arm': arm, 'target_xy': [float(x) for x in dest_xy], 'support_surface_z_m': float(support_z), 'clearance_m': .004,
                                   'held_below_fingertip_m': round(below, 4)})
    z2 = h['block'](label); expected = np.asarray(dest_xy) + offset
    result['place_and_release'] = {k: p.get(k) for k in ('gripper_opened', 'retreated', 'retreat_measured_m', 'finger_opened_by_m', 'stop_reason', 'reason', 'descent_floor_z_m', 'release_fingertip_m')}
    result['place_stages'] = [(s['stage'], s['execution_status'], s.get('failure_code'), s.get('settled_lag_m')) for s in p.get('stages', [])]
    result['object_final'] = z2.round(4).tolist(); result['expected_object_xy'] = expected.round(4).tolist()
    result['object_xy_error_mm'] = round(float(np.linalg.norm(z2[:2] - expected)) * 1000, 1)
    result['object_height_error_mm'] = round((float(z2[2]) - float(support_z) - (float(z0[2]) - float(bot))) * 1000, 1)
    passed = p.get('gripper_opened', p.get('released')) is True and result['object_xy_error_mm'] < 30 and abs(result['object_height_error_mm']) < 15
    if socket_read is not None:
        result['final_socket'] = socket_read()
        final = result['final_socket']
        passed = (p.get('gripper_opened') is True and p.get('retreated') is True
                  and final.get('inside') is True and final.get('socket_id') == final.get('expected'))
        if passed:
            samples = [final]
            for _ in range(5):
                call('wait_ticks', {'ticks': 5})
                samples.append(socket_read())
            span = np.ptp(np.asarray([sample['egg_center_m'] for sample in samples]), axis=0)
            result['post_retreat_observations'] = samples
            result['post_retreat_drift_upper_m'] = float(np.linalg.norm(span))
            passed = (samples[-1]['physics_step'] - samples[0]['physics_step'] >= 250
                      and all(sample.get('inside') is True and sample.get('socket_id') == final['expected']
                              for sample in samples) and result['post_retreat_drift_upper_m'] <= .002)
    h['record'](name, {'passed': bool(passed), **result})
    return result


def model_tools_check(tools, h, text):
    """With isolated perception/grasp models: grounding then grasp proposals must work for this robot."""
    g = h['call']('vision_ground', {'camera': 'head', 'text': text, 'max_candidates': 1})
    refs = re.findall(r'target-[0-9a-f]{24}', json.dumps(g))
    out = {'grounded': bool(refs)}
    if refs:
        for arm in ('left', 'right'):
            plan = h['call']('grasp_plan', {'arm': arm, 'target_ref': refs[0], 'max_candidates': 3})
            out[arm] = {'status': plan.get('status'), 'success': plan.get('success'), 'backend': (plan.get('backend') or {}).get('id'),
                        'compiler': (plan.get('compiler') or {}).get('id'), 'candidates': len(plan.get('candidates') or [])}
    out['passed'] = bool(refs) and any(isinstance(out.get(a), dict) and out[a].get('success') is not False and out[a].get('status') for a in ('left', 'right'))
    h['record']('model_grasp_tools_for_robot', out)


def egg_pick_place(session, tools, recorder, h, objects):
    """Bench-only slot selection, basket clearance and post-release shell section."""
    from egg_pose_audit import _fixed_basket, array, seat_at_plane, socket_contours
    from tube_evaluation import visible_mesh
    from shapely.geometry import MultiPoint
    from isaacsim.core.simulation_manager import SimulationManager
    import omni.usd

    label = session.config.get('acceptance_object') or 'target0'
    records = session.environment.scene_manager.layout_manager.object_records_by_type
    holder = next(row for group in records.values() for row in group.layout_records_by_env[0]
                  if row.get('label') == 'egg_holder')
    view = SimulationManager.get_physics_sim_view().create_articulation_view(str(holder['prim_path']))
    base = list(view.shared_metatype.link_names).index('E_body_5')
    if view.max_dofs != 1:
        h['record']('pick_place_object', {'passed': False, 'reason': 'lid_angle_unavailable'})
        return
    lo,hi = array(view.get_dof_limits())[0,0]
    angle = float(array(view.get_dof_positions())[0,0])
    if not np.isfinite([angle,lo,hi]).all() or hi <= lo or (angle-lo)/(hi-lo) > .1:
        h['record']('pick_place_object', {'passed': False, 'reason': 'tray_lid_not_confirmed_open'})
        return
    stage = omni.usd.get_context().get_stage()
    height, holes = socket_contours(stage, str(view.link_paths[0][base]))
    lid = list(view.shared_metatype.link_names).index('E_lid_25')
    lid_vertices = np.unique(visible_mesh(stage, str(view.link_paths[0][lid])).reshape(-1,3), axis=0)
    idx = None
    def choose_slot(arm):
        from shapely.affinity import rotate, translate
        nonlocal idx
        robot = 'robot0' if arm == 'left' else 'robot1'
        hand = SimulationManager.get_physics_sim_view().create_articulation_view(f'/World/envs/env_0/{robot}/Geometry')
        fingers = []
        for side in ('left','right'):
            link = list(hand.shared_metatype.link_names).index('gripper_'+side)
            joint = list(hand.shared_metatype.dof_names).index('joint_'+side)
            mesh = np.unique(visible_mesh(stage, str(hand.link_paths[0][link])).reshape(-1,3), axis=0)
            fingers.append((side,link,joint,mesh))
        def measure():
            links = array(view.get_link_transforms())[0]
            angle = float(array(view.get_dof_positions())[0,0])
            ratio = (angle-lo)/(hi-lo)
            lid_pose, tray_pose = links[lid], links[base]
            lid_world = Rotation.from_quat(lid_pose[3:]).apply(lid_vertices*.001)+lid_pose[:3]
            lid_shape = MultiPoint(lid_world[:,:2]).convex_hull
            tray_rot = Rotation.from_quat(tray_pose[3:])
            centers = [tray_pose[:3]+tray_rot.apply([poly.centroid.x,poly.centroid.y,height])*.001 for poly in holes]
            others = [h['block'](key) for key in objects if key.startswith('target') and key!=label]
            free = {i:c for i,c in enumerate(centers) if all(np.linalg.norm(v[:2]-c[:2])>.03 for v in others)}
            finger_poses = array(hand.get_link_transforms())[0]
            positions = array(hand.get_dof_positions())[0]
            limits = array(hand.get_dof_limits())[0]
            e = array(egg_view.get_transforms())[0]
            tip_pose = np.asarray(h['ee'](arm)['pose_xyz_xyzw'])
            tip_rot = Rotation.from_quat(tip_pose[3:])
            tip = tip_pose[:3]+tip_rot.apply([h['tip'],0.,0.])
            swept,travel = [],{}
            for side,link,joint,mesh in fingers:
                rot = Rotation.from_quat(finger_poses[link,3:])
                xyz = rot.apply(mesh*.001)+finger_poses[link,:3]
                travel[side] = float(limits[joint,1]-positions[joint])
                # Both B601 finger joints translate along their own local +Z (manufacturer URDF).
                opened = xyz+rot.apply([0.,0.,travel[side]])
                swept.append(MultiPoint(np.vstack([xyz,opened])[:,:2]-e[:2]).convex_hull)
            lowest = e[2] + np.min(vertices@Rotation.from_quat(e[3:]).as_matrix()[2])*.001
            return tip_pose,tip_rot,tip,e,lowest,lid_shape,swept,free,travel,ratio
        history = []
        def finish(reason,center=None):
            h['record']('egg_destination', {'passed':center is not None,'socket':idx,
                       'aperture_center_m':center.tolist() if center is not None else None,
                       'reason':reason,'observations':history,'source':'swept full-open finger meshes, live lid, tray and eggs'})
            return {'reason':reason,'center':center}
        for attempt in range(2):
            pose,rot,tip,e,lowest,lid_shape,swept,free,travel,ratio = measure()
            row = {'physics_step':int(session.backend.physics_step()),'lid_closed_ratio':ratio,
                   'remaining_finger_travel_m':travel,'clearance_m_by_yaw_deg_and_empty_slot':{}}
            history.append(row)
            if not np.isfinite(ratio) or ratio>.1:
                return finish('lid_not_confirmed_open_at_placement')
            if not free:
                return finish('no_empty_egg_socket')
            if attempt:
                relative = rot.inv().apply(e[:3]-tip)
                row['held_egg_relative_position_change_m'] = float(np.linalg.norm(relative-prior_relative))
                if row['held_egg_relative_position_change_m']>.008 or basket_clearance()<.01:
                    return finish('carry_not_verified_after_wrist_rotation')
            measured = []
            for event in h['calls']:
                if event['tool']!='move_pose' or h['st'](event['result'])[0] not in ('reached','completed'):
                    continue
                command = event['args'].get('targets',{}).get(arm,{})
                action = event['result']['action_result']['result']
                actual = action.get('after',{}).get(arm,{}).get('pose_xyz_xyzw')
                desired_xy = command.get('position_m')
                if command.get('position_mode')=='delta' and command.get('position_frame')=='world':
                    prior = action.get('before',{}).get(arm,{}).get('pose_xyz_xyzw')
                    if prior:
                        desired_xy = np.asarray(prior[:2])+command['translation_m'][:2]
                if actual is not None and desired_xy is not None:
                    measured.append({'action_id':action['action_id'],'xy_error_m':float(np.linalg.norm(np.asarray(desired_xy)[:2]-actual[:2]))})
            if not measured:
                return finish('same_arm_tracking_error_unavailable')
            margin = max(.004,max(v['xy_error_m'] for v in measured))
            row.update(measured_xy_errors=measured, screening_margin_m=margin,
                       screening_margin_source='max of this run reached arm XY errors and the 4 mm placement clearance')
            candidates = []
            for yaw in ((0,45,-45,90,-90) if not attempt else (0,)):
                rotated = [rotate(pad,yaw,origin=(0.,0.)) for pad in swept]
                gaps = {i:min(translate(pad,xoff=c[0],yoff=c[1]).distance(lid_shape) for pad in rotated) for i,c in free.items()}
                row['clearance_m_by_yaw_deg_and_empty_slot'][yaw] = gaps
                candidates.extend((gap,yaw,i) for i,gap in gaps.items() if gap>margin)
            if not candidates:
                return finish('no_socket_with_measured_wrist_clearance')
            best = max(v[0] for v in candidates)
            equivalent = [v for v in candidates if best-v[0]<=margin]
            _,yaw,slot = min(equivalent,key=lambda v:(abs(v[1]),np.linalg.norm(free[v[2]][:2]-e[:2])))
            if yaw==0:
                idx = slot
                answer = finish('admitted',free[idx])
                answer.update(egg_minus_tip_xy=e[:2]-tip[:2],held_below_fingertip_m=max(0.,tip[2]-lowest))
                return answer
            prior_relative = rot.inv().apply(e[:3]-tip)
            desired = (Rotation.from_euler('z',yaw,degrees=True)*rot).as_quat().tolist()
            movement = h['call']('move_pose', h['pose_target'](arm,pose[:3],desired,'precision'))
            row['wrist_rotation_deg'] = yaw
            row['wrist_rotation_status'] = h['st'](movement)
            if row['wrist_rotation_status'][0] not in ('reached','completed'):
                return finish('wrist_rotation_not_reached')
            h['call']('wait_ticks',{'ticks':4})
        raise RuntimeError('slot selection exhausted without a measured result')
    egg_record = next(row for group in records.values() for row in group.layout_records_by_env[0]
                      if row.get('label') == label)
    egg_path = str(egg_record['prim_path'])
    egg_view = SimulationManager.get_physics_sim_view().create_rigid_body_view(egg_path)
    mesh = visible_mesh(omni.usd.get_context().get_stage(), egg_path)
    vertices, faces = np.unique(mesh.reshape(-1,3), axis=0, return_inverse=True)
    basket_paths = {str(row['prim_path']) for group in records.values() for row in group.layout_records_by_env[0]
                    if '/egg_basket/' in str(row.get('prim_path'))}
    if len(basket_paths) != 1:
        raise ValueError('expected one calibrated egg basket')
    basket_path = basket_paths.pop()
    basket = _fixed_basket(stage,basket_path)
    basket_vertices = visible_mesh(stage,basket_path).reshape(-1,3)
    rim = basket[2]+np.max(basket_vertices @ Rotation.from_quat(basket[3:]).as_matrix()[2])*.001
    def basket_clearance():
        egg_pose = array(egg_view.get_transforms())[0]
        low = np.min(vertices @ Rotation.from_quat(egg_pose[3:]).as_matrix()[2])
        return float(egg_pose[2]+low*.001-rim)
    def read_socket():
        tray = array(view.get_link_transforms())[0,base]
        e = array(egg_view.get_transforms())[0]
        inv = Rotation.from_quat(tray[3:]).inv()
        local = (inv * Rotation.from_quat(e[3:])).apply(vertices) + inv.apply(e[:3]-tray[:3])*1000
        result = seat_at_plane(local,faces.reshape(-1,3),height,holes)
        result.update(expected=f'socket_{idx}', egg_center_m=e[:3].tolist(),
                      physics_step=int(session.backend.physics_step()))
        return result
    pick_place(session, tools, recorder, label, None, None, h, 'pick_place_object',
               socket_read=read_socket, basket_clearance=basket_clearance, choose_slot=choose_slot)


def scenario(run, session, publisher, tools, channel, recorder):
    checks, h = helpers(run, session, publisher, tools, channel, recorder)
    if tools.composite is None: raise RuntimeError('acceptance checks need the composite tool set')
    T = basic_checks(session, tools, h)
    task = session.config['task']
    table_z = float(h['scene_read']().get('table', {}).get('height', .765))
    if tools.models_enabled:
        words = {'arrange_largest_number': 'yellow digit', 'play_tic_tac_toe': 'ring', 'deposit_coin': 'coin'}
        model_tools_check(tools, h, words.get(task, 'object on the table'))
    if task == 'play_tic_tac_toe':
        board = next(v for v in T.values() if 'checkerboard' in v['label'])
        cells = {p['key']: p['world'] for p in board.get('functional_points_world', []) if 'cell' in p['key']}
        h['record']('board_cells_from_truth', {'passed': len(cells) >= 9, 'n': len(cells)})
        target = next((w for k, w in cells.items() if '/cell/4/' in k), None) or list(cells.values())[0]
        piece = next(k for k in T if k.startswith('player_piece'))
        pick_place(session, tools, recorder, piece, target[:2], target[2], h, 'pick_place_piece_on_cell')
        before = {k: h['block'](k) for k in T if k.startswith('opponent_piece')}
        e = h['call']('end_turn', {'max_ticks': 500})
        after = {k: h['block'](k) for k in before}
        moved = {k: round(float(np.linalg.norm(after[k] - before[k])) * 1000) for k in before if before[k] is not None and after[k] is not None}
        h['record']('end_turn_opponent_moves', {'passed': bool(e.get('opponent_moved')) and max(moved.values() or [0]) > 30,
                                                'end_turn': {k: e.get(k) for k in ('ticks_advanced', 'opponent_moved', 'opponent_queue_empty')},
                                                'opponent_piece_displacement_mm': moved})
    elif task == 'fill_egg_holder':
        egg_pick_place(session, tools, recorder, h, T)
    else:
        rigid = [k for k, v in T.items() if v.get('type') == 'rigid']
        label = session.config.get('acceptance_object') or rigid[0]
        c = np.asarray(T[label]['position_m'])
        pick_place(session, tools, recorder, label, (c[0], c[1] - .07), table_z, h, 'pick_place_object')
    return checks
