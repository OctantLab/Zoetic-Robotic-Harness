"""Straight-line, streamed single-arm motion (harness v0.4).

Why: the stock executor writes one final joint target and lets every joint drive run to it
independently. Between two wrist orientations that path can dip far below both ends (v0.3.3:
fingers hit the table at 186 N while the action ended "reached"), and a target whose nearest IK
solution is more than the jump bound away is refused outright even when most of the way is fine.

What this does instead, for a single-arm move_pose when the robot profile enables it:
  1. plan: interpolate the controlled frame on a straight Cartesian line (slerp for orientation)
     in short hops and solve IK hop by hop, each from the previous solution, each hop screened by
     the same self / other-arm path screen as before. Planning stops at the first hop that has
     no continuous admitted solution; everything before it is kept.
  2. execute: stream the joint waypoints, one per native tick, paced by the measured tracking
     error, and stop early when the arm stops making progress (obstruction).
  3. report: reached, or how far along the line the arm got and what stopped it.

When the jaws are open and the line is blocked, the same jaw line turned 180 degrees about the
approach axis (a parallel jaw is symmetric) is planned too and used if it goes further.

Robot-only: no scene geometry or simulator truth enters. Not a collision certificate for the
scene or for a held object; it only plans the hand on the straight segment the policy asked for (receipts report the
measured distance from that segment separately, v0.4.50).
"""
import math
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

HOP_M = .01             # Cartesian hop
HOP_RAD = .06
HOP_JOINT_LIMIT_RAD = .35  # a 10 mm hop needing more joint travel than this is an IK branch change
DENSE_RAD = .01         # streamed waypoint spacing (max joint change)
SPEED_RAD_PER_TICK = .05   # 1.25 rad/s at 25 Hz
LEAD_RAD = .12          # how far the command may run ahead of the measured joints
STALL_TICKS = 8
STALL_STEP_RAD = .002
SETTLE_TICKS = 15
MAX_HOPS = 160


def _kin(session):
    """Robot-only kinematics handle of this run's backend (T2 step 10); no simulator module is imported here."""
    return session.backend.kinematics()


def _options(session):
    """Table plane, speed scale and stored joint goals handed over by the tools (T2 step 9; motion_options.py)."""
    return session.backend.motion


def flipped(pose, approach_axis=(1., 0., 0.)):
    """The same jaw line with the gripper turned 180 degrees about its approach axis."""
    q = Rotation.from_quat(pose[3:]) * Rotation.from_rotvec(math.pi * np.asarray(approach_axis, float))
    return [*map(float, pose[:3]), *map(float, q.as_quat())]


def joint_margin(solved_or_limits, joints, names=None):
    limits = np.asarray(solved_or_limits, float); q = np.asarray(joints, float)
    margin = np.minimum(q - limits[:, 0], limits[:, 1] - q); i = int(np.argmin(margin))
    return {'joint': (names[i] if names else f'joint{i + 1}'), 'margin_rad': float(margin[i]),
            'value_rad': float(q[i]), 'limits_rad': [float(v) for v in limits[i]]}


def _block(solved, reference, hop_limit):
    """Why one hop has no continuous admitted solution, in terms the policy can act on."""
    outcome = (solved.get('ik_selection') or {}).get('outcome')
    names = solved.get('joint_names'); limits = solved.get('joint_limits')
    out = {'reason': outcome or 'no_solution'}
    q = solved.get('joint_target')
    if q is not None:  # a valid endpoint exists but only on a different IK branch
        delta = np.asarray(q, float) - np.asarray(reference, float); i = int(np.argmax(np.abs(delta)))
        out.update(reason='joint_branch_change', joint=names[i] if names else f'joint{i + 1}',
                   needed_joint_change_rad=float(delta[i]), hop_limit_rad=hop_limit)
    if limits is not None:
        out['at_block'] = joint_margin(limits, reference, names)
    rows = solved.get('candidates') or []
    counts = {}
    for row in rows:
        # v0.4.45: a candidate beyond the nearest SCREENED_CANDIDATES was never checked. Until v0.4.44 it was counted under
        # self_collision_path, which made a hop look like many self-collisions (for example 22) when two were found.
        name = 'not_screened' if (row.get('path_clearance') or {}).get('not_screened') else (row.get('rejection') or 'admitted')
        counts[name] = counts.get(name, 0) + 1
    out['candidate_rejections'] = counts
    for row in rows:
        clearance = row.get('path_clearance')
        if clearance and clearance.get('status') != 'clear' and not clearance.get('not_screened'):
            out['collision_pair'], out['min_clearance_m'] = collision_evidence(clearance)
            break
    return out


def collision_evidence(clearance):
    """(the two bodies, their smallest distance) of one refused path. v0.4.45: when the path was refused for the other arm
    the pair and distance of the arm-versus-arm screen are reported. Until v0.4.44 the same-arm pair (link3/link5) and its
    positive distance were reported for such a refusal, because the same-arm part of the evidence was read first."""
    between = clearance.get('inter_arm') or {}
    if clearance.get('status') == 'inter_arm_collision' or (between.get('status') == 'inter_arm_collision' and clearance.get('status') != 'self_collision'):
        return between.get('limiting_links') or clearance.get('limiting_links'), between.get('min_clearance_m', clearance.get('min_clearance_m'))
    return (clearance.get('limiting_pair') or between.get('limiting_links'),
            clearance.get('min_clearance_m', between.get('min_clearance_m')))


SCREENED_CANDIDATES = 2  # per hop: the nearest IK solutions only; farther ones are other arm configurations


def hop_solver(session, arm, static_other_arm=True):
    """One bounded IK selection per hop, like ik.solve_ik, but the path screen is built once for the whole line and
    only the nearest candidates are screened (v0.4 bench: screening every seed cost 1-4 s per hop near the elbow limit)."""
    kin = _kin(session); limits = kin.limits(arm)
    screen, other = kin.path_screen(arm, static_other_arm=static_other_arm)
    names = kin.joint_names(arm)

    timing = {'sdk_s': 0., 'select_s': 0., 'screens': 0}

    def solve(pose, current, limit):
        import time
        current = np.asarray(current, float); t0 = time.monotonic()
        candidates = kin.ik_candidates(arm, current, pose)
        timing['sdk_s'] += time.monotonic() - t0; t0 = time.monotonic()
        if candidates['joint_names'] != names: raise RuntimeError('SDK IK active order differs from the controlled articulation')
        calls = [0]

        def clearance(q):
            calls[0] += 1
            if calls[0] > SCREENED_CANDIDATES: return {'status': 'self_collision', 'not_screened': True}
            timing['screens'] += 1
            return screen(current.tolist(), q)

        out = kin.select(arm, candidates=candidates, current=current, limits=limits, target=pose,
                         jump_limit_rad=limit, path_clearance=clearance,
                         canonical_jump_limit_rad=kin.local_jump_limit(), screens_other_arm=other is not None)
        timing['select_s'] += time.monotonic() - t0
        return out

    solve.timing = timing
    return solve


def _advice(text):
    """Advice attached to a result; absent in clean mode (prompt_mode.py)."""
    import prompt_mode
    return {} if prompt_mode.CLEAN else {'advice': text}


def plan_line(session, arm, target, *, start_joints=None, static_other_arm=True, max_hops=MAX_HOPS):
    """Chain IK along the straight line from the arm's current controlled-frame pose to ``target``."""
    kin = _kin(session)
    solve_hop = hop_solver(session, arm, static_other_arm)
    q0 = list(kin.measured_joints(arm) if start_joints is None else start_joints)
    start = kin.fk(arm, q0)
    distance, angle = kin.pose_error(target, start)
    hops = int(max(1, math.ceil(max(distance / HOP_M, angle / HOP_RAD))))
    if hops > max_hops:
        return {'complete': False, 'fraction': 0., 'waypoints': [q0], 'poses': [list(start)], 'solves': 0,
                'blocked': {'reason': 'line_too_long', 'hops': hops, 'max_hops': max_hops}, 'distance_m': distance, 'angle_rad': angle}
    p0, p1 = np.asarray(start[:3], float), np.asarray(target[:3], float)
    slerp = Slerp([0., 1.], Rotation.from_quat([start[3:], list(target[3:])]))

    def pose_at(f):
        return [*map(float, p0 + (p1 - p0) * f), *map(float, slerp([f])[0].as_quat())]

    waypoints, poses, fractions, solves, blocked = [q0], [list(start)], [0.], 0, None
    limits = names = None
    k = 0.
    while k < hops - 1e-9:
        step = 1.
        while True:
            f = min(1., (k + step) / hops); pose = pose_at(f)
            solved = solve_hop(pose, waypoints[-1], HOP_JOINT_LIMIT_RAD * max(step, .5))
            solves += 1; limits = solved.get('joint_limits', limits); names = solved.get('joint_names', names)
            ok = solved['joint_target'] is not None and solved['ik_selection']['outcome'] == 'admitted' \
                and solved['joint_delta_rad'] <= HOP_JOINT_LIMIT_RAD
            if ok or step <= .25: break
            step /= 2.  # creep up to whatever stops the line
        if not ok:
            blocked = _block(solved, waypoints[-1], HOP_JOINT_LIMIT_RAD); break
        waypoints.append([float(v) for v in solved['joint_target']]); poses.append(pose); fractions.append(f)
        k += step
    out = {'complete': blocked is None, 'fraction': float(fractions[-1]), 'waypoints': waypoints, 'poses': poses,
           'solves': solves, 'blocked': blocked, 'distance_m': distance, 'angle_rad': angle, 'hops': hops,
           'timing': {k: round(v, 3) if isinstance(v, float) else v for k, v in solve_hop.timing.items()}}
    if limits is not None:
        out['end_joint_margin'] = joint_margin(limits, waypoints[-1], names)
    return out


def plan_joint(session, arm, target, *, static_other_arm=True):
    """Fallback for a reconfiguration no straight line can do: the stock global IK choice, then
    the straight joint line to it, refused when the hand would dip below both of its ends."""
    kin = _kin(session); jump = kin.global_jump_limit()
    q0 = np.asarray(kin.measured_joints(arm), float)
    solved = kin.solve(arm, target, static_other_arm=static_other_arm)
    if solved['joint_target'] is None or solved['ik_selection']['outcome'] != 'admitted':
        return {'complete': False, 'blocked': _block(solved, q0, jump), 'waypoints': [q0.tolist()]}
    q1 = np.asarray(solved['joint_target'], float)
    if float(np.max(np.abs(q1 - q0))) > jump:
        return {'complete': False, 'blocked': _block(solved, q0, jump), 'waypoints': [q0.tolist()]}
    n = int(max(2, math.ceil(float(np.max(np.abs(q1 - q0))) / .1)))
    heights = [kin.fk(arm, (q0 + (q1 - q0) * i / n).tolist())[2] for i in range(n + 1)]
    refused, dip = dip_refused(_options(session).table_top_z_m, heights)
    if refused:
        return {'complete': False, 'waypoints': [q0.tolist()],
                'blocked': {'reason': 'joint_path_dips', 'dip_below_both_ends_m': float(dip), 'limit_m': DIP_LIMIT_M,
                            **_advice('go through an intermediate pose (for example lift first, turn the wrist there, then descend)')}}
    return {'complete': True, 'blocked': None, 'fraction': 1., 'waypoints': [q0.tolist(), q1.tolist()], 'joint_space': True,
            'dip_below_both_ends_m': float(dip)}


SHORT_MOVE_ARRIVAL_MAX_M = .01
SHORT_MOVE_MAX_TURN_RAD = .1
DIP_LIMIT_M = .015
#: A joint-space route may swing the controlled frame lower than both ends when it stays this far above the table top
#: (the fingertips reach 0.23 m beyond that frame): v0.4.5, for wrist detours high in the air.
DIP_FREE_ABOVE_TABLE_M = .40


def dip_refused(table, heights):
    """``table``: table top height the executor was given (motion options), or None when it has none."""
    dip = min(heights[0], heights[-1]) - min(heights)
    high = table is not None and min(heights) >= float(table) + DIP_FREE_ABOVE_TABLE_M
    return (dip > DIP_LIMIT_M and not high), float(dip)
#: Forearm-roll (joint4) values tried as a way around the link3/link5 contact bands. The link3-link5 gap depends on joint4 and
#: joint5 only; on the manufacturer hulls it is free for every joint5 when joint4 is in about [0.5, 1.25] or below -0.85 rad.
WRIST_DETOUR_JOINT4_RAD = (.65, .95, -1.0, -1.3)


def plan_detour(session, arm, target, *, static_other_arm=True, goal_joints=None):
    """Free-space route around the forearm/wrist contact: roll joint4 to a value where joint5 is unobstructed, move the other
    joints there, roll back. Used only when both the straight line and the straight joint line are refused. Each of the three
    joint segments passes the same robot screen as any other move, and the hand may not dip below both ends."""
    kin = _kin(session); limits = np.asarray(kin.limits(arm), float)
    q0 = np.asarray(kin.measured_joints(arm), float)
    model = kin.self_model(arm)
    other = kin.other_arm(arm); between = held = None
    if static_other_arm and other is not None:
        between = kin.inter_arm_screen(); held = np.asarray(kin.measured_joints(other), float)

    def endpoint(q):
        gap, pair = model.clearance(np.asarray(q, float))
        if gap < 0: return {'status': 'self_collision', 'min_clearance_m': gap, 'limiting_pair': list(pair)}
        if between is not None:
            value, links = between.clearance({arm: np.asarray(q, float), other: held})
            if value < between.minimum_clearance_m:
                return {'status': 'inter_arm_collision', 'inter_arm': {'min_clearance_m': value, 'limiting_links': links}}
        return {'status': 'clear', 'min_clearance_m': gap}

    if goal_joints is not None:
        q1 = np.asarray(goal_joints, float)  # a stored joint state (the way home): no IK choice to make
    else:
        candidates = kin.ik_candidates(arm, q0, target)
        solved = kin.select(arm, candidates=candidates, current=q0, limits=limits, target=target, jump_limit_rad=4 * np.pi,
                            path_clearance=endpoint, canonical_jump_limit_rad=4 * np.pi)
        if solved['joint_target'] is None or solved['ik_selection']['outcome'] != 'admitted':
            return {'complete': False, 'blocked': _block(solved, q0, 4 * np.pi), 'waypoints': [q0.tolist()]}
        q1 = np.asarray(solved['joint_target'], float)
    screen, _ = kin.path_screen(arm, static_other_arm=static_other_arm)
    tried = []

    def check(route):
        for first, last in zip(route, route[1:]):
            if float(np.max(np.abs(last - first))) < 1e-6: continue
            evidence = screen(first.tolist(), last.tolist())
            if evidence.get('status') != 'clear':
                # v0.4.46 (Codex review 2026-11-17, item 09): the same-arm pair was read first here too, so a route refused
                # for the other arm (2 mm between the arms, 20 mm inside the arm) was recorded as link3/link5. The pair and
                # the distance now come from the part of the evidence that refused it, as on the straight path (v0.4.45).
                pair, distance = collision_evidence(evidence)
                return {'status': evidence.get('status'), 'pair': pair, 'min_clearance_m': distance}, 0.
        heights = []
        for first, last in zip(route, route[1:]):
            n = int(max(2, math.ceil(float(np.max(np.abs(last - first))) / .1)))
            heights += [kin.fk(arm, (first + (last - first) * i / n).tolist())[2] for i in range(n + 1)]
        dipped, dip = dip_refused(_options(session).table_top_z_m, heights)
        return ({'status': 'joint_path_dips', 'dip_below_both_ends_m': float(dip)} if dipped else None), dip

    routes = [('straight', None, None, [q0, q1])] if goal_joints is not None else []
    # Wrist (joint5) values the detour may first move to when the forearm roll cannot start where the wrist is, for example
    # with the arm resting on the contact after a stall: out past the contact band on either side, or the middle.
    starts = [None] + [v for v in (math.copysign(.95, q0[4]) if abs(q0[4]) > .1 else .95, -math.copysign(.95, q0[4]) if abs(q0[4]) > .1 else -.95, 0.)
                       if limits[4, 0] + .05 <= v <= limits[4, 1] - .05]
    for wrist in starts:
        for via in WRIST_DETOUR_JOINT4_RAD:
            if not limits[3, 0] + .05 <= via <= limits[3, 1] - .05: continue
            head = q0.copy()
            if wrist is not None: head[4] = wrist
            qa, qb = head.copy(), q1.copy(); qa[3] = qb[3] = via
            routes.append(('roll', via, wrist, [q0, qa, qb, q1] if wrist is None else [q0, head, qa, qb, q1]))
    for kind, via, wrist, route in routes:
        refusal, dip = check(route)
        tried.append({'route': kind, 'joint4_via_rad': via, 'joint5_first_rad': wrist, **(refusal or {'status': 'clear'})})
        if refusal is None:
            return {'complete': True, 'blocked': None, 'fraction': 1., 'waypoints': [q.tolist() for q in route], 'joint_space': True,
                    'detour': None if kind == 'straight' else {'joint4_via_rad': via, 'joint5_first_rad': wrist,
                               'reason': 'forearm roll moved aside so the wrist clears the forearm, then restored'},
                    'dip_below_both_ends_m': float(dip)}
    return {'complete': False, 'waypoints': [q0.tolist()], 'blocked': {'reason': 'no_clear_wrist_detour', 'tried': tried}}



def densify(waypoints):
    out = [np.asarray(waypoints[0], float)]
    for a, b in zip(waypoints[:-1], waypoints[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = int(max(1, math.ceil(float(np.max(np.abs(b - a))) / DENSE_RAD)))
        out.extend(a + (b - a) * i / n for i in range(1, n + 1))
    return np.asarray(out)


def off_segment_m(points, start, target):
    """Largest distance (m) of ``points`` from the finite segment start-target (a point when the two coincide)."""
    a = np.asarray(start, float)[:3]; b = np.asarray(target, float)[:3]; pts = np.asarray(points, float).reshape(-1, 3)[:, :3]
    d = b - a; L2 = float(d @ d)
    f = np.clip((pts - a) @ d / L2, 0., 1.)[:, None] if L2 > 1e-12 else np.zeros((len(pts), 1))
    return float(np.max(np.linalg.norm(pts - (a + f * d), axis=1))) if len(pts) else 0.


def stream(execution, arm, waypoints, final_pose, *, segment='line', requested=None):
    """Drive the arm through ``waypoints``; returns how it ended. Uses the session's journaled native loop.

    v0.4.50 (Codex review of v0.4.49, item 08): with ``requested=(start pose, target pose)`` the result also carries
    ``max_off_segment_m``: the largest distance of the measured hand position (the robot's own end-effector reading, the
    pose the model is given) from that finite segment, over the start reading, the reading after every native tick seen by
    the arrival test, and the final reading. Physics sub-steps between ticks are not sampled."""
    session = execution.session; key = execution.arm_key(arm); kin = _kin(session)
    hand = [] if requested is None else [np.asarray(requested[0], float)[:3]]
    dense = densify(waypoints); last = len(dense) - 1
    coarse = kin.pose_arrival(final_pose)
    # v0.4.8: the stock arrival test accepts 10 mm. A 5-11 mm correction started inside that radius and was ended after two
    # ticks with about half the commanded displacement (v0.4.6 deposit_coin/formal-8a2b394b). While streaming, a move must now
    # come within a fifth of its own length (1 mm at least, 10 mm at most) before it is ended early; a move that stops short of
    # that still ends when the arm is no longer moving, as before.
    # Only for moves that are mostly a translation: a wrist turn that starts a few millimetres off its target would otherwise
    # spend 8-10 extra ticks removing that offset (bench arrange_largest_number/calibration-84724720).
    goal_xyz = np.asarray(final_pose[:3], float)
    travel, turn = kin.pose_error(final_pose, session.backend.proprioception()['end_effectors'][arm]['pose_xyz_xyzw'])
    tight = min(SHORT_MOVE_ARRIVAL_MAX_M, max(.001, .2 * travel)) if travel >= .002 and turn < SHORT_MOVE_MAX_TURN_RAD else None

    def arrived(ee):
        if not coarse(ee): return False
        return tight is None or float(np.linalg.norm(np.asarray(ee['pose_xyz_xyzw'][:3], float) - goal_xyz)) <= tight
    state = {'idx': 0, 'prog': 0, 'still': 0, 'prev': dense[0].copy(), 'stalled': False, 'holding': False, 'end_ticks': 0, 'max_lag': 0.}
    control = {key: {'position': dense[min(1, last)].tolist()}}; state['idx'] = min(1, last)
    scale = float(_options(session).speed_scale or 1.)  # composites carrying a held object ask for a gentler stream
    per_tick = max(1, int(round(SPEED_RAD_PER_TICK * scale / DENSE_RAD)))

    def after_tick(current):
        if requested is not None:
            try: hand.append(np.asarray(current[arm]['pose_xyz_xyzw'][:3], float))
            except Exception: pass
        q = np.asarray(current[arm]['arm_joint_qpos'], float)
        if state['holding']: return True
        window = dense[state['prog']:state['idx'] + 1]
        j = state['prog'] + int(np.argmin(np.max(np.abs(window - q), axis=1)))
        moved = float(np.max(np.abs(q - state['prev']))); state['prev'] = q
        state['max_lag'] = max(state['max_lag'], float(np.max(np.abs(dense[state['idx']] - q))))
        if j > state['prog'] or moved >= STALL_STEP_RAD: state['still'] = 0
        else: state['still'] += 1
        state['prog'] = max(state['prog'], j)
        if state['idx'] >= last:
            state['end_ticks'] += 1
            if arrived(current[arm]): return True
            if state['still'] >= 3 or state['end_ticks'] >= SETTLE_TICKS:
                # At the end of the line and no longer moving: close enough is decided by the caller.
                state['stalled'] = not coarse(current[arm]) and float(np.max(np.abs(dense[last] - q))) > .02
                if state['stalled']:
                    control[key] = {'position': q.tolist()}; state['holding'] = True; return False
                return True
            return False
        if state['still'] >= STALL_TICKS:
            state['stalled'] = True; control[key] = {'position': q.tolist()}; state['holding'] = True
            return False
        steps = 0
        while state['idx'] < last and steps < per_tick and float(np.max(np.abs(dense[state['idx'] + 1] - q))) <= LEAD_RAD:
            state['idx'] += 1; steps += 1
        control[key] = {'position': dense[state['idx']].tolist()}
        return False

    episode = session.backend.budget(); remaining_episode = episode.ticks_allowed - episode.ticks_used  # may be negative, as before
    budget = int(min(max(1, remaining_episode), math.ceil(last / per_tick) * 3 + SETTLE_TICKS + STALL_TICKS + 10))
    used = session.backend.run_control(   # T2 step 5: through the backend (same call; the stop condition is in its loop)
        action_id=str(execution.action['action_id']), control=control, held_targets=execution.held_targets,
        journal=execution.journal, tracking=execution.tracking, segment=segment, reached=after_tick, budget=budget)
    execution.used += used
    after = session.backend.proprioception()['end_effectors']
    reached = bool(coarse(after[arm]))
    distance, angle = kin.pose_error(final_pose, after[arm]['pose_xyz_xyzw'])
    held = (not reached) and (state['stalled'] or state['idx'] < last)
    if held and not state['holding'] and not session.is_terminal:
        # Budget or cancellation ended the stream mid-way: the plant must hold where the arm is, not chase the last waypoint.
        session.backend.retain_arm_target(arm, [float(v) for v in after[arm]['arm_joint_qpos']])  # T2 step 4: same write, in the backend
    session.backend.record_pose_target(arm, after[arm]['pose_xyz_xyzw'] if held else final_pose)  # T2 step 9: same write, in the backend
    execution.segments[arm].append({
        'segment': segment, 'target_pose_xyz_xyzw': [float(v) for v in final_pose], 'joint_target': dense[last].tolist(),
        'native_actions': used, 'reached': reached, 'position_error_m': distance, 'orientation_error_rad': angle,
        'streamed_waypoints': int(last + 1), 'commanded_waypoint': int(state['idx']), 'max_tracking_lag_rad': float(state['max_lag'])})
    out = {'reached': reached, 'stalled': bool(state['stalled']), 'ticks': used, 'budget': budget,
           'stream_fraction': state['prog'] / max(last, 1), 'position_error_m': distance, 'orientation_error_rad': angle,
           'budget_exhausted': used >= budget and not reached and not state['stalled']}
    if requested is not None:
        try:
            hand.append(np.asarray(after[arm]['pose_xyz_xyzw'][:3], float))
            out['max_off_segment_m'] = off_segment_m(hand, requested[0], requested[1])   # v0.4.51: as measured, not rounded
        except Exception:
            out['max_off_segment_m'] = 'unknown'
    return out


#: The planned path, per chosen path: (machine field, sentence of the receipt). v0.4.50 (Codex review of v0.4.49, item 08): the
#: sentence of the straight kinds names the plan only; until v0.4.49 it said "hand kept on the straight segment between start
#: and target" although the measured hand left that segment by more than 10 mm in 16 of 67 such receipts (GPU bench
#: push_T/calibration-71c3180d). What was measured is added by measured_note(). The joint-space sentences say "was not
#: planned to" instead of "did not" for the same reason.
HAND_PATH = {
    'requested': ('straight_segment', 'planned as a straight segment between start and target'),
    'turned_180': ('straight_segment', 'planned as a straight segment between start and target'),
    'joint_space': ('joint_space', 'the joints moved in a straight line in joint space; the hand was not planned to stay on the straight segment between start and target'),
    'wrist_detour': ('joint_space_detour', 'the joints moved by a detour with the forearm rolled aside and back; the hand was not planned to stay on the straight segment between start and target'),
    'wrist_detour_partial': ('joint_space_detour', 'the joints moved by a detour to a point part-way along the requested segment; the hand was not planned to stay on that segment on the way'),
    'joint_goal': ('joint_space', 'the joints moved to a stored joint state; the hand was not planned to follow a straight segment'),
}


#: Where the measured distance of a receipt comes from (written into the receipt beside the number).
MEASURED_SOURCE = 'measured: robot end-effector reading at the start, after every control step and at the end'


def measured_note(measured):
    """The measured half of the receipt sentence. v0.4.51 (user 2026-11-17): the number as measured and nothing else; v0.4.50
    compared it with 10 mm and said "stayed within 10 mm". Whether a distance is acceptable is for the model to judge."""
    if not isinstance(measured, (int, float)):return 'largest distance of the hand from the requested segment: not measured'
    return f'measured largest distance of the hand from the requested segment: {measured * 1000:.3f} mm'


def jaws_open(session, arm, measured):
    """True when the jaw is at (or near) its open directive: nothing can be held, so the symmetric turn is free."""
    try:
        directive = session.backend.gripper_directive(arm); opening = float(measured[arm]['gripper'])
    except Exception:
        return False
    return directive >= .6 and opening >= .5


def execute(execution, targets, interactions, original, config):
    """Replacement for sparse_motion._execute_pose_targets for a single-arm move_pose."""
    session = execution.session; backend = session.backend
    arm = execution.arms[0]; pose = backend.pose_list(targets[arm]); interaction = interactions[arm]
    common = {'interactions': interactions}
    axis = _kin(session).workspace_violation(pose, session.config.get('workspace_bounds_m'))
    if axis is not None:
        return execution.finish(status='plan_rejected', strategy=None, stage='plan_validation', code=f'workspace_target_{axis}',
                                executor=None, target_poses={arm: pose}, **common)
    goal = _options(session).take_goal_joints(arm)
    if goal is not None:
        # The way to a stored joint state (home) whose straight joint line is blocked by the robot itself (v0.4.4).
        plans = {'joint_goal': plan_detour(session, arm, pose, goal_joints=goal)}
        chosen, used_pose = 'joint_goal', pose
    else:
        plans = {'requested': plan_line(session, arm, pose)}
        chosen, used_pose = 'requested', pose
    symmetric = bool(config.get('symmetric_jaw', True)) and jaws_open(session, arm, execution.before)
    # The half turn only helps when a wrist joint ran into its range; for other blocks it costs ~50 IK solves for nothing.
    if goal is None and not plans['requested']['complete'] and symmetric and (plans['requested']['blocked'] or {}).get('reason') == 'joint_branch_change':
        alt = flipped(pose, config.get('approach_axis', (1., 0., 0.)))
        plans['turned_180'] = plan_line(session, arm, alt)
        # Only a complete turned plan is used: a partial one would leave the wrist somewhere between the two orientations.
        if plans['turned_180']['complete']:
            chosen, used_pose = 'turned_180', alt
    plan = plans[chosen]
    if goal is None and not plan['complete'] and interaction == 'free_space':
        joint = plan_joint(session, arm, pose)
        plans['joint_space'] = joint
        if joint['complete']: chosen, used_pose, plan = 'joint_space', pose, joint
        else:
            detour = plan_detour(session, arm, pose); plans['wrist_detour'] = detour
            if detour['complete']: chosen, used_pose, plan = 'wrist_detour', pose, detour
            elif (plan.get('blocked') or {}).get('reason') == 'self_collision_path' and plan.get('fraction', 0.) < .5:
                # The target itself has no admissible arm configuration, and the straight line stops early at the robot's own
                # contact band. Go as far along the requested segment as a detour can reach (v0.4.6), instead of stopping at once.
                start = np.asarray(execution.before[arm]['pose_xyz_xyzw'], float); goal = np.asarray(pose, float)
                turn = Slerp([0., 1.], Rotation.from_quat([start[3:], goal[3:]]))
                for f in (.95, .9, .8, .65, .5):
                    if f <= plan.get('fraction', 0.) + .1: break
                    part = [*map(float, start[:3] + (goal[:3] - start[:3]) * f), *map(float, turn([f])[0].as_quat())]
                    reach = plan_detour(session, arm, part)
                    if reach['complete']:
                        reach.update(complete=False, fraction=f, poses=[list(map(float, start)), part],
                                     blocked={'reason': 'no_valid_endpoint', 'reached_fraction_by_detour': f,
                                              'note': 'the requested pose has no admissible arm configuration; the arm goes to this fraction of the segment by a joint-space detour'})
                        plans['wrist_detour_partial'] = reach; chosen, used_pose, plan = 'wrist_detour_partial', pose, reach
                        break
    summary = {'path': chosen, 'planned_fraction': plan.get('fraction', 0.), 'complete_plan': plan['complete'],
               'ik_solves': sum(p.get('solves', 1) for p in plans.values()), 'blocked': plan.get('blocked'),
               'plan_timing': {name: p.get('timing') for name, p in plans.items() if p.get('timing')},
               'alternatives': {name: {'fraction': p.get('fraction', 0.), 'blocked': p.get('blocked')} for name, p in plans.items() if name != chosen},
               'end_joint_margin': plan.get('end_joint_margin'),
               # v0.4.46 (Codex review 2026-11-17, item 08): this note said "hand kept on the straight segment" for every
               # path. On the joint-space paths the hand leaves that segment (bench: up to 142 mm away on a partial detour;
               # 27 of 996 receipts with a path field in the nine task runs of v0.4.38/v0.4.39).
               'hand_path': HAND_PATH[chosen][0], 'note': HAND_PATH[chosen][1] + '; robot-only screen, not a scene or held-object clearance check',
               # v0.4.50 (Codex review of v0.4.49, item 08): the plan and the measurement are reported apart
               'planned_path': chosen, 'measured_max_off_segment_m': 'unknown'}
    if plan.get('detour'): summary['detour'] = plan['detour']
    if chosen == 'turned_180':
        summary['turned_180_note'] = ('jaws were open, so the gripper was turned 180 degrees about its approach axis (same jaw line); '
                                      'the reported orientation differs from the requested one by that half turn')
    if len(plan['waypoints']) < 2:
        return execution.finish(status='plan_rejected', strategy='line', stage='planner',
                                code=f"line_blocked:{(plan.get('blocked') or {}).get('reason', 'no_progress')}",
                                executor=None, target_poses={arm: pose}, extra={'line_motion': summary}, **common)
    backend.remember_backtrack(execution.before, execution.arms)
    execution.begin([execution.arm_key(arm)])
    end_pose = used_pose if plan['complete'] else plan['poses'][-1]
    try: requested = (list(map(float, execution.before[arm]['pose_xyz_xyzw'][:3])), pose)
    except Exception: requested = None     # no start reading: the deviation is reported as unknown
    ran = stream(execution, arm, plan['waypoints'], end_pose, segment='joint_line' if chosen in ('joint_space', 'wrist_detour', 'wrist_detour_partial', 'joint_goal') else 'line',
                 requested=requested)
    measured = ran.pop('max_off_segment_m', 'unknown')
    summary.update(executed=ran, measured_max_off_segment_m=measured, measured_max_off_segment_source=MEASURED_SOURCE if isinstance(measured, (int, float)) else 'unknown',
                   note=HAND_PATH[chosen][1] + '; ' + measured_note(measured) + '; robot-only screen, not a scene or held-object clearance check')
    full = plan['complete'] and ran['reached']
    if full: status, stage, code = 'reached', None, None
    elif session.is_terminal: status, stage, code = 'not_reached', 'execution', 'episode_terminal_during_execution'
    elif ran['stalled']: status, stage, code = 'not_reached', 'execution', 'controller_stalled'
    elif ran['budget_exhausted']: status, stage, code = 'not_reached', 'execution', 'native_action_budget_exhausted'
    elif not plan['complete']: status, stage, code = 'not_reached', 'planner', f"line_partial:{plan['blocked']['reason']}"
    else: status, stage, code = 'not_reached', 'endpoint_verification', 'endpoint_residual_exceeded'
    return execution.finish(status=status, strategy='line', stage=stage, code=code, executor=['line_stream'],
                            target_poses={arm: used_pose}, extra={'line_motion': summary}, **common)


def install(session, config):
    """Route single-arm move_pose through the line executor; everything else keeps the stock path."""
    if session.backend.pose_strategy_installed():
        return {'installed': True, 'already': True, 'table_plane': _options(session).table_plane}
    # Table top for the dip rule. v0.4.9: read from the scene only in a truth run; otherwise the declared cell constant
    # (workstation.py). v0.4.5-v0.4.8 read scene_truth here in every mode.
    import workstation
    _options(session).set_table_plane(workstation.resolve(session))

    def applies(execution, targets, interactions):
        return execution.action['action'] == 'move_pose' and len(execution.arms) == 1 and len(set(interactions.values())) == 1

    def run(execution, targets, interactions, stock):
        return execute(execution, targets, interactions, stock, config)

    # T2 step 8: the backend owns the hook into its stock executor; this module only registers the strategy.
    session.backend.route_pose_targets('line', applies, run)
    return {'installed': True, 'table_plane': _options(session).table_plane, 'hop_m': HOP_M, 'hop_rad': HOP_RAD, 'hop_joint_limit_rad': HOP_JOINT_LIMIT_RAD,
            'speed_rad_per_tick': SPEED_RAD_PER_TICK, 'lead_rad': LEAD_RAD, 'stall_ticks': STALL_TICKS,
            'dip_limit_m': DIP_LIMIT_M, 'symmetric_jaw': bool(config.get('symmetric_jaw', True))}
