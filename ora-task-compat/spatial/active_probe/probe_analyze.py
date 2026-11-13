"""Active probe analysis (NumPy only): from a 'before' and an 'after' set of RGB-D shots, work out what moved.

Outputs: the rigid motion of the probed blob (shift, turn, tilt), which points moved together with it
(rigid-body segmentation), surfaces seen for the first time, effort-based cues, and a safety verdict.
Everything is an estimate from this run's sensors.
"""
import numpy as np
from se3 import exp_so3, log_so3, make_T, inv_T, apply_T, yaw_about


def nn(A, B, chunk=1500):
    """Brute-force nearest neighbour: for each row of A the distance to and index of the closest row of B."""
    if not len(B): return np.full(len(A), np.inf), np.zeros(len(A), int)
    d = np.empty(len(A)); idx = np.empty(len(A), int); b2 = (B * B).sum(1)
    for i in range(0, len(A), chunk):
        a = A[i:i + chunk]
        D2 = (a * a).sum(1)[:, None] + b2[None] - 2 * a @ B.T
        j = D2.argmin(1); idx[i:i + chunk] = j; d[i:i + chunk] = np.sqrt(np.maximum(D2[np.arange(len(a)), j], 0))
    return d, idx


def _sub(P, n, rng):
    return P if len(P) <= n else P[rng.choice(len(P), n, replace=False)]


def _kabsch(A, B):
    """Rigid T with B ~ T A."""
    ca, cb = A.mean(0), B.mean(0)
    U, S, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    Dm = np.diag([1., 1., np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ Dm @ U.T
    return make_T(R, cb - R @ ca)


def _planar(A, B):
    """Rigid motion restricted to the table plane (shift in x, y and turn about z) with B ~ T A."""
    ca, cb = A.mean(0), B.mean(0); a = (A - ca)[:, :2]; b = (B - cb)[:, :2]
    th = np.arctan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum())
    R = exp_so3([0, 0, th])
    return make_T(R, cb - R @ ca)


def _planar_T(x, y, psi, pivot):
    R = exp_so3([0, 0, psi])
    return make_T(R, pivot - R @ pivot + np.array([x, y, 0.]))


def estimate_slide(blob_pts, Pb, Pa, vacated, appeared, starts, tol, rng):
    """Planar motion (x, y, turn about the blob centre) that best explains what CHANGED between the two clouds.

    vacated: 'before' points whose surface is gone afterwards; appeared: 'after' points with no surface before.
    Fitting only the changed parts keeps a touching, unmoved neighbour from dragging the answer toward zero
    (a flat top sliding over itself carries no information; the leading and trailing edges do).
    Cost = capped two-way distance of the changed sets + a small term for the whole blob.
    """
    pivot = blob_pts.mean(0); cap = 4 * tol
    A = _sub(blob_pts, 500, rng); V = _sub(vacated, 500, rng); N = _sub(appeared, 500, rng)
    Bb = _sub(Pb, 5000, rng); Ba = _sub(Pa, 5000, rng)

    def cost(v):
        T = _planar_T(v[0], v[1], v[2], pivot); c = 0.
        if len(V): c += np.minimum(nn(apply_T(T, V), Ba)[0], cap).mean()
        if len(N): c += np.minimum(nn(apply_T(inv_T(T), N), Bb)[0], cap).mean()
        return c + 0.3 * np.minimum(nn(apply_T(T, A), Ba)[0], cap).mean()

    scored = sorted(((cost(np.array(v, float)), tuple(v)) for v in starts), key=lambda z: z[0])
    best = None
    for c0, v0 in scored[:5]:
        v = np.array(v0, float); c = c0; step = np.array([0.004, 0.004, np.radians(3.)])
        while step[0] > 0.00015:
            moved = False
            for k in range(3):
                for sgn in (1., -1.):
                    w = v.copy(); w[k] += sgn * step[k]; cw = cost(w)
                    if cw < c - 1e-9: v, c, moved = w, cw, True; break
            if not moved: step = step / 2
        if best is None or c < best[0]: best = (c, v)
    c, v = best
    return _planar_T(v[0], v[1], v[2], pivot), float(c), float(cost(np.zeros(3)))


def _visible_and_depth(P, frame):
    """For world points P: (inside image & valid depth, signed depth error  z_point - z_image)."""
    q = apply_T(inv_T(frame.T_world_cam), P); z = q[:, 2]; zs = np.where(z > 1e-6, z, np.nan)
    u = np.rint(frame.K[0, 0] * q[:, 0] / zs + frame.K[0, 2]); v = np.rint(frame.K[1, 1] * q[:, 1] / zs + frame.K[1, 2])
    h, w = frame.depth.shape
    inb = np.isfinite(u) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    ui = np.where(inb, u, 0).astype(int); vi = np.where(inb, v, 0).astype(int)
    ok = inb & frame.valid()[vi, ui]
    return ok, np.where(ok, z - frame.depth[vi, ui], np.nan)


def _roi_points(frames, lo, hi, table, min_h, step=1, exclude=()):
    out = []
    for f in frames:
        if f.T_world_cam is None: continue
        P, _ = f.points_world(step)
        m = np.all((P >= lo) & (P <= hi), 1) & (table.height(P) > min_h)
        for c, r in exclude: m &= np.linalg.norm(P - np.asarray(c, float), axis=1) > r
        out.append(P[m])
    return np.concatenate(out) if out else np.zeros((0, 3))


def analyze_probe(before, after, blob, table, plan=None, zone=None, others=None, robot_trace=None, chain=None,
                  tol_m=0.003, min_h=0.004, rng=None, roi_top_margin_m=0.05, exclude_before=(), exclude_after=()):
    """before / after: lists of CameraFrame with known T_world_cam (any cameras; the arm parked the same way in both).

    If the arm could not be parked, pass exclude_before / exclude_after = [(centre_xyz, radius_m), ...] around the
    tool (from the robot's own pose reading) and a small roi_top_margin_m so the arm above the object is left out.

    Returns a dict. Key fields: motion (shift, turn), segmentation (counts and labels of what moved together),
    new_surface, effort, verdict, within_safety_zone.  Tolerances widen automatically with the depth noise seen
    on the table plane.
    """
    rng = rng or np.random.default_rng(0)
    tol = float(max(tol_m, 2.5 * (table.inlier_rms_m or 0.)))
    L = plan.params.get('push_distance_m', 0.01) if plan is not None else 0.01
    max_move = L + 0.05
    lo, hi = blob.bounds()
    lo = lo - [max_move, max_move, 0.02]; hi = hi + [max_move, max_move, roi_top_margin_m]
    floor_h = max(min_h, 2 * tol)             # below this, table noise is indistinguishable from a thin object
    Pb = _roi_points(before, lo, hi, table, floor_h, exclude=exclude_before); Pa = _roi_points(after, lo, hi, table, floor_h, exclude=exclude_after)
    out = {'roi': {'lo': lo.tolist(), 'hi': hi.tolist(), 'before_points': int(len(Pb)), 'after_points': int(len(Pa))}, 'tolerance_m': tol,
           'estimate_source': 'this run\'s RGB-D and camera poses; not object identity, not simulator state'}
    if len(Pa) < 50 or len(Pb) < 50 or len(blob.points_world) < 30:
        out['verdict'] = 'not_enough_points'; out['within_safety_zone'] = None
        return out
    Pb_s = _sub(Pb, 8000, rng); Pa_s = _sub(Pa, 8000, rng)

    def hidden(P, frames):
        """Points that every camera of `frames` sees only something nearer in front of."""
        vis = np.zeros(len(P), bool); occl = np.zeros(len(P), bool)
        for f in frames:
            ok, e = _visible_and_depth(P, f)
            vis |= ok & (np.abs(e) < 2 * tol + 0.003); occl |= ok & (e > 2 * tol + 0.003)
        return occl & ~vis

    r_static, _ = nn(Pb_s, Pa_s)
    r_back, _ = nn(Pa_s, Pb_s)
    near_blob = nn(Pb_s, _sub(blob.points_world, 3000, rng))[0] < max_move
    vac = (r_static > tol) & near_blob; vac[vac] &= ~hidden(Pb_s[vac], after)
    app = r_back > tol; app[app] &= ~hidden(Pa_s[app], before)
    changed = int(vac.sum() + app.sum())
    out['change'] = {'vacated_points': int(vac.sum()), 'appeared_points': int(app.sum())}
    d_plan = np.asarray(plan.params['direction'], float) if plan is not None and 'direction' in plan.params else None
    n_blob_s = max(int((nn(Pb_s, _sub(blob.points_world, 3000, rng))[0] < 0.004).sum()), 1)
    c0 = blob.centroid
    if changed < max(20, 0.03 * n_blob_s):
        Tm = np.eye(4); fit = static_cost = float(np.minimum(nn(_sub(blob.points_world, 500, rng), Pa_s)[0], 4 * tol).mean())
    else:
        starts = [(0., 0., 0.)]
        dirs = [d_plan[:2]] if d_plan is not None else []
        if vac.sum() >= 5 and app.sum() >= 5:
            g = Pa_s[app].mean(0)[:2] - Pb_s[vac].mean(0)[:2]
            if np.linalg.norm(g) > 1e-4: dirs.append(g / np.linalg.norm(g))
        for dd in dirs:
            for k in (0.005, 0.010, 0.015, 0.025, 0.04):
                for psi in np.radians([0., 6., -6., 15., -15., 30., -30., 45., -45.]): starts.append((dd[0] * k, dd[1] * k, psi))
        Tm, fit, static_cost = estimate_slide(blob.points_world, Pb_s, Pa_s, Pb_s[vac], Pa_s[app], starts, tol, rng)
        if fit > 0.8 * static_cost:              # the motion does not explain the changes clearly better than "nothing moved"
            Tm = np.eye(4); out['change']['note'] = 'changes are within noise: no motion accepted'
    c1 = apply_T(Tm, c0[None])[0]; shift = c1 - c0
    yaw = float(np.degrees(log_so3(Tm[:3, :3])[2]))
    motion = {'T_after_before': Tm.tolist(), 'shift_m': shift.tolist(), 'shift_norm_m': float(np.linalg.norm(shift[:2])),
              'turn_about_vertical_deg': yaw, 'fit_cost_m': fit, 'no_motion_cost_m': static_cost, 'model': 'slide_on_table (x, y, turn)'}
    if d_plan is not None:
        motion['shift_along_push_m'] = float(shift @ d_plan); motion['shift_sideways_m'] = float(np.linalg.norm(shift[:2] - (shift @ d_plan) * d_plan[:2]))
        if L: motion['transmission'] = float(motion['shift_along_push_m'] / L)
    if abs(yaw) > 0.5:
        try: motion['centre_of_rotation_xy'] = np.linalg.solve(np.eye(2) - Tm[:2, :2], Tm[:2, 3]).tolist()   # fixed point of the planar motion
        except np.linalg.LinAlgError: pass
    # is the turn determined by the data? compare the fit with the turn perturbed about the moved centre
    A = _sub(blob.points_world, 600, rng)
    def err_at(dpsi):
        Rz = exp_so3([0, 0, np.radians(dpsi)]); Tp = make_T(Rz, c1 - Rz @ c1) @ Tm
        return float(np.minimum(nn(apply_T(Tp, A), Pa_s)[0], 4 * tol).mean() + np.minimum(nn(Pa_s[nn(Pa_s, apply_T(Tm, A))[0] < 0.006], apply_T(Tp, _sub(blob.points_world, 2000, rng)))[0], 4 * tol).mean())
    e0, ep, em = err_at(0.), err_at(8.), err_at(-8.)
    motion['turn_determined'] = bool(min(ep, em) > 1.15 * e0 + 0.0002)
    # height before / after: a fall or tilt shows up as a change of the top height
    hb = float(np.percentile(table.height(blob.points_world), 98))
    near_after = Pa_s[nn(Pa_s, apply_T(Tm, _sub(blob.points_world, 2000, rng)))[0] < 0.02]
    ha = float(np.percentile(table.height(near_after), 98)) if len(near_after) >= 20 else float('nan')
    motion['top_height_before_m'] = hb; motion['top_height_after_m'] = ha
    out['motion'] = motion

    # ---- rigid-body segmentation of everything in the region
    r_moved, _ = nn(apply_T(Tm, Pb_s), Pa_s)
    moved_small = np.linalg.norm(shift[:2]) < 1.5 * tol and abs(yaw) < 2.
    lab = np.full(len(Pb_s), 'unexplained', dtype=object)
    s_ok = r_static < tol; m_ok = r_moved < tol
    lab[s_ok & ~m_ok] = 'static'; lab[m_ok & ~s_ok] = 'moved'; lab[s_ok & m_ok] = 'either'
    un = lab == 'unexplained'
    if un.any():
        idx = np.nonzero(un)[0]; lab[idx[hidden(Pb_s[un], after) | hidden(apply_T(Tm, Pb_s[un]), after)]] = 'hidden_after'
    if moved_small: lab[np.isin(lab, ('moved', 'static'))] = 'either'
    # flat faces sliding over themselves fit both readings; they take the label of the nearest decided point
    dec = (lab == 'static') | (lab == 'moved'); amb = lab == 'either'
    if dec.any() and amb.any():
        dd, jj = nn(Pb_s[amb], Pb_s[dec]); src = lab[dec][jj]
        idx = np.nonzero(amb)[0]; near = dd < 0.02
        lab[idx[near]] = np.where(src[near] == 'moved', 'moved_by_neighbourhood', 'static_by_neighbourhood')
    in_blob = nn(Pb_s, _sub(blob.points_world, 3000, rng))[0] < 0.004
    is_moved = np.isin(lab, ('moved', 'moved_by_neighbourhood')); is_static = np.isin(lab, ('static', 'static_by_neighbourhood'))
    cnt = lambda m: int(m.sum())
    seg = {'points_considered': int(len(Pb_s)), 'moved': cnt(is_moved), 'static': cnt(is_static), 'undecided': cnt(lab == 'either'),
           'hidden_after': cnt(lab == 'hidden_after'), 'unexplained': cnt(lab == 'unexplained'),
           'blob_points': cnt(in_blob), 'blob_moved': cnt(in_blob & is_moved), 'blob_static': cnt(in_blob & is_static),
           'blob_unexplained': cnt(in_blob & (lab == 'unexplained')),
           'outside_blob_points': cnt(~in_blob), 'outside_blob_moved': cnt(~in_blob & is_moved), 'outside_blob_unexplained': cnt(~in_blob & (lab == 'unexplained'))}
    nb = max(seg['blob_points'], 1)
    seg['blob_moved_fraction'] = seg['blob_moved'] / nb; seg['blob_static_fraction'] = seg['blob_static'] / nb
    seg['blob_unexplained_fraction'] = seg['blob_unexplained'] / nb
    mv = Pb_s[is_moved]
    if len(mv) >= 20:
        seg['moved_bounds_before'] = {'lo': mv.min(0).tolist(), 'hi': mv.max(0).tolist()}
        seg['moved_height_m'] = float(np.percentile(table.height(mv), 99))
    out['segmentation'] = seg
    out['_points'] = {'before': Pb_s, 'labels': lab, 'after': Pa_s}

    # ---- surfaces seen for the first time
    Pb_moved = np.where(is_moved[:, None], apply_T(Tm, Pb_s), Pb_s)
    new = nn(Pa_s, Pb_moved)[0] > tol + 0.002
    out['new_surface'] = {'after_points': int(len(Pa_s)), 'not_seen_before': int(new.sum()), 'fraction': float(new.mean()),
                          'note': 'points that no "before" shot covered even after applying the motion (back faces, sides that were hidden)'}

    if robot_trace is not None: out['effort'] = effort_metrics(robot_trace, chain, d_plan, motion.get('shift_along_push_m'))

    # ---- verdict
    moved_enough = np.linalg.norm(shift[:2]) > max(1.5 * tol, 0.25 * L) or abs(yaw) > 3.
    split = seg['blob_moved_fraction'] > 0.15 and seg['blob_static_fraction'] > 0.15
    fell = (np.isfinite(ha) and abs(ha - hb) > max(0.008, 0.15 * hb)) or seg['blob_unexplained_fraction'] > 0.35
    if fell: verdict = 'tilted_or_fell'
    elif split: verdict = 'blob_is_more_than_one_body'
    elif not moved_enough: verdict = 'did_not_move'
    else: verdict = 'moved_as_one_body'
    out['verdict'] = verdict
    if fell: out['verdict_note'] = 'top height changed or the slide model does not explain the blob; shift and turn numbers are not reliable'
    if verdict == 'did_not_move' and out.get('effort', {}).get('available'):
        out['did_not_move_reading'] = 'resisted (fixed, heavy or jammed)' if out['effort'].get('contact_detected') else 'no contact detected (the tool probably missed)'
    if zone is not None:
        viol = []
        if np.linalg.norm(shift[:2]) > zone.max_push_m + zone.judge_tolerance_m: viol.append(f"shift {np.linalg.norm(shift[:2]) * 1e3:.1f} mm exceeds {zone.max_push_m * 1e3:.0f} mm")
        if abs(yaw) > zone.max_rotate_deg + zone.judge_tolerance_deg: viol.append(f"turn {abs(yaw):.1f} deg exceeds {zone.max_rotate_deg:.0f} deg")
        if fell: viol.append('object tilted or fell')
        if zone.keep_in_xy is not None:
            (x0, x1), (y0, y1) = zone.keep_in_xy; q = apply_T(Tm, blob.points_world)
            if q[:, 0].min() < x0 or q[:, 0].max() > x1 or q[:, 1].min() < y0 or q[:, 1].max() > y1: viol.append('object left the allowed area')
        if others:
            ox = np.concatenate([o.points_world for o in others]); q = _sub(apply_T(Tm, blob.points_world), 600, rng)
            gap = float(nn(q[:, :2], _sub(ox, 3000, rng)[:, :2])[0].min())
            out['neighbor_gap_after_m'] = gap
            if gap < zone.min_neighbor_clearance_m * 0.5: viol.append(f"object ended {gap * 1e3:.0f} mm from another blob")
        if seg['outside_blob_unexplained'] > 0.2 * max(seg['outside_blob_points'], 1) + 40: viol.append('something else in the region changed (points outside the blob are no longer explained)')
        out['safety_violations'] = viol; out['within_safety_zone'] = not viol
    return out


def effort_metrics(trace, chain=None, push_dir=None, object_shift_m=None, g=9.80665):
    """Rough contact cues from the robot's own joint effort readings during the push.

    trace: dict(t (N,), q (N, n) joint positions, tau (N, n) joint efforts, phase (N,) strings: 'free' | 'push').
    With a kinematic chain the extra effort is mapped to a force at the fingertip; otherwise only joint-space
    numbers are returned.  Uncalibrated: drive effort also contains tracking and friction terms.
    """
    t = np.asarray(trace['t'], float); tau = np.asarray(trace['tau'], float); ph = np.asarray(trace['phase'])
    free = ph == 'free'; push = ph == 'push'
    if free.sum() < 2 or push.sum() < 2: return {'available': False, 'reason': 'need at least two free-motion and two push samples'}
    base = np.median(tau[free], 0); noise = np.std(tau[free], 0) + 1e-6
    extra = tau[push] - base
    dt = np.gradient(t[push]) if push.sum() > 2 else np.full(push.sum(), np.mean(np.diff(t)))
    out = {'available': True, 'baseline_effort': base.tolist(), 'peak_extra_effort': np.abs(extra).max(0).tolist(),
           'extra_effort_integral': float((np.abs(extra).sum(1) * dt).sum()), 'push_duration_s': float(t[push][-1] - t[push][0]),
           'contact_detected': bool((np.abs(extra) > 4 * noise + 0.05).any()),
           'units': 'joint effort units of the robot (N m for revolute joints); time integral in N m s',
           'calibrated': False}
    if chain is not None and 'q' in trace and push_dir is not None:
        q = np.asarray(trace['q'], float)[push]; F = []
        for qi, ei in zip(q, extra):
            J = chain.jacobian(qi)[:3]                    # tip linear velocity Jacobian, base frame
            F.append(np.linalg.pinv(J.T) @ ei)            # joint effort = J^T f  ->  f at the tip (ignores tip torque)
        F = np.array(F); R = np.asarray(trace.get('R_world_base', np.eye(3)), float)
        f_dir = -(F @ R.T) @ np.asarray(push_dir, float)  # reaction on the tool opposes the push
        out.update(mean_push_force_N=float(np.mean(f_dir)), peak_push_force_N=float(np.max(f_dir)),
                   friction_times_mass_kg=float(max(np.mean(f_dir), 0) / g),
                   note='for a steady slide, push force ~ friction coefficient x mass x g; this is a coarse indicator only')
        if object_shift_m is not None: out['work_J'] = float(max(np.mean(f_dir), 0) * abs(object_shift_m))
    return out
