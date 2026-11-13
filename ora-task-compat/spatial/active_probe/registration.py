"""Depth registration (NumPy only): plane fit, organized normals, bird's-eye correlation, point-to-plane ICP."""
import numpy as np
from se3 import exp_so3, log_so3, make_T, inv_T, apply_T


def fit_plane_ransac(P, rng, iters=300, thresh=0.004, up_hint=None, max_tilt_deg=20., min_inliers=200):
    """Dominant plane n.p + d = 0, n unit and pointing toward the origin side (d > 0: the camera is above it).

    up_hint (unit vector in the same frame): only planes whose normal is within max_tilt_deg of it are accepted.
    Returns (n, d, inlier_mask, rms) or None.
    """
    P = np.asarray(P, float)
    if len(P) < max(min_inliers, 3): return None
    best = None; n_best = 0
    cos_lim = np.cos(np.radians(max_tilt_deg))
    for _ in range(iters):
        i = rng.choice(len(P), 3, replace=False)
        n = np.cross(P[i[1]] - P[i[0]], P[i[2]] - P[i[0]]); nn = np.linalg.norm(n)
        if nn < 1e-9: continue
        n = n / nn; d = -n @ P[i[0]]
        if d < 0: n, d = -n, -d
        if up_hint is not None and n @ up_hint < cos_lim: continue
        m = np.abs(P @ n + d) < thresh; c = int(m.sum())
        if c > n_best: n_best = c; best = m
    if best is None or n_best < min_inliers: return None
    for _ in range(2):                              # least-squares refit on inliers
        Q = P[best]; c = Q.mean(0)
        n = np.linalg.svd(Q - c, full_matrices=False)[2][2]; d = -n @ c
        if d < 0: n, d = -n, -d
        best = np.abs(P @ n + d) < thresh
        if best.sum() < min_inliers: return None
    r = P[best] @ n + d
    return n, float(d), best, float(np.sqrt(np.mean(r * r)))


def organized(frame, step):
    """Organized camera-frame cloud and normals at 1/step resolution. Returns P (h,w,3), N (h,w,3), valid (h,w)."""
    d = frame.depth[::step, ::step].astype(float)
    h, w = d.shape
    v, u = np.mgrid[0:frame.depth.shape[0]:step, 0:frame.depth.shape[1]:step]
    ok = frame.valid()[::step, ::step]
    K = frame.K
    z = np.where(ok, d, np.nan)
    P = np.dstack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z])
    dx = np.full_like(P, np.nan); dy = np.full_like(P, np.nan)
    dx[:, 1:-1] = P[:, 2:] - P[:, :-2]; dy[1:-1, :] = P[2:, :] - P[:-2, :]
    N = np.cross(dx, dy); nn = np.linalg.norm(N, axis=2)
    # reject depth discontinuities: neighbour depth jump relative to range
    jump = np.maximum(np.abs(dx[..., 2]), np.abs(dy[..., 2])) > 0.05 * np.nan_to_num(z, nan=1.) + 0.004 * step
    good = ok & np.isfinite(nn) & (nn > 1e-12) & ~jump
    N = N / np.where(nn > 1e-12, nn, 1.)[..., None]
    flip = np.einsum('hwk,hwk->hw', np.nan_to_num(N), np.nan_to_num(P)) > 0   # normals face the camera
    N[flip] *= -1
    return P, N, good


def depth_noise_coeff(frame, step=2):
    """Estimate c in sigma_z ~ c * z^2 (stereo-like depth noise) from the frame itself: each pixel against the
    mean of its four neighbours on smooth surfaces. Returns 0 for noise-free depth."""
    d = frame.depth[::step, ::step].astype(float); ok = np.isfinite(d) & (d > 0)
    z = np.where(ok, d, np.nan)
    nb = (z[:-2, 1:-1] + z[2:, 1:-1] + z[1:-1, :-2] + z[1:-1, 2:]) / 4; c = z[1:-1, 1:-1]
    hp = (c - nb) / (c * c)
    spread = np.maximum(np.abs(z[:-2, 1:-1] - z[2:, 1:-1]), np.abs(z[1:-1, :-2] - z[1:-1, 2:])) / c
    v = hp[np.isfinite(hp) & (spread < 0.05)]
    if len(v) < 500: return 0.
    return float(1.4826 * np.median(np.abs(v - np.median(v))) / np.sqrt(1.25))


def icp_point_to_plane(fa, fb, T_init, levels=((4, 15), (2, 10)), max_dist=0.03, rot_prior=None, huber=0.004, min_pairs=300, noise_c=0.):
    """Refine T_ab (b -> a) by projecting b's points into a (projective association), point-to-plane residuals.

    rot_prior: (R_prior, info 3x3) soft constraint on the rotation part, e.g. from the IMU.
    Returns dict(T, H (6x6: rotation then translation, left perturbation in frame a), rms, pairs, overlap).
    """
    T = np.array(T_init, float); out = None
    for li, (step, iters) in enumerate(levels):
        Pa, Na, oka = organized(fa, step)
        Pb, Nb, okb = organized(fb, step)
        Qb = Pb[okb]; Nbv = Nb[okb]
        h, w = oka.shape
        Ka = fa.K
        dmax = max_dist * (2. if li == 0 else 1.)
        for _ in range(iters):
            q = apply_T(T, Qb)
            z = q[:, 2]; zs = np.where(z > 1e-6, z, np.nan)
            u = np.rint((Ka[0, 0] * q[:, 0] / zs + Ka[0, 2]) / step); v = np.rint((Ka[1, 1] * q[:, 1] / zs + Ka[1, 2]) / step)
            inb = np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            ui = np.where(inb, u, 0).astype(int); vi = np.where(inb, v, 0).astype(int)
            pa = Pa[vi, ui]; na = Na[vi, ui]
            diff = q - pa
            nb_in_a = Nbv @ T[:3, :3].T
            m = inb & oka[vi, ui] & (np.linalg.norm(diff, axis=1) < dmax) & (np.einsum('ij,ij->i', nb_in_a, na) > 0.6)
            n_pairs = int(m.sum())
            if n_pairs < min_pairs:
                out = {'T': T, 'H': np.zeros((6, 6)), 'rms': float('nan'), 'pairs': n_pairs, 'overlap': n_pairs / max(len(Qb), 1), 'converged': False}
                break
            qm = q[m]; nm = na[m]; r = np.einsum('ij,ij->i', diff[m], nm)
            J = np.c_[np.cross(qm, nm), nm]
            hub = max(huber, 2.5 * noise_c * float(np.median(qm[:, 2])) ** 2)
            wgt = np.where(np.abs(r) <= hub, 1., hub / np.maximum(np.abs(r), 1e-12))
            if noise_c > 0: wgt = wgt * (1e-6 / (1e-6 + (noise_c * qm[:, 2] ** 2) ** 2))      # trust near points more (sigma0 = 1 mm)
            H = (J * wgt[:, None]).T @ J; g = (J * wgt[:, None]).T @ r
            Hs = H.copy(); gs = g.copy()
            sigma2 = max(float(np.sum(wgt * r * r) / max(n_pairs - 6, 1)), 1e-10)
            if rot_prior is not None:
                Rp, info = rot_prior
                e0 = log_so3(T[:3, :3] @ Rp.T)
                Hs[:3, :3] += info * sigma2; gs[:3] += (info * sigma2) @ e0
            xi = -np.linalg.solve(Hs + 1e-9 * np.eye(6), gs)
            T = make_T(exp_so3(xi[:3]), xi[3:]) @ T
            out = {'T': T, 'H': H, 'rms': float(np.sqrt(np.mean(r * r))), 'pairs': n_pairs, 'overlap': n_pairs / max(len(Qb), 1),
                   'sigma2': sigma2, 'converged': True}
            if np.linalg.norm(xi[:3]) < 2e-5 and np.linalg.norm(xi[3:]) < 2e-5: break
        if out is None or not out.get('converged'): break
    if out is None: out = {'T': T, 'H': np.zeros((6, 6)), 'rms': float('nan'), 'pairs': 0, 'overlap': 0., 'converged': False}
    out['T'] = T if out.get('converged') else out['T']
    return out


def information_summary(H, sigma2, rot_prior=None, floor_trans_m=0.0005, floor_rot_rad=0.0005, weak_sigma_m=0.0005):
    """Covariance and weakly-constrained directions from the ICP normal matrix.

    The formal covariance sigma^2 H^-1 assumes independent pixel errors and is optimistic; treat it as a lower
    bound and read the 'weak_directions' list: a direction whose information is far below the best one is
    not determined by the depth data (e.g. sliding along a bare table).
    """
    Hs = H / max(sigma2, 1e-12)
    if rot_prior is not None: Hs = Hs.copy(); Hs[:3, :3] += rot_prior[1]
    ok = np.linalg.cond(Hs) < 1e14
    cov = np.linalg.inv(Hs) if ok else np.linalg.pinv(Hs)
    # translation observability from the translation block of the depth-only information (Schur complement over rotation)
    Hd = H / max(sigma2, 1e-12)
    try: St = Hd[3:, 3:] - Hd[3:, :3] @ np.linalg.solve(Hd[:3, :3] + (rot_prior[1] if rot_prior is not None else 0) + 1e-9 * np.eye(3), Hd[:3, 3:])
    except np.linalg.LinAlgError: St = Hd[3:, 3:]
    ev, evec = np.linalg.eigh((St + St.T) / 2)
    # weak: the fit alone leaves more than weak_sigma_m (formal, optimistic) along that direction
    weak = [{'direction_in_a': evec[:, i].tolist(), 'formal_sigma_m': float(1. / np.sqrt(max(ev[i], 1e-30))),
             'relative_information': float(max(ev[i], 0) / max(ev[-1], 1e-30))}
            for i in range(3) if ev[i] < 1. / weak_sigma_m ** 2]
    return {'cov': cov, 'rot_sigma_rad': np.sqrt(np.maximum(np.diag(cov)[:3], floor_rot_rad ** 2)),
            'trans_sigma_m': np.sqrt(np.maximum(np.diag(cov)[3:], floor_trans_m ** 2)),
            'translation_information_eigenvalues': ev.tolist(), 'weak_translation_directions': weak,
            'well_conditioned': bool(ok and not weak)}


# ---------------------------------------------------------------- bird's-eye correlation

def level_basis(n, ref):
    """Rotation whose columns are the level-frame axes (x, y, z=n) expressed in the camera frame."""
    x = ref - (ref @ n) * n
    if np.linalg.norm(x) < 1e-6: x = np.cross(n, [1., 0, 0])
    x = x / np.linalg.norm(x); y = np.cross(n, x)
    return np.c_[x, y, n]


def _raster(PL, val, cell, half, reduce):
    n = int(2 * half / cell)
    ix = np.floor((PL[:, 0] + half) / cell).astype(int); iy = np.floor((PL[:, 1] + half) / cell).astype(int)
    m = (ix >= 0) & (ix < n) & (iy >= 0) & (iy < n)
    grid = np.full((n, n), -np.inf if reduce == 'max' else 0.); cnt = np.zeros((n, n))
    flat = ix[m] * n + iy[m]
    if reduce == 'max': np.maximum.at(grid.ravel(), flat, val[m])
    else: np.add.at(grid.ravel(), flat, val[m])
    np.add.at(cnt.ravel(), flat, 1.)
    seen = cnt > 0
    if reduce == 'mean': grid = np.where(seen, grid / np.maximum(cnt, 1), 0.)
    else: grid = np.where(seen, grid, 0.)
    return grid, seen


def _masked_ncc(Fa, Ma, Fb, Mb, min_overlap):
    """Normalised cross-correlation of two masked maps over all integer shifts. shift s: Fa[x] ~ Fb[x - s]."""
    f = np.fft.rfft2; fi = lambda X: np.fft.irfft2(X, s=Fa.shape)
    A = f(Fa * Ma); B = f(Fb * Mb); MA = f(Ma.astype(float)); MB = f(Mb.astype(float))
    A2 = f(Fa * Fa * Ma); B2 = f(Fb * Fb * Mb)
    N = fi(MA * np.conj(MB)); N = np.maximum(N, 0)
    sa = fi(A * np.conj(MB)); sb = fi(MA * np.conj(B)); sab = fi(A * np.conj(B))
    saa = fi(A2 * np.conj(MB)); sbb = fi(MA * np.conj(B2))
    Ns = np.maximum(N, 1.)
    cov = sab - sa * sb / Ns; va = saa - sa * sa / Ns; vb = sbb - sb * sb / Ns
    ncc = cov / np.sqrt(np.maximum(va, 1e-12) * np.maximum(vb, 1e-12))
    ncc[(N < min_overlap) | (va <= 1e-9) | (vb <= 1e-9)] = -1.
    return ncc, N


def bev_align(PLa, PLb, gray_a=None, gray_b=None, yaws=(0.,), cell=0.004, half=0.512, h_clip=0.12, max_shift=None):
    """Find yaw psi and shift (dx, dy) with  PLa ~ Rz(psi) PLb + (dx, dy, 0)  from height (and brightness) maps.

    PL*: points in each view's level frame (z up from the table plane, origin under the camera).
    Returns dict(yaw, shift (2,), score, runner_up, cell).
    """
    best = None
    Ha, Ma = _raster(PLa, np.clip(PLa[:, 2], 0, h_clip), cell, half, 'max')
    Ga = _raster(PLa, gray_a, cell, half, 'mean')[0] if gray_a is not None else None
    n = Ha.shape[0]; min_overlap = 0.02 * n * n
    for psi in yaws:
        c, s = np.cos(psi), np.sin(psi)
        Pb = np.c_[c * PLb[:, 0] - s * PLb[:, 1], s * PLb[:, 0] + c * PLb[:, 1], PLb[:, 2]]
        Hb, Mb = _raster(Pb, np.clip(Pb[:, 2], 0, h_clip), cell, half, 'max')
        score, N = _masked_ncc(Ha, Ma, Hb, Mb, min_overlap)
        if Ga is not None and gray_b is not None:
            Gb = _raster(Pb, gray_b, cell, half, 'mean')[0]
            s2, _ = _masked_ncc(Ga, Ma, Gb, Mb, min_overlap)
            score = 0.5 * (score + s2)
        if max_shift is not None:
            k = int(max_shift / cell); idx = np.fft.fftfreq(n, 1. / n)
            far = (np.abs(idx)[:, None] > k) | (np.abs(idx)[None, :] > k); score = np.where(far, -1., score)
        i, j = np.unravel_index(int(np.argmax(score)), score.shape); peak = float(score[i, j])
        # sub-cell parabola
        def sub(a, b, c_): 
            den = a - 2 * b + c_
            return 0. if abs(den) < 1e-12 else float(np.clip(0.5 * (a - c_) / den, -.5, .5))
        di = sub(score[(i - 1) % n, j], peak, score[(i + 1) % n, j]); dj = sub(score[i, (j - 1) % n], peak, score[i, (j + 1) % n])
        si = (i + di) if i <= n // 2 else (i + di - n); sj = (j + dj) if j <= n // 2 else (j + dj - n)
        masked = score.copy()
        for a in range(-4, 5):
            for b in range(-4, 5): masked[(i + a) % n, (j + b) % n] = -1.
        cand = {'yaw': float(psi), 'shift': np.array([si * cell, sj * cell]), 'score': peak, 'runner_up': float(masked.max()), 'cell': cell}
        if best is None or cand['score'] > best['score']: best = cand
    return best


def consistency(fa, fb, T_ab, step=4, tol=0.004, tol_rel=0.004, noise_c=0.):
    """How well T_ab explains view b against view a's depth image.

    For every b point that lands inside a's image on a valid pixel: e = z_predicted - z_seen_by_a.
    |e| small -> agrees;  e clearly negative -> the point would float in front of a surface that a saw
    through (a contradiction);  e clearly positive -> hidden behind something in a (no information).
    """
    Pb, _ = fb.points_cam(step)
    q = apply_T(T_ab, Pb); z = q[:, 2]
    zs = np.where(z > 1e-6, z, np.nan)
    u = np.rint(fa.K[0, 0] * q[:, 0] / zs + fa.K[0, 2]); v = np.rint(fa.K[1, 1] * q[:, 1] / zs + fa.K[1, 2])
    h, w = fa.depth.shape
    inb = np.isfinite(u) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    ui = np.where(inb, u, 0).astype(int); vi = np.where(inb, v, 0).astype(int)
    va = fa.valid()[vi, ui] & inb
    e = z - fa.depth[vi, ui]
    tau = tol + tol_rel * np.abs(z) + 3.5 * noise_c * z * z
    n = max(int(va.sum()), 1)
    return {'in_view_fraction': float(va.sum() / max(len(Pb), 1)), 'agree_fraction': float((va & (np.abs(e) < tau)).sum() / n),
            'contradict_fraction': float((va & (e < -tau)).sum() / n), 'hidden_fraction': float((va & (e > tau)).sum() / n)}
