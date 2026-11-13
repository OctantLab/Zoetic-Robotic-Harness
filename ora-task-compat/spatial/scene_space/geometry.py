"""Small geometry helpers (NumPy only)."""
from __future__ import annotations

import numpy as np


def quat_xyzw_to_R(q):
    x, y, z, w = (float(v) for v in q)
    n = (x * x + y * y + z * z + w * w) ** 0.5 or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_to_quat_xyzw(R):
    R = np.asarray(R, float)
    t = np.trace(R)
    if t > 0:
        s = (t + 1.0) ** 0.5 * 2
        q = [(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = (1.0 + R[i, i] - R[j, j] - R[k, k]) ** 0.5 * 2
        q = [0.0, 0.0, 0.0, (R[k, j] - R[j, k]) / s]
        q[i] = 0.25 * s
        q[j] = (R[j, i] + R[i, j]) / s
        q[k] = (R[k, i] + R[i, k]) / s
    return np.array(q)


def pose_to_T(pose_xyz_xyzw):
    p = np.asarray(pose_xyz_xyzw, float)
    T = np.eye(4)
    T[:3, :3] = quat_xyzw_to_R(p[3:7])
    T[:3, 3] = p[:3]
    return T


def T_to_pose(T):
    return np.concatenate([T[:3, 3], R_to_quat_xyzw(T[:3, :3])])


def inv_T(T):
    out = np.eye(4)
    out[:3, :3] = T[:3, :3].T
    out[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return out


def rpy_to_R(rpy):
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_angle_R(axis, angle):
    a = np.asarray(axis, float)
    a = a / (np.linalg.norm(a) or 1.0)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def slerp_R(R0, R1, s):
    """Rotation interpolated from R0 to R1 at fraction s (geodesic)."""
    dR = R0.T @ R1
    c = np.clip((np.trace(dR) - 1) / 2, -1, 1)
    ang = float(np.arccos(c))
    if ang < 1e-9:
        return R0.copy()
    if abs(ang - np.pi) < 1e-6:           # axis from the symmetric part
        A = (dR + np.eye(3)) / 2
        axis = np.sqrt(np.clip(np.diag(A), 0, None))
        i = int(np.argmax(axis))
        axis = A[:, i] / (axis[i] or 1.0)
    else:
        axis = np.array([dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]]) / (2 * np.sin(ang))
    return R0 @ axis_angle_R(axis, ang * s)


def rotation_angle(R0, R1):
    return float(np.arccos(np.clip((np.trace(R0.T @ R1) - 1) / 2, -1, 1)))


def backproject(depth_m, K, T_world_cam, stride=1, bottom_rows_invalid=0, max_range_m=4.0):
    """Depth image -> world points.  Returns (points (N,3), pixel index arrays (v, u))."""
    d = np.asarray(depth_m)
    h, w = d.shape
    vs = np.arange(0, h - bottom_rows_invalid, stride)
    us = np.arange(0, w, stride)
    uu, vv = np.meshgrid(us, vs)
    z = d[vv, uu].astype(np.float64)
    ok = np.isfinite(z) & (z > 0.02) & (z < max_range_m)
    z, uu, vv = z[ok], uu[ok], vv[ok]
    x = (uu - K[0, 2]) / K[0, 0] * z
    y = (vv - K[1, 2]) / K[1, 1] * z
    pc = np.stack([x, y, z], 1)
    pw = pc @ T_world_cam[:3, :3].T + T_world_cam[:3, 3]
    return pw, (vv, uu)


def project(points_w, K, T_world_cam):
    """World points -> (u, v, z_cam)."""
    R, t = T_world_cam[:3, :3], T_world_cam[:3, 3]
    pc = (points_w - t) @ R
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0, 0] * pc[:, 0] / z + K[0, 2]
        v = K[1, 1] * pc[:, 1] / z + K[1, 2]
    return u, v, z


def fit_plane_ransac(points, iters=200, tol=0.004, rng=None, prefer_normal=(0, 0, 1), max_tilt_deg=15.0):
    """Largest plane whose normal is within max_tilt of prefer_normal.

    Returns dict(normal, d, inliers(bool), rms) with plane n.x + d = 0, n pointing along prefer_normal.
    """
    rng = rng or np.random.default_rng(0)
    pts = np.asarray(points, float)
    n = len(pts)
    if n < 50:
        return None
    pref = np.asarray(prefer_normal, float)
    best = (0, None)
    cos_lim = np.cos(np.radians(max_tilt_deg))
    sub = pts if n <= 20000 else pts[rng.choice(n, 20000, replace=False)]
    for _ in range(iters):
        a, b, c = sub[rng.choice(len(sub), 3, replace=False)]
        nrm = np.cross(b - a, c - a)
        ln = np.linalg.norm(nrm)
        if ln < 1e-9:
            continue
        nrm = nrm / ln
        if nrm @ pref < 0:
            nrm = -nrm
        if nrm @ pref < cos_lim:
            continue
        d = -nrm @ a
        cnt = int((np.abs(sub @ nrm + d) < tol).sum())
        if cnt > best[0]:
            best = (cnt, (nrm, d))
    if best[1] is None:
        return None
    nrm, d = best[1]
    for _ in range(2):                      # least-squares refinement on inliers
        inl = np.abs(pts @ nrm + d) < tol
        if inl.sum() < 50:
            break
        c = pts[inl].mean(0)
        _, _, vt = np.linalg.svd(pts[inl] - c, full_matrices=False)
        nrm = vt[2]
        if nrm @ pref < 0:
            nrm = -nrm
        d = -nrm @ c
    inl = np.abs(pts @ nrm + d) < tol
    rms = float(np.sqrt(np.mean((pts[inl] @ nrm + d) ** 2))) if inl.any() else float("nan")
    return {"normal": nrm, "d": float(d), "inliers": inl, "rms": rms}


def oriented_extent_xy(xy):
    """PCA box of 2-D points: returns (centre(2), length, width, yaw_rad of the long axis)."""
    xy = np.asarray(xy, float)
    c = xy.mean(0)
    if len(xy) < 3:
        return c, 0.0, 0.0, 0.0
    cov = np.cov((xy - c).T)
    w, v = np.linalg.eigh(cov)
    major = v[:, 1]
    minor = np.array([-major[1], major[0]])
    a = (xy - c) @ major
    b = (xy - c) @ minor
    centre = c + major * (a.max() + a.min()) / 2 + minor * (b.max() + b.min()) / 2
    yaw = float(np.arctan2(major[1], major[0]))
    if yaw <= -np.pi / 2:
        yaw += np.pi
    elif yaw > np.pi / 2:
        yaw -= np.pi
    return centre, float(a.max() - a.min()), float(b.max() - b.min()), yaw
