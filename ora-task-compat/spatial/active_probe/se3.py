"""Rotation / rigid transform helpers (NumPy only). Quaternions are xyzw. T_ab maps b-frame points into a."""
import numpy as np


def skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def exp_so3(w):
    w = np.asarray(w, float); th = float(np.linalg.norm(w))
    if th < 1e-12: return np.eye(3) + skew(w)
    k = skew(w / th)
    return np.eye(3) + np.sin(th) * k + (1 - np.cos(th)) * (k @ k)


def log_so3(R):
    R = np.asarray(R, float)
    c = np.clip((np.trace(R) - 1) / 2, -1., 1.); th = float(np.arccos(c))
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-9: return v / 2
    if np.pi - th < 1e-6:
        # near pi: axis from the symmetric part
        A = (R + np.eye(3)) / 2; i = int(np.argmax(np.diag(A)))
        axis = A[:, i] / np.sqrt(max(A[i, i], 1e-12))
        if axis @ v < 0: axis = -axis
        return axis * th
    return v * th / (2 * np.sin(th))


def rot_angle(R):
    return float(np.linalg.norm(log_so3(R)))


def quat_to_mat(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R):
    w = log_so3(R); th = np.linalg.norm(w)
    if th < 1e-12: return np.array([0., 0., 0., 1.])
    return np.r_[np.sin(th / 2) * w / th, np.cos(th / 2)]


def make_T(R, t):
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
    return T


def inv_T(T):
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def apply_T(T, P):
    return np.asarray(P, float) @ T[:3, :3].T + T[:3, 3]


def pose_to_T(pose_xyz_xyzw):
    p = np.asarray(pose_xyz_xyzw, float)
    return make_T(quat_to_mat(p[3:7]), p[:3])


def pose_diff(T_est, T_ref):
    """Rotation (deg) and translation (m) difference between two transforms of the same kind."""
    D = inv_T(T_ref) @ T_est
    return {'rotation_deg': float(np.degrees(rot_angle(D[:3, :3]))), 'translation_m': float(np.linalg.norm(T_est[:3, 3] - T_ref[:3, 3]))}


def rot_between(a, b):
    """Minimal rotation R with R a = b (unit vectors)."""
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    v = np.cross(a, b); s = np.linalg.norm(v); c = float(a @ b)
    if s < 1e-12:
        if c > 0: return np.eye(3)
        p = np.cross(a, [1., 0, 0]) if abs(a[0]) < .9 else np.cross(a, [0, 1., 0])
        return exp_so3(np.pi * p / np.linalg.norm(p))
    return exp_so3(v / s * np.arctan2(s, c))


def yaw_about(R, axis):
    """Signed rotation of R about the unit axis (swing-twist twist angle), radians."""
    w = log_so3(R); th = np.linalg.norm(w)
    if th < 1e-12: return 0.
    q = np.r_[np.sin(th / 2) * w / th, np.cos(th / 2)]
    return float(2 * np.arctan2(q[:3] @ axis, q[3]))
