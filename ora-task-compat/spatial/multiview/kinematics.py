"""Serial-arm kinematics from a robot URDF. Pure Python + NumPy.

Used for three things, all from the robot's own design data and joint readings:
  * wrist-camera pose = forward kinematics x fixed camera mount;
  * checking whether a planned viewing pose is reachable (damped least-squares IK);
  * boxes around the robot's own links, to drop robot points from a fused cloud.

No scene data is read here.
"""
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from . import geometry as g


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _origin(element):
    T = np.eye(4)
    if element is not None:
        T[:3, 3] = [float(v) for v in element.get('xyz', '0 0 0').split()]
        T[:3, :3] = _rpy(*[float(v) for v in element.get('rpy', '0 0 0').split()])
    return T


def _axis_rotation(axis, angle):
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def stl_bounds(path):
    """Axis-aligned bounds of a binary or ASCII STL in its own units."""
    data = Path(path).read_bytes()
    count = struct.unpack_from('<I', data, 80)[0] if len(data) >= 84 else 0
    if len(data) == 84 + 50 * count and count:
        tri = np.frombuffer(data, dtype=np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')]),
                            count=count, offset=84)['v'].reshape(-1, 3)
    else:
        tri = np.array([[float(x) for x in line.split()[1:4]] for line in data.decode('ascii', 'replace').splitlines()
                        if line.strip().startswith('vertex')])
    if not len(tri):
        raise ValueError('empty STL: %s' % path)
    return tri.min(axis=0).astype(np.float64), tri.max(axis=0).astype(np.float64)


class Joint:
    def __init__(self, element):
        self.name = element.get('name')
        self.kind = element.get('type')
        self.parent = element.find('parent').get('link')
        self.child = element.find('child').get('link')
        self.origin = _origin(element.find('origin'))
        axis = element.find('axis')
        self.axis = np.array([float(v) for v in axis.get('xyz').split()]) if axis is not None else np.array([0.0, 0.0, 1.0])
        limit = element.find('limit')
        self.lower = float(limit.get('lower')) if limit is not None and limit.get('lower') is not None else -np.inf
        self.upper = float(limit.get('upper')) if limit is not None and limit.get('upper') is not None else np.inf

    def motion(self, q):
        T = np.eye(4)
        if self.kind in ('revolute', 'continuous'):
            T[:3, :3] = _axis_rotation(self.axis, q)
        elif self.kind == 'prismatic':
            T[:3, 3] = self.axis / np.linalg.norm(self.axis) * q
        return T


class Arm:
    """One serial chain base -> tip from a URDF, plus every link hanging off it."""

    def __init__(self, urdf_path, tip_link, base_link=None):
        self.urdf_path = Path(urdf_path)
        root = ET.parse(self.urdf_path).getroot()
        self.joints = {j.get('name'): Joint(j) for j in root.findall('joint')}
        self.by_child = {j.child: j for j in self.joints.values()}
        children = set(self.by_child)
        self.links = {l.get('name'): l for l in root.findall('link')}
        self.base_link = base_link or next(n for n in self.links if n not in children)
        chain, link = [], tip_link
        while link != self.base_link:
            if link not in self.by_child:
                raise ValueError('link %s is not below %s' % (tip_link, self.base_link))
            chain.append(self.by_child[link])
            link = chain[-1].parent
        self.chain = chain[::-1]
        self.tip_link = tip_link
        self.active = [j for j in self.chain if j.kind in ('revolute', 'continuous', 'prismatic')]
        self.lower = np.array([j.lower for j in self.active])
        self.upper = np.array([j.upper for j in self.active])
        self._bounds = {}
        self.unread_meshes = []

    @property
    def dof(self):
        return len(self.active)

    # ------------------------------------------------------------ forward
    def fk(self, q):
        return self._chain_frames(q)[0]

    def _chain_frames(self, q):
        """Tip pose, plus each active joint's frame (after its own motion) for the Jacobian."""
        if len(q) != self.dof:
            raise ValueError('expected %d joint values' % self.dof)
        T, k, frames = np.eye(4), 0, []
        for j in self.chain:
            T = T @ j.origin
            if j.kind != 'fixed':
                frames.append((T.copy(), j))
                T = T @ j.motion(q[k])
                k += 1
        return T, frames

    def link_poses(self, q, extra=None):
        """Pose of every link reachable from the base. `extra` maps other joint names
        (e.g. finger slides) to values; unspecified movable joints are taken at 0."""
        values = {j.name: float(v) for j, v in zip(self.active, q)}
        values.update(extra or {})
        poses, todo = {self.base_link: np.eye(4)}, [self.base_link]
        by_parent = {}
        for j in self.joints.values():
            by_parent.setdefault(j.parent, []).append(j)
        while todo:
            link = todo.pop()
            for j in by_parent.get(link, []):
                poses[j.child] = poses[link] @ j.origin @ j.motion(values.get(j.name, 0.0))
                todo.append(j.child)
        return poses

    def jacobian(self, q):
        T, frames = self._chain_frames(q)
        J = np.zeros((6, self.dof))
        for k, (F, j) in enumerate(frames):
            axis = F[:3, :3] @ (j.axis / np.linalg.norm(j.axis))
            if j.kind == 'prismatic':
                J[:3, k] = axis
            else:
                J[:3, k] = np.cross(axis, T[:3, 3] - F[:3, 3])
                J[3:, k] = axis
        return T, J

    # ------------------------------------------------------------ inverse
    def ik(self, T_target, q0, position_tol=1e-3, rotation_tol=5e-3, iterations=200, damping=0.05,
           limit_margin=0.02, free_roll_axis=None):
        """Damped least squares from seed q0, clamped to the URDF joint limits.

        `free_roll_axis` (0, 1 or 2) leaves rotation about that target axis free.
        Returns (q, ok, position_error_m, rotation_error_rad).
        """
        q = np.clip(np.asarray(q0, dtype=np.float64), self.lower + limit_margin, self.upper - limit_margin)
        lo, hi = self.lower + limit_margin, self.upper - limit_margin
        perr = rerr = np.inf
        for _ in range(iterations):
            T, J = self.jacobian(q)
            dp = T_target[:3, 3] - T[:3, 3]
            Rerr = T_target[:3, :3] @ T[:3, :3].T
            angle = g.rotation_angle(Rerr)
            w = np.array([Rerr[2, 1] - Rerr[1, 2], Rerr[0, 2] - Rerr[2, 0], Rerr[1, 0] - Rerr[0, 1]])
            if np.linalg.norm(w) > 1e-12:
                w = w / np.linalg.norm(w) * angle
            if free_roll_axis is not None:
                a = T_target[:3, free_roll_axis]
                w = w - (w @ a) * a
                P = np.eye(3) - np.outer(a, a)
                J = np.vstack([J[:3], P @ J[3:]])
            perr, rerr = float(np.linalg.norm(dp)), float(np.linalg.norm(w))
            if perr < position_tol and rerr < rotation_tol:
                return q, True, perr, rerr
            e = np.concatenate([dp, w])
            step = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(6), e)
            scale = min(1.0, 0.3 / max(np.abs(step).max(), 1e-12))
            q = np.clip(q + scale * step, lo, hi)
        return q, False, perr, rerr

    # ------------------------------------------------------------ robot body
    def link_boxes(self, q, T_ref_base=None, extra=None, margin=0.015, mesh_scale=1.0, fallback_half_m=0.05):
        """Oriented boxes (T_ref_box, lo, hi) around each link's visual mesh, grown by `margin`.

        From the manufacturer meshes named in the URDF: a coarse envelope for
        removing robot points from a cloud, not a collision model.
        """
        T_ref_base = np.eye(4) if T_ref_base is None else T_ref_base
        poses = self.link_poses(q, extra)
        boxes = []
        for name, T in poses.items():
            for visual in self.links[name].findall('visual'):
                mesh = visual.find('geometry/mesh')
                if mesh is None:
                    continue
                path = (self.urdf_path.parent / mesh.get('filename')).resolve()
                if path not in self._bounds:
                    try:
                        self._bounds[path] = stl_bounds(path)
                    except (OSError, ValueError, struct.error):
                        # Not an STL this reader understands (e.g. GLB): fall back to a fixed box at the link.
                        self._bounds[path] = (np.full(3, -fallback_half_m), np.full(3, fallback_half_m))
                        self.unread_meshes.append(path.name)
                lo, hi = self._bounds[path]
                scale = np.array([float(v) for v in mesh.get('scale', '1 1 1').split()]) * mesh_scale
                lo, hi = np.minimum(lo * scale, hi * scale), np.maximum(lo * scale, hi * scale)
                boxes.append((T_ref_base @ T @ _origin(visual.find('origin')), lo - margin, hi + margin))
        return boxes

    def link_points(self, q, T_ref_base=None, extra=None):
        """Link origins in the reference frame, for coarse workspace checks."""
        T_ref_base = np.eye(4) if T_ref_base is None else T_ref_base
        return {name: (T_ref_base @ T)[:3, 3] for name, T in self.link_poses(q, extra).items()}
