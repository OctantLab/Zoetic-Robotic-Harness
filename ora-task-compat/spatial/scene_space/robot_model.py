"""Robot self-model from a URDF and its meshes (NumPy + stdlib only).

Used for two things:
  * knowing which measured depth points are the robot itself (so the arm is not
    reconstructed as an object), and
  * the volume the gripper / arm sweeps when a planned motion is checked.

Inputs are the robot's own design files (URDF + STL) and its own joint readings, which are
available on a real robot as well.  The surface is represented by sampled mesh vertices
("surface points"); a point with an inflation radius is the collision primitive.
"""
from __future__ import annotations

import os
import struct
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from .geometry import axis_angle_R, inv_T, pose_to_T, rpy_to_R


def _origin(el):
    T = np.eye(4)
    if el is None:
        return T
    xyz = [float(v) for v in el.get("xyz", "0 0 0").split()]
    rpy = [float(v) for v in el.get("rpy", "0 0 0").split()]
    T[:3, :3] = rpy_to_R(rpy)
    T[:3, 3] = xyz
    return T


def load_stl_vertices(path):
    """Vertices of a binary or ASCII STL as (N, 3) float array (duplicates not removed)."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if len(data) == 84 + 50 * n:
            rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                                offset=84, count=n)
            return rec["v"].reshape(-1, 3).astype(np.float64)
    verts = []
    for line in data.decode("ascii", "ignore").splitlines():
        s = line.split()
        if len(s) == 4 and s[0] == "vertex":
            verts.append([float(s[1]), float(s[2]), float(s[3])])
    return np.asarray(verts, float).reshape(-1, 3)


def voxel_downsample(points, cell):
    if len(points) == 0:
        return points
    key = np.floor(points / cell).astype(np.int64)
    _, idx = np.unique(key, axis=0, return_index=True)
    return points[np.sort(idx)]


@dataclass
class Joint:
    name: str
    kind: str
    parent: str
    child: str
    T_origin: np.ndarray
    axis: np.ndarray
    lower: float = -np.inf
    upper: float = np.inf


@dataclass
class RobotModel:
    """Kinematic tree + sampled surface points per link, in link frames."""
    joints: Dict[str, Joint]
    link_points: Dict[str, np.ndarray]
    root: str
    source: str = ""
    sample_cell_m: float = 0.008
    _order: List[str] = field(default_factory=list)

    @classmethod
    def from_urdf(cls, urdf_path, mesh_dir=None, sample_cell_m=0.008, cache_path=None):
        """Parse the URDF; sample each link's visual meshes to roughly one point per cell.

        `cache_path` (npz) avoids re-reading tens of MB of STL on every start.
        """
        root = ET.parse(urdf_path).getroot()
        mesh_dir = mesh_dir or os.path.dirname(os.path.abspath(urdf_path))
        joints, children = {}, set()
        for j in root.findall("joint"):
            ax = j.find("axis")
            axis = np.array([float(v) for v in (ax.get("xyz") if ax is not None else "0 0 1").split()])
            lim = j.find("limit")
            joints[j.get("name")] = Joint(
                j.get("name"), j.get("type"), j.find("parent").get("link"), j.find("child").get("link"),
                _origin(j.find("origin")), axis,
                float(lim.get("lower", "-inf")) if lim is not None else -np.inf,
                float(lim.get("upper", "inf")) if lim is not None else np.inf)
            children.add(j.find("child").get("link"))
        links = [l.get("name") for l in root.findall("link")]
        base = [l for l in links if l not in children][0]
        cached = None
        if cache_path and os.path.exists(cache_path):
            z = np.load(cache_path, allow_pickle=False)
            if float(z["__cell"]) == sample_cell_m and str(z["__urdf_mtime"]) == str(os.path.getmtime(urdf_path)):
                cached = {k: z[k] for k in z.files if not k.startswith("__")}
        link_points = {}
        for l in root.findall("link"):
            name = l.get("name")
            if cached is not None and name in cached:
                link_points[name] = cached[name]
                continue
            parts = []
            for vis in l.findall("visual") or l.findall("collision"):
                mesh = vis.find("geometry/mesh")
                if mesh is None:
                    continue
                fn = mesh.get("filename").replace("package://", "")
                cand = [os.path.join(mesh_dir, fn), os.path.join(mesh_dir, os.path.basename(fn)),
                        os.path.join(mesh_dir, "meshes", os.path.basename(fn))]
                path = next((c for c in cand if os.path.exists(c)), None)
                if path is None:
                    continue
                v = load_stl_vertices(path)
                scale = [float(s) for s in mesh.get("scale", "1 1 1").split()]
                v = voxel_downsample(v * scale, sample_cell_m)
                T = _origin(vis.find("origin"))
                parts.append(v @ T[:3, :3].T + T[:3, 3])
            link_points[name] = voxel_downsample(np.concatenate(parts), sample_cell_m) if parts else np.zeros((0, 3))
        if cache_path and cached is None:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            np.savez_compressed(cache_path, __cell=sample_cell_m, __urdf_mtime=str(os.path.getmtime(urdf_path)),
                                **link_points)
        model = cls(joints, link_points, base, source=str(urdf_path), sample_cell_m=sample_cell_m)
        model._order = model._topological()
        return model

    def _topological(self):
        order, placed, pending = [], {self.root}, list(self.joints.values())
        while pending:
            rest = []
            for j in pending:
                if j.parent in placed:
                    order.append(j.name)
                    placed.add(j.child)
                else:
                    rest.append(j)
            if len(rest) == len(pending):
                break
            pending = rest
        return order

    def fk(self, q: Dict[str, float]):
        """Link transforms in the robot base frame for joint values q (missing joints = 0)."""
        T = {self.root: np.eye(4)}
        for name in self._order:
            j = self.joints[name]
            M = np.eye(4)
            v = float(q.get(name, 0.0))
            if j.kind in ("revolute", "continuous"):
                M[:3, :3] = axis_angle_R(j.axis, v)
            elif j.kind == "prismatic":
                M[:3, 3] = j.axis / (np.linalg.norm(j.axis) or 1.0) * v
            T[j.child] = T[j.parent] @ j.T_origin @ M
        return T

    def surface_points(self, q, links=None):
        """Sampled surface in the base frame: (points (N,3), link index (N,), link names)."""
        T = self.fk(q)
        names = [l for l in (links or self.link_points) if l in T and len(self.link_points.get(l, ()))]
        pts, idx = [], []
        for i, l in enumerate(names):
            p = self.link_points[l]
            pts.append(p @ T[l][:3, :3].T + T[l][:3, 3])
            idx.append(np.full(len(p), i, np.int32))
        if not pts:
            return np.zeros((0, 3)), np.zeros(0, np.int32), names
        return np.concatenate(pts), np.concatenate(idx), names


@dataclass
class ArmKinematics:
    """One arm instance: which URDF joints the readings map to, and where its base is."""
    model: RobotModel
    arm_joints: List[str]
    finger_joints: List[str]
    ee_link: str
    T_world_base: Optional[np.ndarray] = None
    base_source: str = "unset"
    base_residual_m: float = float("nan")
    tool_links: Optional[List[str]] = None       # links that move rigidly with (or on) the hand
    approach_axis_ee: Optional[np.ndarray] = None  # in the ee frame: direction the fingers point
    closing_axis_ee: Optional[np.ndarray] = None   # in the ee frame: line the jaws close along

    def q_dict(self, joint_q, finger_q=None):
        q = {n: float(v) for n, v in zip(self.arm_joints, joint_q)}
        if finger_q is not None:
            q.update({n: float(v) for n, v in zip(self.finger_joints, finger_q)})
        return q

    def estimate_base(self, samples):
        """Base pose from the robot's own readings: pairs (joint_q, measured ee pose in world).

        This is an estimated calibration, not a surveyed one; the residual says how well the
        URDF chain and the reported poses agree.
        """
        Ts = []
        for joint_q, ee_pose in samples:
            T_be = self.model.fk(self.q_dict(joint_q))[self.ee_link]
            Ts.append(pose_to_T(ee_pose) @ inv_T(T_be))
        Ts = np.stack(Ts)
        t = np.median(Ts[:, :3, 3], 0)
        u, _, vt = np.linalg.svd(Ts[:, :3, :3].mean(0))
        R = u @ vt
        if np.linalg.det(R) < 0:
            u[:, -1] *= -1
            R = u @ vt
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, t
        res = []
        for joint_q, ee_pose in samples:
            T_be = self.model.fk(self.q_dict(joint_q))[self.ee_link]
            res.append(np.linalg.norm((T @ T_be)[:3, 3] - np.asarray(ee_pose[:3], float)))
        self.T_world_base, self.base_source = T, "estimated from %d joint/pose readings" % len(samples)
        self.base_residual_m = float(np.max(res)) if res else float("nan")
        return T

    def world_points(self, joint_q, finger_q=None, links=None):
        p, idx, names = self.model.surface_points(self.q_dict(joint_q, finger_q), links)
        Tb = self.T_world_base
        return p @ Tb[:3, :3].T + Tb[:3, 3], idx, names

    def tool_points_in_ee(self, finger_q=None):
        """Hand + fingers surface in the end-effector frame, for sweeping a planned hand pose.

        Returns (points, part index, part names).
        """
        links = self.tool_links or self._default_tool_links()
        q = self.q_dict(np.zeros(len(self.arm_joints)), finger_q)
        T = self.model.fk(q)
        Tinv = inv_T(T[self.ee_link])
        pts, idx, names = [], [], []
        for l in links:
            p = self.model.link_points.get(l)
            if p is None or not len(p):
                continue
            M = Tinv @ T[l]
            pts.append(p @ M[:3, :3].T + M[:3, 3])
            idx.append(np.full(len(p), len(names), np.int32))
            names.append(l)
        if not pts:
            return np.zeros((0, 3)), np.zeros(0, np.int32), names
        return np.concatenate(pts), np.concatenate(idx), names

    def pad_region(self, finger_q, distal_fraction=0.45):
        """Space between the finger pads in the ee frame.

        Returns dict(axis c, approach a, third t, c_range, a_range, t_range) or None.  The pads
        are taken as the distal part of each finger link; the gap is between their inner faces.
        """
        pts, part, names = self.tool_points_in_ee(finger_q)
        fl = [i for i, n in enumerate(names) if n in self.finger_links()]
        if len(fl) < 2:
            return None
        A, B = pts[part == fl[0]], pts[part == fl[1]]
        c = self.closing_axis_ee
        if c is None:
            j = self.model.joints[self.finger_joints[0]]
            T = self.model.fk({})
            c = (inv_T(T[self.ee_link]) @ T[j.child])[:3, :3] @ (j.axis / np.linalg.norm(j.axis))
        c = np.asarray(c, float) / np.linalg.norm(c)
        a = self.approach_axis_ee
        if a is None:
            both = np.concatenate([A, B])
            cand = [e for e in np.eye(3) if abs(e @ c) < 0.5]
            a = max(cand, key=lambda e: np.ptp(both @ e))
            if abs((both @ a).max()) < abs((both @ a).min()):
                a = -a
        a = np.asarray(a, float) / np.linalg.norm(a)
        t = np.cross(c, a)
        if (A @ c).mean() > (B @ c).mean():
            A, B = B, A
        sa = np.concatenate([A, B]) @ a
        cut = sa.max() - distal_fraction * (sa.max() - sa.min())
        Ad, Bd = A[A @ a >= cut], B[B @ a >= cut]
        if not len(Ad) or not len(Bd):
            return None
        both = np.concatenate([Ad, Bd])
        return {"c": c, "a": a, "t": t, "c_range": (float((Ad @ c).max()), float((Bd @ c).min())),
                "a_range": (float(cut), float(sa.max())), "t_range": (float((both @ t).min()), float((both @ t).max()))}

    def finger_links(self):
        return [self.model.joints[j].child for j in self.finger_joints if j in self.model.joints]

    def _default_tool_links(self):
        """The ee link, everything below it, and its fixed-joint parent."""
        below, changed = {self.ee_link}, True
        while changed:
            changed = False
            for j in self.model.joints.values():
                if j.parent in below and j.child not in below:
                    below.add(j.child)
                    changed = True
        for j in self.model.joints.values():
            if j.child == self.ee_link and j.kind == "fixed":
                below.add(j.parent)
        return [l for l in self.model.link_points if l in below]
