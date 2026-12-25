"""M08 standalone robot kinematics, collision clearance, Cartesian line planner, and depth table estimator.

Pure Python + NumPy + SciPy (+ optional hppfcl for exact STL convex-hull signed distance).
Zero ORA, robodojo_generic, or simulator imports.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation, Slerp

from zoetic.storage import WORKSPACE_ROOT

try:
    import hppfcl as _hppfcl
except ImportError:  # pragma: no cover
    _hppfcl = None

UPSTREAM_BASE_POS_M = {"left": (-0.30, -0.45, 0.765), "right": (0.30, -0.45, 0.765)}
DEFAULT_B601_OFFSETS_M = {"left": (0.05, 0.05, 0.20), "right": (-0.05, 0.05, 0.20)}
# RoboDojo dual-arm root rotation: wxyz=[0.707, 0, 0, 0.707] -> +90 deg about world +Z
BASE_ROT_MATRIX = Rotation.from_quat([0.0, 0.0, math.sqrt(0.5), math.sqrt(0.5)]).as_matrix()


@dataclass(frozen=True)
class _JointSpec:
    name: str
    joint_type: str
    parent: str
    child: str
    origin_xyz: np.ndarray
    origin_rot: np.ndarray
    axis: np.ndarray
    lower: float
    upper: float


@dataclass(frozen=True)
class _ConvexMesh:
    vertices: np.ndarray
    face_normals: np.ndarray
    face_offsets: np.ndarray
    fcl_convex: Any | None


@dataclass(frozen=True)
class _LinkSpheres:
    centers: np.ndarray
    radii: np.ndarray
    bound_center: np.ndarray
    bound_radius: float


@dataclass
class _EscapeGuard:
    """Allow monotonic outward movement up to 0.16 rad when starting inside a clearance guard."""

    min_m: float
    start_val: float
    prev_q: np.ndarray
    start_mono: float | None = None
    prior_travel: float = 0.0
    max_travel: float = 0.16
    prev_val: float = field(init=False)
    prev_mono: float | None = field(init=False)
    escaping: bool = field(init=False)
    escape_travel: float = field(init=False)

    def __post_init__(self) -> None:
        self.prev_q = np.asarray(self.prev_q, dtype=np.float64).copy()
        self.prev_val = float(self.start_val)
        self.start_mono = None if self.start_mono is None else float(self.start_mono)
        self.prev_mono = self.start_mono
        self.escaping = float(self.start_val) < float(self.min_m)
        self.escape_travel = float(self.prior_travel)

    def check(self, val: float, q_cur: Sequence[float], *, mono_val: float | None = None) -> bool:
        """Return True if permitted to continue, False if guard must block."""
        q_arr = np.asarray(q_cur, dtype=np.float64)
        v = float(val)
        m = self.prev_mono if mono_val is None else float(mono_val)
        if v < self.min_m:
            if not self.escaping:
                return False
            dq = float(np.max(np.abs(q_arr - self.prev_q)))
            if dq <= 1e-9:
                # Stationary hold step (e.g., partner holding while other arm separates)
                self.prev_q = q_arr
                return True
            if self.escape_travel + dq > self.max_travel:
                return False
            if v < 0.0:
                # When meshes overlap, BVH penetration depth is non-monotonic; require strict monotone separation via sphere envelope.
                if mono_val is None or self.start_mono is None or self.prev_mono is None:
                    return False
                if m <= self.prev_mono + 1e-4 or m <= self.start_mono + 1e-4:
                    return False
            else:
                if v <= self.prev_val + 1e-5 or v <= self.start_val + 1e-5:
                    return False
            self.escape_travel += dq
            self.prev_val = v
            self.prev_q = q_arr
            if mono_val is not None:
                self.prev_mono = m
            return True
        self.escaping = False
        self.escape_travel = 0.0
        self.prev_val = v
        self.prev_q = q_arr
        if mono_val is not None:
            self.prev_mono = m
        return True


@dataclass(frozen=True)
class _RobotModelData:
    robot: str
    controlled_link: str
    active_joints: tuple[_JointSpec, ...]
    extra_joints: tuple[_JointSpec, ...]
    default_finger_q: dict[str, float]
    retract_q: np.ndarray
    link_spheres: dict[str, _LinkSpheres]
    self_ignore: dict[str, frozenset[str]]
    table_exempt_links: frozenset[str]
    convex_hulls: dict[str, _ConvexMesh]
    link_meshes: dict[str, Path]
    bvh_cache: dict[str, Any]


def _rotvec_from_matrix(rot: np.ndarray) -> np.ndarray:
    trace = float(rot[0, 0] + rot[1, 1] + rot[2, 2])
    theta = math.acos(max(-1.0, min(1.0, 0.5 * (trace - 1.0))))
    vee = np.array([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]], dtype=np.float64)
    if theta < 1e-7:
        return 0.5 * vee
    if math.pi - theta < 1e-5:
        return Rotation.from_matrix(rot).as_rotvec()
    return (0.5 * theta / math.sin(theta)) * vee


def _rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    t = 1.0 - c
    x, y, z = float(axis[0]), float(axis[1]), float(axis[2])
    return np.array(
        [[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
         [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
         [t * x * z - s * y, t * y * z + s * x, t * z * z + c]],
        dtype=np.float64,
    )


def _load_stl_triangles(stl_path: Path) -> tuple[np.ndarray, np.ndarray]:
    raw = np.fromfile(stl_path, dtype=np.uint8)
    tris: np.ndarray | None = None
    if raw.size > 84:
        tri_count = int(np.frombuffer(raw[80:84], dtype="<u4")[0])
        if 84 + 50 * tri_count == raw.size and tri_count > 0:
            dt = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
            tris = np.frombuffer(raw[84:], dtype=dt)["v"].astype(np.float64)
    if tris is None:
        pts = [
            [float(x) for x in ln.split()[1:4]]
            for ln in raw.tobytes().decode("utf-8", "ignore").splitlines()
            if ln.strip().startswith("vertex ")
        ]
        if not pts:
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)
        arr = np.asarray(pts, dtype=np.float64)
        n_tri = len(arr) // 3
        tris = arr[: n_tri * 3].reshape(n_tri, 3, 3)
    uniq_pts, inv = np.unique(tris.reshape(-1, 3), axis=0, return_inverse=True)
    return np.ascontiguousarray(uniq_pts, dtype=np.float64), np.ascontiguousarray(inv.reshape(-1, 3), dtype=np.int64)


def _load_stl_vertices(stl_path: Path) -> np.ndarray:
    pts, _ = _load_stl_triangles(stl_path)
    return pts


def _build_bvh_mesh(stl_path: Path) -> Any | None:
    if _hppfcl is None:
        return None
    pts, faces = _load_stl_triangles(stl_path)
    if len(pts) == 0 or len(faces) == 0:
        return None
    vv, tv = _hppfcl.StdVec_Vec3f(), _hppfcl.StdVec_Triangle()
    vv.extend(pts)
    for tri in faces:
        tv.append(_hppfcl.Triangle(int(tri[0]), int(tri[1]), int(tri[2])))
    bvh = _hppfcl.BVHModelOBBRSS()
    bvh.beginModel(len(faces), len(pts))
    bvh.addSubModel(vv, tv)
    bvh.endModel()
    return bvh


def _bvh_signed_distance(bvh_a: Any, tf_a: np.ndarray, bvh_b: Any, tf_b: np.ndarray) -> float:
    t1 = _hppfcl.Transform3f(np.ascontiguousarray(tf_a[:3, :3]), np.ascontiguousarray(tf_a[:3, 3]))
    t2 = _hppfcl.Transform3f(np.ascontiguousarray(tf_b[:3, :3]), np.ascontiguousarray(tf_b[:3, 3]))
    creq, cres = _hppfcl.CollisionRequest(), _hppfcl.CollisionResult()
    if _hppfcl.collide(bvh_a, t1, bvh_b, t2, creq, cres):
        pen = 0.0
        if cres.numContacts() > 0:
            pen = max(0.0, float(cres.getContact(0).penetration_depth))
        return -max(1e-4, pen)
    dreq, dres = _hppfcl.DistanceRequest(), _hppfcl.DistanceResult()
    return float(_hppfcl.distance(bvh_a, t1, bvh_b, t2, dreq, dres))


def _build_convex_mesh(stl_path: Path) -> _ConvexMesh:
    pts = _load_stl_vertices(stl_path)
    ext_pts = np.ascontiguousarray(pts[ConvexHull(pts).vertices], dtype=np.float64)
    hull = ConvexHull(ext_pts)
    normals = np.ascontiguousarray(hull.equations[:, :3], dtype=np.float64)
    offsets = np.ascontiguousarray(hull.equations[:, 3], dtype=np.float64)
    fcl_obj = None
    if _hppfcl is not None:
        vv, tv = _hppfcl.StdVec_Vec3f(), _hppfcl.StdVec_Triangle()
        for pt in ext_pts:
            vv.append(pt)
        for tri in hull.simplices:
            tv.append(_hppfcl.Triangle(int(tri[0]), int(tri[1]), int(tri[2])))
        fcl_obj = _hppfcl.Convex(vv, tv)
    return _ConvexMesh(vertices=ext_pts, face_normals=normals, face_offsets=offsets, fcl_convex=fcl_obj)


def sat_convex_signed_distance(mesh_a: _ConvexMesh, tf_a: np.ndarray, mesh_b: _ConvexMesh, tf_b: np.ndarray) -> float:
    """Pure NumPy face-normal + center-axis separating-axis signed distance fallback."""
    va = mesh_a.vertices @ tf_a[:3, :3].T + tf_a[:3, 3]
    vb = mesh_b.vertices @ tf_b[:3, :3].T + tf_b[:3, 3]
    delta = vb.mean(axis=0) - va.mean(axis=0)
    dn = float(np.linalg.norm(delta))
    extra = (delta / dn).reshape(1, 3) if dn > 1e-9 else np.array([[1.0, 0.0, 0.0]])
    axes = np.vstack([mesh_a.face_normals @ tf_a[:3, :3].T, mesh_b.face_normals @ tf_b[:3, :3].T, extra])
    pa, pb = va @ axes.T, vb @ axes.T
    return float(np.maximum(pa.min(axis=0) - pb.max(axis=0), pb.min(axis=0) - pa.max(axis=0)).max())


def _convex_signed_distance(mesh_a: _ConvexMesh, tf_a: np.ndarray, mesh_b: _ConvexMesh, tf_b: np.ndarray) -> float:
    if _hppfcl is not None and mesh_a.fcl_convex is not None and mesh_b.fcl_convex is not None:
        req, res = _hppfcl.DistanceRequest(), _hppfcl.DistanceResult()
        req.enable_signed_distance = True
        t1 = _hppfcl.Transform3f(np.ascontiguousarray(tf_a[:3, :3]), np.ascontiguousarray(tf_a[:3, 3]))
        t2 = _hppfcl.Transform3f(np.ascontiguousarray(tf_b[:3, :3]), np.ascontiguousarray(tf_b[:3, 3]))
        return float(_hppfcl.distance(mesh_a.fcl_convex, t1, mesh_b.fcl_convex, t2, req, res))
    return sat_convex_signed_distance(mesh_a, tf_a, mesh_b, tf_b)


def _pack_link_spheres(raw_list: Sequence[dict[str, Any]]) -> _LinkSpheres:
    centers = np.asarray([s["center"] for s in raw_list], dtype=np.float64).reshape(-1, 3)
    radii = np.asarray([s["radius"] for s in raw_list], dtype=np.float64).reshape(-1)
    bc = centers.mean(axis=0)
    br = float(np.max(np.linalg.norm(centers - bc, axis=1) + radii))
    return _LinkSpheres(centers=centers, radii=radii, bound_center=bc, bound_radius=br)


def _parse_urdf_joints(urdf_path: Path) -> tuple[dict[str, _JointSpec], dict[str, Path]]:
    root = ET.parse(urdf_path).getroot()
    by_child: dict[str, _JointSpec] = {}
    meshes: dict[str, Path] = {}
    for link_el in root.findall("link"):
        mesh_el = link_el.find("collision/geometry/mesh")
        if mesh_el is not None and mesh_el.get("filename"):
            mp = Path(mesh_el.attrib["filename"])
            mp = mp if mp.is_absolute() else (urdf_path.parent / mp).resolve()
            if mp.is_file():
                meshes[link_el.attrib["name"]] = mp
    for j_el in root.findall("joint"):
        orig, ax_el, lim = j_el.find("origin"), j_el.find("axis"), j_el.find("limit")
        xyz = [float(v) for v in (orig.get("xyz", "0 0 0") if orig is not None else "0 0 0").split()]
        rpy = [float(v) for v in (orig.get("rpy", "0 0 0") if orig is not None else "0 0 0").split()]
        axis = np.asarray([float(v) for v in (ax_el.get("xyz", "0 0 1") if ax_el is not None else "0 0 1").split()], dtype=np.float64)
        an = float(np.linalg.norm(axis))
        axis = axis / an if an > 1e-9 else axis
        jtype = j_el.attrib["type"]
        lo = float(lim.get("lower", "-3.14159265")) if lim is not None else -math.pi
        hi = float(lim.get("upper", "3.14159265")) if lim is not None else math.pi
        if jtype == "revolute":
            lo, hi = max(lo, -math.pi), min(hi, math.pi)
        child = j_el.find("child").attrib["link"]  # type: ignore[union-attr]
        by_child[child] = _JointSpec(
            j_el.attrib["name"], jtype, j_el.find("parent").attrib["link"], child,  # type: ignore[union-attr]
            np.asarray(xyz, dtype=np.float64), Rotation.from_euler("xyz", rpy).as_matrix(), axis, lo, hi,
        )
    return by_child, meshes


@lru_cache(maxsize=4)
def _load_robot_model(robot: str) -> _RobotModelData:
    if robot == "b601":
        urdf_path = WORKSPACE_ROOT / "work/ora-b601-pickup/robot/robot.urdf"
        controlled_link, retract_q = "gripper_end", np.array([0.0, -1.0, -1.2, 0.0, 0.0, 0.0])
        default_fingers = {"joint_left": 0.05, "joint_right": 0.05}
        table_exempt = frozenset({"base_link", "gripper_left", "gripper_right"})
        ignore_raw = {
            "base_link": {"link1", "link2"}, "link1": {"base_link", "link2", "link3"},
            "link2": {"base_link", "link1", "link3", "link4"}, "link3": {"link1", "link2", "link4", "link5"},
            "link4": {"link2", "link3", "link5", "link6", "gripper_end"},
            "link5": {"link3", "link4", "link6", "gripper_end", "gripper_left", "gripper_right"},
            "link6": {"link4", "link5", "gripper_end", "gripper_left", "gripper_right"},
            "gripper_end": {"link4", "link5", "link6", "gripper_left", "gripper_right"},
            "gripper_left": {"link5", "link6", "gripper_end", "gripper_right"},
            "gripper_right": {"link5", "link6", "gripper_end", "gripper_left"},
        }
    elif robot == "arx_x5":
        urdf_path = WORKSPACE_ROOT / "ora-runtime/robodojo-runtime/assets/Assets/Robots/x5/X5A.urdf"
        controlled_link, retract_q = "link6", np.array([0.0, 0.8, 0.8, 0.0, 0.0, 0.0])
        default_fingers = {"joint7": 0.044, "joint8": 0.044}
        table_exempt = frozenset({"base_link"})
        ignore_raw = {
            "base_link": {"link1", "link2"}, "link1": {"base_link", "link2"}, "link2": {"link1", "link3", "link4"},
            "link3": {"link2", "link4", "link5"}, "link4": {"link2", "link3", "link5", "link6"},
            "link5": {"link3", "link4", "link6", "link7", "link8"}, "link6": {"link4", "link5", "link7", "link8"},
            "link7": {"link5", "link6", "link8"}, "link8": {"link5", "link6", "link7"},
        }
    else:
        raise ValueError(f"Unsupported robot {robot!r}; expected 'b601' or 'arx_x5'")

    by_child, meshes = _parse_urdf_joints(urdf_path)
    chain: list[_JointSpec] = []
    cur = controlled_link
    while cur != "base_link":
        chain.append(by_child[cur])
        cur = by_child[cur].parent
    chain.reverse()
    active = tuple(j for j in chain if j.joint_type in ("revolute", "prismatic"))
    active_children = {j.child for j in active}

    extra_list: list[_JointSpec] = []
    known, rem = {"base_link"}, list(by_child.values())
    while rem:
        progressed = False
        for j in list(rem):
            if j.parent in known:
                known.add(j.child)
                if j.child not in active_children:
                    extra_list.append(j)
                rem.remove(j)
                progressed = True
        if not progressed:
            break

    link_spheres: dict[str, _LinkSpheres] = {}
    if robot == "b601":
        for fname in ("link-spheres.json", "finger-spheres.json"):
            p = WORKSPACE_ROOT / f"work/ora-task-compat/robodojo_generic/robot_refined/{fname}"
            for k, v in json.loads(p.read_text(encoding="utf-8"))["spheres"].items():
                link_spheres[k] = _pack_link_spheres(v)
    else:
        for lname, mp in meshes.items():
            vox = np.unique(np.round(_load_stl_vertices(mp) / 0.0225).astype(np.int64), axis=0) * 0.0225
            link_spheres[lname] = _pack_link_spheres([{"center": c.tolist(), "radius": 0.015} for c in vox])

    hulls = {k: _build_convex_mesh(meshes[k]) for k in ("link3", "link5") if k in meshes}
    bvh_cache: dict[str, Any] = {}
    if _hppfcl is not None:
        for k in ("link3", "link5"):
            if k in meshes:
                bvh_cache[k] = _build_bvh_mesh(meshes[k])
    return _RobotModelData(
        robot, controlled_link, active, tuple(extra_list), default_fingers,
        retract_q[: len(active)], link_spheres, {k: frozenset(v) for k, v in ignore_raw.items()}, table_exempt, hulls,
        dict(meshes), bvh_cache,
    )


class RobotKinematics:
    """Standalone URDF forward/inverse kinematics, clearance evaluator, and Cartesian line planner."""

    def __init__(self, robot: str = "b601", base_offsets_m: dict[str, list[float]] | None = None) -> None:
        self.robot = robot
        self._model = _load_robot_model(robot)
        self.dof = len(self._model.active_joints)
        self.controlled_link = self._model.controlled_link
        self.joint_names = tuple(j.name for j in self._model.active_joints)
        self.joint_limits = np.array([[j.lower, j.upper] for j in self._model.active_joints], dtype=np.float64)

        def_off = DEFAULT_B601_OFFSETS_M if robot == "b601" else {"left": (0.0, 0.0, 0.0), "right": (0.0, 0.0, 0.0)}
        self.base_transforms: dict[str, np.ndarray] = {}
        for side in ("left", "right"):
            tf = np.eye(4, dtype=np.float64)
            tf[:3, :3] = BASE_ROT_MATRIX
            tf[:3, 3] = np.asarray(UPSTREAM_BASE_POS_M[side]) + np.asarray((base_offsets_m or {}).get(side, def_off[side]))
            self.base_transforms[side] = tf

        rng = np.random.default_rng(20261130)
        lo, hi = self.joint_limits[:, 0], self.joint_limits[:, 1]
        self._multi_seeds = rng.uniform(lo + 0.05 * (hi - lo), hi - 0.05 * (hi - lo), size=(18, self.dof))

    def _validate_arm(self, arm: str) -> np.ndarray:
        if arm not in self.base_transforms:
            raise ValueError(f"arm must be 'left' or 'right'; got {arm!r}")
        return self.base_transforms[arm]

    def _compute_all_link_matrices(self, arm: str, joints_rad: Sequence[float]) -> dict[str, np.ndarray]:
        t_base = self._validate_arm(arm)
        q_raw = np.asarray(joints_rad, dtype=np.float64).reshape(-1)
        if q_raw.size < self.dof:
            raise ValueError(f"Expected at least {self.dof} joint values for {self.robot}, got {q_raw.size}")
        q = q_raw[: self.dof]
        extra_f = q_raw[self.dof :]

        frames: dict[str, np.ndarray] = {"base_link": t_base.copy()}
        for idx, j in enumerate(self._model.active_joints):
            tj = np.eye(4, dtype=np.float64)
            tj[:3, :3] = j.origin_rot @ _rodrigues(j.axis, float(q[idx])) if j.joint_type == "revolute" else j.origin_rot
            tj[:3, 3] = j.origin_xyz if j.joint_type == "revolute" else (j.origin_xyz + j.origin_rot @ (j.axis * float(q[idx])))
            frames[j.child] = frames[j.parent] @ tj

        p_idx = 0
        for j in self._model.extra_joints:
            tj = np.eye(4, dtype=np.float64)
            tj[:3, :3] = j.origin_rot
            if j.joint_type == "prismatic":
                if extra_f.size >= 2 and p_idx < extra_f.size:
                    fval = float(extra_f[p_idx])
                elif extra_f.size == 1:
                    fval = float(extra_f[0])
                else:
                    fval = self._model.default_finger_q.get(j.name, 0.0)
                p_idx += 1
                tj[:3, 3] = j.origin_xyz + j.origin_rot @ (j.axis * fval)
            else:
                tj[:3, 3] = j.origin_xyz
            frames[j.child] = frames[j.parent] @ tj
        return frames

    def pack_arm_q(
        self, joints_rad: Sequence[float], finger_q: float | Sequence[float] | None = None
    ) -> list[float]:
        """Return DOF joint angles optionally suffixed with per-finger prismatic positions."""
        q_arr = [float(v) for v in joints_rad]
        if len(q_arr) > self.dof and finger_q is None:
            return q_arr
        base = q_arr[: self.dof]
        if finger_q is None:
            return base
        if isinstance(finger_q, Sequence) and not isinstance(finger_q, (str, bytes)):
            return [*base, *(float(v) for v in finger_q)]
        return [*base, float(finger_q)]

    def _fk_ee_and_jacobian(self, arm: str, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cur = self.base_transforms[arm].copy()
        origins, axes = np.empty((self.dof, 3), dtype=np.float64), np.empty((self.dof, 3), dtype=np.float64)
        jtypes: list[str] = []
        for idx, j in enumerate(self._model.active_joints):
            p_orig = cur[:3, :3] @ j.origin_xyz + cur[:3, 3]
            r_pre = cur[:3, :3] @ j.origin_rot
            w_ax = r_pre @ j.axis
            origins[idx], axes[idx] = p_orig, w_ax
            jtypes.append(j.joint_type)
            nxt = np.eye(4, dtype=np.float64)
            nxt[:3, :3] = r_pre @ _rodrigues(j.axis, float(q[idx])) if j.joint_type == "revolute" else r_pre
            nxt[:3, 3] = p_orig if j.joint_type == "revolute" else p_orig + w_ax * float(q[idx])
            cur = nxt
        for j in self._model.extra_joints:
            if j.child == self.controlled_link:
                nxt = np.eye(4, dtype=np.float64)
                nxt[:3, :3] = cur[:3, :3] @ j.origin_rot
                nxt[:3, 3] = cur[:3, :3] @ j.origin_xyz + cur[:3, 3]
                cur = nxt
                break
        p_ee = cur[:3, 3]
        jac = np.zeros((6, self.dof), dtype=np.float64)
        for idx in range(self.dof):
            if jtypes[idx] == "revolute":
                jac[:3, idx] = np.cross(axes[idx], p_ee - origins[idx])
                jac[3:, idx] = axes[idx]
            else:
                jac[:3, idx] = axes[idx]
        return cur, jac

    def fk(self, arm: str, joints_rad: Sequence[float]) -> dict[str, Any]:
        frames = self._compute_all_link_matrices(arm, joints_rad)
        t_ee = frames[self.controlled_link]
        q_ee = Rotation.from_matrix(t_ee[:3, :3]).as_quat()
        q_ee = -q_ee if q_ee[3] < 0.0 else q_ee
        link_frames: dict[str, list[float]] = {}
        for lname, tf in frames.items():
            lq = Rotation.from_matrix(tf[:3, :3]).as_quat()
            lq = -lq if lq[3] < 0.0 else lq
            link_frames[lname] = [float(v) for v in (*tf[:3, 3], *lq)]
        return {
            "pose_xyz_xyzw": [float(v) for v in (*t_ee[:3, 3], *q_ee)],
            "matrix_4x4": [[float(x) for x in row] for row in t_ee],
            "link_frames": link_frames,
        }

    def _dls_from_seed(self, arm: str, p_tgt: np.ndarray, r_tgt: np.ndarray, q_init: np.ndarray, max_iters: int = 75) -> tuple[np.ndarray, float, float]:
        lo, hi = self.joint_limits[:, 0], self.joint_limits[:, 1]
        q = np.clip(q_init.astype(np.float64, copy=True), lo, hi)
        lam, eye6 = 1e-3, np.eye(6, dtype=np.float64)
        t_ee, jac = self._fk_ee_and_jacobian(arm, q)
        ep, er = p_tgt - t_ee[:3, 3], _rotvec_from_matrix(r_tgt @ t_ee[:3, :3].T)
        cost = float(ep @ ep + 0.1225 * (er @ er))
        for _ in range(max_iters):
            pe, oe = float(np.linalg.norm(ep)), float(np.linalg.norm(er))
            if pe <= 2e-5 and oe <= 2e-4:
                return q, pe, oe
            dq = jac.T @ np.linalg.solve(jac @ jac.T + (lam * lam) * eye6, np.concatenate([ep, er]))
            mdq = float(np.max(np.abs(dq)))
            if mdq > 0.45:
                dq *= 0.45 / mdq
            q_c = np.clip(q + dq, lo, hi)
            t_c, jac_c = self._fk_ee_and_jacobian(arm, q_c)
            ep_c, er_c = p_tgt - t_c[:3, 3], _rotvec_from_matrix(r_tgt @ t_c[:3, :3].T)
            cost_c = float(ep_c @ ep_c + 0.1225 * (er_c @ er_c))
            if cost_c < cost:
                if abs(cost - cost_c) < 1e-13 and float(np.max(np.abs(q_c - q))) < 1e-7:
                    q, ep, er = q_c, ep_c, er_c
                    break
                q, t_ee, jac, ep, er, cost = q_c, t_c, jac_c, ep_c, er_c, cost_c
                lam = max(1e-4, lam * 0.6)
            else:
                lam = min(2.0, lam * 3.0)
                if lam >= 1.9:
                    break
        return q, float(np.linalg.norm(ep)), float(np.linalg.norm(er))

    def solve_ik(
        self, arm: str, target_xyz: Sequence[float], target_quat_xyzw: Sequence[float], seed_joints_rad: Sequence[float]
    ) -> dict[str, Any]:
        self._validate_arm(arm)
        p_tgt = np.asarray(target_xyz, dtype=np.float64).reshape(3)
        q_quat = np.asarray(target_quat_xyzw, dtype=np.float64).reshape(4)
        qn = float(np.linalg.norm(q_quat))
        if qn < 1e-9:
            raise ValueError("target_quat_xyzw must be non-zero")
        r_tgt = Rotation.from_quat(q_quat / qn).as_matrix()
        seed = np.asarray(seed_joints_rad, dtype=np.float64).reshape(-1)[: self.dof]
        pos_tol, ori_tol = 1e-3, 2e-2

        q0, pe0, oe0 = self._dls_from_seed(arm, p_tgt, r_tgt, seed)
        if pe0 <= pos_tol and oe0 <= ori_tol and float(np.max(np.abs(q0 - seed))) <= 0.40:
            return {"feasible": True, "joints_rad": [float(v) for v in q0], "pos_error_m": pe0, "ori_error_rad": oe0}

        cands = [(q0, pe0, oe0)] + [self._dls_from_seed(arm, p_tgt, r_tgt, s, max_iters=65) for s in (self._model.retract_q, *self._multi_seeds)]
        feas = [c for c in cands if c[1] <= pos_tol and c[2] <= ori_tol]
        if feas:
            best = min(feas, key=lambda c: float(np.max(np.abs(c[0] - seed)) + 0.25 * np.linalg.norm(c[0] - seed)))
            return {"feasible": True, "joints_rad": [float(v) for v in best[0]], "pos_error_m": best[1], "ori_error_rad": best[2]}
        best_inf = min(cands, key=lambda c: c[1] + 0.2 * c[2])
        return {"feasible": False, "joints_rad": [float(v) for v in best_inf[0]], "pos_error_m": best_inf[1], "ori_error_rad": best_inf[2]}

    def _arm_world_geometry(self, arm: str, q: Sequence[float]) -> tuple[dict[str, np.ndarray], dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]]]:
        frames = self._compute_all_link_matrices(arm, q)
        wsp: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
        for lname, sp in self._model.link_spheres.items():
            tf = frames.get(lname)
            if tf is not None:
                rot, pos = tf[:3, :3], tf[:3, 3]
                wsp[lname] = (sp.centers @ rot.T + pos, sp.radii, rot @ sp.bound_center + pos, sp.bound_radius)
        return frames, wsp

    def _get_link_bvh(self, link_name: str) -> Any | None:
        if _hppfcl is None:
            return None
        cache = self._model.bvh_cache
        if link_name not in cache:
            mp = self._model.link_meshes.get(link_name)
            cache[link_name] = _build_bvh_mesh(mp) if mp is not None else None
        return cache[link_name]

    def _single_arm_self_clearance_detail(self, frames: dict[str, np.ndarray], wsp: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]]) -> tuple[float, tuple[str, str], float]:
        min_d, min_pair = float("inf"), ("none", "none")
        min_sphere_d = float("inf")
        bvh3, bvh5 = self._get_link_bvh("link3"), self._get_link_bvh("link5")
        if "link3" in wsp and "link5" in wsp:
            c3, r3, _, _ = wsp["link3"]
            c5, r5, _, _ = wsp["link5"]
            min_sphere_d = min(min_sphere_d, float(np.min(cdist(c3, c5) - (r3[:, None] + r5[None, :]))))
        if bvh3 is not None and bvh5 is not None and "link3" in frames and "link5" in frames:
            min_d = _bvh_signed_distance(bvh3, frames["link3"], bvh5, frames["link5"])
            min_pair = ("link3", "link5")
        elif "link3" in self._model.convex_hulls and "link5" in self._model.convex_hulls:
            min_d = _convex_signed_distance(self._model.convex_hulls["link3"], frames["link3"], self._model.convex_hulls["link5"], frames["link5"])
            min_pair = ("link3", "link5")
        lnames, ignore = list(wsp.keys()), self._model.self_ignore
        narrow_trigger_m = 0.005
        for i, la in enumerate(lnames):
            ign_a = ignore.get(la, frozenset())
            ca, ra, ba, bra = wsp[la]
            for lb in lnames[i + 1 :]:
                if lb in ign_a or la in ignore.get(lb, frozenset()):
                    continue
                cb, rb, bb, brb = wsp[lb]
                if float(np.linalg.norm(ba - bb)) - (bra + brb) >= min(min_d, min_sphere_d):
                    continue
                d_sp = float(np.min(cdist(ca, cb) - (ra[:, None] + rb[None, :])))
                min_sphere_d = min(min_sphere_d, d_sp)
                d = d_sp
                if d < min_d:
                    if d < narrow_trigger_m and la in frames and lb in frames:
                        ba_bvh, bb_bvh = self._get_link_bvh(la), self._get_link_bvh(lb)
                        if ba_bvh is not None and bb_bvh is not None:
                            d = _bvh_signed_distance(ba_bvh, frames[la], bb_bvh, frames[lb])
                    if d < min_d:
                        min_d, min_pair = d, (la, lb)
        return min_d, min_pair, min_sphere_d

    def _single_arm_self_clearance(self, frames: dict[str, np.ndarray], wsp: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]]) -> tuple[float, tuple[str, str]]:
        min_d, min_pair, _ = self._single_arm_self_clearance_detail(frames, wsp)
        return min_d, min_pair

    def _arm_table_clearance(self, wsp: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]], table_top_z_m: float | None) -> float | None:
        if table_top_z_m is None:
            return None
        tz, t_min = float(table_top_z_m), float("inf")
        for lname, (wc, radii, _, _) in wsp.items():
            if lname not in self._model.table_exempt_links:
                t_min = min(t_min, float(np.min(wc[:, 2] - radii) - tz))
        return t_min if math.isfinite(t_min) else None

    def clearance(self, left_q: Sequence[float], right_q: Sequence[float], *, table_top_z_m: float | None = 0.765) -> dict[str, Any]:
        lf, ls = self._arm_world_geometry("left", left_q)
        rf, rs = self._arm_world_geometry("right", right_q)
        l_self, l_pair, l_sphere = self._single_arm_self_clearance_detail(lf, ls)
        r_self, r_pair, r_sphere = self._single_arm_self_clearance_detail(rf, rs)
        inter_d, inter_pair = float("inf"), ("left.none", "right.none")
        inter_sphere_d = float("inf")
        narrow_trigger_m = 0.015
        for la, (ca, ra, ba, bra) in ls.items():
            for rb_n, (cb, rb, bb, brb) in rs.items():
                if float(np.linalg.norm(ba - bb)) - (bra + brb) >= min(inter_d, inter_sphere_d):
                    continue
                d_sp = float(np.min(cdist(ca, cb) - (ra[:, None] + rb[None, :])))
                inter_sphere_d = min(inter_sphere_d, d_sp)
                d = d_sp
                if d < min(inter_d, narrow_trigger_m) and la in lf and rb_n in rf:
                    ba_bvh, bb_bvh = self._get_link_bvh(la), self._get_link_bvh(rb_n)
                    if ba_bvh is not None and bb_bvh is not None:
                        d = _bvh_signed_distance(ba_bvh, lf[la], bb_bvh, rf[rb_n])
                if d < inter_d:
                    inter_d, inter_pair = d, (f"left.{la}", f"right.{rb_n}")
        lt, rt = self._arm_table_clearance(ls, table_top_z_m), self._arm_table_clearance(rs, table_top_z_m)
        min_tbl = None if (lt is None or rt is None) else min(lt, rt)
        return {
            "left_self_m": float(l_self), "left_pair": l_pair, "left_self_sphere_m": float(l_sphere),
            "right_self_m": float(r_self), "right_pair": r_pair, "right_self_sphere_m": float(r_sphere),
            "inter_arm_m": float(inter_d), "inter_pair": inter_pair, "inter_sphere_m": float(inter_sphere_d),
            "min_table_clearance_m": min_tbl,
        }

    def check_joints_step_clearance(
        self, arm: str, start_q: Sequence[float], target_q: Sequence[float], other_q: Sequence[float], *,
        speed_scale: float = 1.0, elbow_min_m: float = 0.0, inter_arm_min_m: float = 0.005,
        table_top_z_m: float | None = 0.765, finger_q: float | Sequence[float] | None = None,
        other_finger_q: float | Sequence[float] | None = None,
        prior_self_escape_rad: float = 0.0, prior_inter_escape_rad: float = 0.0,
    ) -> dict[str, Any]:
        """Plan joint-space waypoints for one arm against a static other arm with escape handling."""
        qs = np.asarray(start_q, dtype=np.float64).reshape(-1)[: self.dof]
        qt = np.asarray(target_q, dtype=np.float64).reshape(-1)[: self.dof]
        oq = np.asarray(other_q, dtype=np.float64).reshape(-1)[: self.dof]
        step_lim = 0.05 * max(0.05, min(2.0, float(speed_scale)))
        dq = qt - qs
        steps = max(1, int(math.ceil(float(np.max(np.abs(dq))) / step_lim)))
        q_start_packed = self.pack_arm_q(qs, finger_q)
        o_packed = self.pack_arm_q(oq, other_finger_q)
        c0 = self.clearance(q_start_packed, o_packed, table_top_z_m=table_top_z_m) if arm == "left" else self.clearance(o_packed, q_start_packed, table_top_z_m=table_top_z_m)
        min_self = float(c0["left_self_m"] if arm == "left" else c0["right_self_m"])
        s_mono0 = float(c0["left_self_sphere_m"] if arm == "left" else c0["right_self_sphere_m"])
        closest_pair: tuple[str, str] = c0["left_pair"] if arm == "left" else c0["right_pair"]
        min_inter = float(c0["inter_arm_m"])
        i_mono0 = float(c0["inter_sphere_m"])
        closest_inter_pair: tuple[str, str] = tuple(c0["inter_pair"])
        self_guard = _EscapeGuard(elbow_min_m, min_self, qs, start_mono=s_mono0, prior_travel=prior_self_escape_rad)
        inter_guard = _EscapeGuard(inter_arm_min_m, min_inter, qs, start_mono=i_mono0, prior_travel=prior_inter_escape_rad)
        waypoints: list[list[float]] = [qs.tolist()]
        guard_stop: str | None = None
        for s in range(1, steps + 1):
            q_sub = qs + dq * (s / steps)
            q_sub_packed = self.pack_arm_q(q_sub, finger_q)
            c = self.clearance(q_sub_packed, o_packed, table_top_z_m=table_top_z_m) if arm == "left" else self.clearance(o_packed, q_sub_packed, table_top_z_m=table_top_z_m)
            sv = float(c["left_self_m"] if arm == "left" else c["right_self_m"])
            sm = float(c["left_self_sphere_m"] if arm == "left" else c["right_self_sphere_m"])
            sp = c["left_pair"] if arm == "left" else c["right_pair"]
            iv, im, ip = float(c["inter_arm_m"]), float(c["inter_sphere_m"]), tuple(c["inter_pair"])
            if sv < min_self:
                min_self, closest_pair = sv, sp
            if iv < min_inter:
                min_inter, closest_inter_pair = iv, ip
            if not self_guard.check(sv, q_sub, mono_val=sm):
                guard_stop = "self_clearance_guard"
                break
            if not inter_guard.check(iv, q_sub, mono_val=im):
                guard_stop = "inter_arm_guard"
                break
            _, arm_sp = self._arm_world_geometry(arm, q_sub_packed)
            arm_tbl = self._arm_table_clearance(arm_sp, table_top_z_m)
            if arm_tbl is not None and arm_tbl < 0.0:
                guard_stop = "workspace_bounds"
                break
            waypoints.append(q_sub.tolist())
        return {
            "waypoints_q": waypoints,
            "stop_reason": guard_stop or "completed_trajectory",
            "planned_fraction": round(float((len(waypoints) - 1) / steps), 6) if steps > 0 else 1.0,
            "min_self_clearance_m": min_self,
            "closest_link_pair": closest_pair,
            "min_inter_arm_clearance_m": min_inter,
            "closest_inter_arm_pair": closest_inter_pair,
            "escape_travel_self_rad": round(float(self_guard.escape_travel), 6),
            "escape_travel_inter_rad": round(float(inter_guard.escape_travel), 6),
        }

    def _plan_single_target(
        self, arm: str, q_start: np.ndarray, other_q: np.ndarray | None, p_tgt: np.ndarray, q_tgt: np.ndarray,
        *, max_step_rad: float, elbow_min_m: float, inter_arm_min_m: float, table_top_z_m: float | None,
        finger_q: float | Sequence[float] | None = None, other_finger_q: float | Sequence[float] | None = None,
        prior_self_escape_rad: float = 0.0, prior_inter_escape_rad: float = 0.0,
    ) -> dict[str, Any]:
        s_pose = self.fk(arm, q_start)["pose_xyz_xyzw"]
        p0, q0 = np.asarray(s_pose[:3], dtype=np.float64), np.asarray(s_pose[3:], dtype=np.float64)
        q_start_packed = self.pack_arm_q(q_start, finger_q)
        o_packed = self.pack_arm_q(other_q, other_finger_q) if other_q is not None else None
        dist_m = float(np.linalg.norm(p_tgt - p0))
        angle_rad = float(np.linalg.norm((Rotation.from_quat(q_tgt) * Rotation.from_quat(q0).inv()).as_rotvec()))
        if o_packed is not None:
            c0 = self.clearance(q_start_packed, o_packed, table_top_z_m=table_top_z_m) if arm == "left" else self.clearance(o_packed, q_start_packed, table_top_z_m=table_top_z_m)
            min_self = float(c0["left_self_m"] if arm == "left" else c0["right_self_m"])
            s_mono0 = float(c0["left_self_sphere_m"] if arm == "left" else c0["right_self_sphere_m"])
            closest_pair: tuple[str, str] = c0["left_pair"] if arm == "left" else c0["right_pair"]
            min_inter, i_mono0, closest_inter_pair = float(c0["inter_arm_m"]), float(c0["inter_sphere_m"]), tuple(c0["inter_pair"])
            _, arm_sp0 = self._arm_world_geometry(arm, q_start_packed)
            min_table = self._arm_table_clearance(arm_sp0, table_top_z_m)
        else:
            f0, sp0 = self._arm_world_geometry(arm, q_start_packed)
            min_self, closest_pair, s_mono0 = self._single_arm_self_clearance_detail(f0, sp0)
            min_inter, i_mono0, closest_inter_pair = float("inf"), float("inf"), ("left.none", "right.none")
            min_table = self._arm_table_clearance(sp0, table_top_z_m)
        waypoints: list[list[float]] = [[float(v) for v in q_start]]

        if dist_m < 1e-6 and angle_rad < 1e-5:
            return {
                "feasible": True, "planned_fraction": 1.0, "waypoints_q": waypoints, "stop_reason": "completed_trajectory",
                "min_self_clearance_m": min_self, "closest_link_pair": closest_pair,
                "min_inter_arm_clearance_m": (min_inter if math.isfinite(min_inter) else None),
                "closest_inter_arm_pair": closest_inter_pair, "min_table_clearance_m": min_table,
                "target_pose_xyz_xyzw": [*p_tgt.tolist(), *q_tgt.tolist()],
                "escape_travel_self_rad": 0.0 if min_self >= elbow_min_m else float(prior_self_escape_rad),
                "escape_travel_inter_rad": 0.0 if min_inter >= inter_arm_min_m else float(prior_inter_escape_rad),
            }

        hops = max(1, int(math.ceil(max(dist_m / 0.01, angle_rad / 0.06))))
        slerp = Slerp([0.0, 1.0], Rotation.from_quat([q0, q_tgt]))
        q_prev, frac_done, stop_reason = q_start.copy(), 0.0, "completed_trajectory"
        self_guard = _EscapeGuard(elbow_min_m, min_self, q_start, start_mono=s_mono0, prior_travel=prior_self_escape_rad)
        inter_guard = _EscapeGuard(inter_arm_min_m, min_inter, q_start, start_mono=i_mono0, prior_travel=prior_inter_escape_rad) if o_packed is not None else None

        for k in range(1, hops + 1):
            fh = k / hops
            q_sol, pe, oe = self._dls_from_seed(arm, p0 + (p_tgt - p0) * fh, slerp([fh])[0].as_matrix(), q_prev, max_iters=55)
            if pe > 1.5e-3 or oe > 2.5e-2 or float(np.max(np.abs(q_sol - q_prev))) > 0.35:
                stop_reason = "ik_infeasible"
                break
            dq = q_sol - q_prev
            sub_n = max(1, int(math.ceil(float(np.max(np.abs(dq))) / max_step_rad)))
            blocked = False
            for s in range(1, sub_n + 1):
                q_sub = q_prev + dq * (s / sub_n)
                q_sub_packed = self.pack_arm_q(q_sub, finger_q)
                if o_packed is not None:
                    c = self.clearance(q_sub_packed, o_packed, table_top_z_m=table_top_z_m) if arm == "left" else self.clearance(o_packed, q_sub_packed, table_top_z_m=table_top_z_m)
                    sv = float(c["left_self_m"] if arm == "left" else c["right_self_m"])
                    sm = float(c["left_self_sphere_m"] if arm == "left" else c["right_self_sphere_m"])
                    sp = c["left_pair"] if arm == "left" else c["right_pair"]
                    iv, im, ip = float(c["inter_arm_m"]), float(c["inter_sphere_m"]), tuple(c["inter_pair"])
                    _, arm_sp = self._arm_world_geometry(arm, q_sub_packed)
                else:
                    arm_f, arm_sp = self._arm_world_geometry(arm, q_sub_packed)
                    sv, sp, sm = self._single_arm_self_clearance_detail(arm_f, arm_sp)
                    iv, im, ip = float("inf"), float("inf"), ("left.none", "right.none")
                arm_tbl = self._arm_table_clearance(arm_sp, table_top_z_m)
                if sv < min_self:
                    min_self, closest_pair = sv, sp
                if iv < min_inter:
                    min_inter, closest_inter_pair = iv, ip
                if arm_tbl is not None:
                    min_table = arm_tbl if min_table is None else min(min_table, arm_tbl)
                if not self_guard.check(sv, q_sub, mono_val=sm):
                    stop_reason, blocked = "self_clearance_guard", True
                    break
                if inter_guard is not None and not inter_guard.check(iv, q_sub, mono_val=im):
                    stop_reason, blocked = "inter_arm_guard", True
                    break
                if arm_tbl is not None and arm_tbl < 0.0:
                    stop_reason, blocked = "workspace_bounds", True
                    break
                waypoints.append([float(v) for v in q_sub])
                frac_done = ((k - 1) + (s / sub_n)) / hops
            if blocked:
                break
            q_prev = q_sol

        return {
            "feasible": stop_reason == "completed_trajectory" and frac_done >= 1.0 - 1e-6,
            "planned_fraction": round(float(frac_done), 6), "waypoints_q": waypoints, "stop_reason": stop_reason,
            "min_self_clearance_m": float(min_self), "closest_link_pair": closest_pair,
            "min_inter_arm_clearance_m": (float(min_inter) if math.isfinite(min_inter) else None),
            "closest_inter_arm_pair": closest_inter_pair,
            "min_table_clearance_m": None if min_table is None else float(min_table),
            "target_pose_xyz_xyzw": [*p_tgt.tolist(), *q_tgt.tolist()],
            "escape_travel_self_rad": round(float(self_guard.escape_travel), 6),
            "escape_travel_inter_rad": (0.0 if inter_guard is None else round(float(inter_guard.escape_travel), 6)),
        }

    def plan_line(
        self, arm: str, start_q: Sequence[float], other_arm_q: Sequence[float] | None, target_xyz: Sequence[float],
        target_quat_xyzw: Sequence[float], *, current_pose_xyz_xyzw: Sequence[float] | None = None,
        speed_scale: float = 1.0, elbow_min_m: float = 0.0,
        inter_arm_min_m: float = 0.005, table_top_z_m: float | None = 0.765, open_jaws: bool = False,
        finger_q: float | Sequence[float] | None = None, other_finger_q: float | Sequence[float] | None = None,
        prior_self_escape_rad: float = 0.0, prior_inter_escape_rad: float = 0.0,
    ) -> dict[str, Any]:
        self._validate_arm(arm)
        qs = np.asarray(start_q, dtype=np.float64).reshape(-1)[: self.dof]
        oq = np.asarray(other_arm_q, dtype=np.float64).reshape(-1)[: self.dof] if other_arm_q is not None else None
        pt = np.asarray(target_xyz, dtype=np.float64).reshape(3)
        qt = np.asarray(target_quat_xyzw, dtype=np.float64).reshape(4)
        qt = qt / float(np.linalg.norm(qt))
        step_lim = 0.05 * max(0.05, min(2.0, float(speed_scale)))

        pt_fk, qt_fk = pt, qt
        if current_pose_xyz_xyzw is not None:
            cur_arr = np.asarray(current_pose_xyz_xyzw, dtype=np.float64).reshape(7)
            p_cur, q_cur = cur_arr[:3], cur_arr[3:7]
            q_cur = q_cur / float(np.linalg.norm(q_cur))
            fk0 = self.fk(arm, qs)["pose_xyz_xyzw"]
            p_fk0 = np.asarray(fk0[:3], dtype=np.float64)
            q_fk0 = np.asarray(fk0[3:7], dtype=np.float64)
            pt_fk = p_fk0 + (pt - p_cur)
            r_delta = Rotation.from_quat(qt) * Rotation.from_quat(q_cur).inv()
            qt_fk = (r_delta * Rotation.from_quat(q_fk0)).as_quat()

        primary = self._plan_single_target(
            arm, qs, oq, pt_fk, qt_fk, max_step_rad=step_lim, elbow_min_m=elbow_min_m,
            inter_arm_min_m=inter_arm_min_m, table_top_z_m=table_top_z_m,
            finger_q=finger_q, other_finger_q=other_finger_q,
            prior_self_escape_rad=prior_self_escape_rad, prior_inter_escape_rad=prior_inter_escape_rad,
        )
        primary["target_pose_xyz_xyzw"] = [*pt.tolist(), *qt.tolist()]
        primary["jaw_flipped_180"] = False
        if not open_jaws or primary["planned_fraction"] >= 1.0 - 1e-6:
            return primary

        q_flip_out = (Rotation.from_quat(qt) * Rotation.from_rotvec([math.pi, 0.0, 0.0])).as_quat()
        q_flip_fk = (Rotation.from_quat(qt_fk) * Rotation.from_rotvec([math.pi, 0.0, 0.0])).as_quat()
        alt = self._plan_single_target(
            arm, qs, oq, pt_fk, q_flip_fk, max_step_rad=step_lim, elbow_min_m=elbow_min_m,
            inter_arm_min_m=inter_arm_min_m, table_top_z_m=table_top_z_m,
            finger_q=finger_q, other_finger_q=other_finger_q,
            prior_self_escape_rad=prior_self_escape_rad, prior_inter_escape_rad=prior_inter_escape_rad,
        )
        alt["target_pose_xyz_xyzw"] = [*pt.tolist(), *q_flip_out.tolist()]
        alt["jaw_flipped_180"] = True
        return alt if alt["planned_fraction"] > primary["planned_fraction"] + 1e-6 else primary

    def plan_arm_line_only(
        self, arm: str, start_q: Sequence[float], target_xyz: Sequence[float], target_quat_xyzw: Sequence[float], *,
        current_pose_xyz_xyzw: Sequence[float] | None = None, speed_scale: float = 1.0,
        elbow_min_m: float = 0.0, table_top_z_m: float | None = 0.765, open_jaws: bool = False,
        finger_q: float | Sequence[float] | None = None, prior_self_escape_rad: float = 0.0,
    ) -> dict[str, Any]:
        """Plan one arm's Cartesian straight-line trajectory (self + table guards only; inter-arm checked jointly)."""
        return self.plan_line(
            arm, start_q, None, target_xyz, target_quat_xyzw, current_pose_xyz_xyzw=current_pose_xyz_xyzw,
            speed_scale=speed_scale, elbow_min_m=elbow_min_m, inter_arm_min_m=0.0,
            table_top_z_m=table_top_z_m, open_jaws=open_jaws, finger_q=finger_q,
            prior_self_escape_rad=prior_self_escape_rad,
        )

    def plan_arm_joints_only(
        self, arm: str, start_q: Sequence[float], target_joints_rad: Sequence[float], *,
        speed_scale: float = 1.0, elbow_min_m: float = 0.0, table_top_z_m: float | None = 0.765,
        finger_q: float | Sequence[float] | None = None, prior_self_escape_rad: float = 0.0,
    ) -> dict[str, Any]:
        """Plan one arm's joint-space linear trajectory (self + table guards only; inter-arm checked jointly)."""
        self._validate_arm(arm)
        qs = np.asarray(start_q, dtype=np.float64).reshape(-1)[: self.dof]
        qt_raw = np.asarray(target_joints_rad, dtype=np.float64).reshape(self.dof)
        lo, hi = self.joint_limits[:, 0], self.joint_limits[:, 1]
        if np.any(qt_raw < lo - 1e-4) or np.any(qt_raw > hi + 1e-4):
            raise ValueError(f"target_joints_rad exceeds URDF joint limits for {arm}")
        qt = np.clip(qt_raw, lo, hi)
        dq = qt - qs
        step_lim = 0.05 * max(0.05, min(2.0, float(speed_scale)))
        steps = max(1, int(math.ceil(float(np.max(np.abs(dq))) / step_lim)))
        q_start_packed = self.pack_arm_q(qs, finger_q)
        f0, sp0 = self._arm_world_geometry(arm, q_start_packed)
        min_self, closest_pair, s_mono0 = self._single_arm_self_clearance_detail(f0, sp0)
        min_table = self._arm_table_clearance(sp0, table_top_z_m)
        self_guard = _EscapeGuard(elbow_min_m, min_self, qs, start_mono=s_mono0, prior_travel=prior_self_escape_rad)
        waypoints: list[list[float]] = [qs.tolist()]
        stop_reason = "completed_trajectory"
        for s in range(1, steps + 1):
            q_sub = qs + dq * (s / steps)
            q_sub_packed = self.pack_arm_q(q_sub, finger_q)
            arm_f, arm_sp = self._arm_world_geometry(arm, q_sub_packed)
            sv, sp, sm = self._single_arm_self_clearance_detail(arm_f, arm_sp)
            arm_tbl = self._arm_table_clearance(arm_sp, table_top_z_m)
            if sv < min_self:
                min_self, closest_pair = sv, sp
            if arm_tbl is not None:
                min_table = arm_tbl if min_table is None else min(min_table, arm_tbl)
            if not self_guard.check(sv, q_sub, mono_val=sm):
                stop_reason = "self_clearance_guard"
                break
            if arm_tbl is not None and arm_tbl < 0.0:
                stop_reason = "workspace_bounds"
                break
            waypoints.append(q_sub.tolist())
        frac = round(float((len(waypoints) - 1) / steps), 6) if steps > 0 else 1.0
        tgt_pose = self.fk(arm, qt)["pose_xyz_xyzw"]
        return {
            "feasible": stop_reason == "completed_trajectory" and frac >= 1.0 - 1e-6,
            "planned_fraction": frac,
            "waypoints_q": waypoints,
            "stop_reason": stop_reason,
            "min_self_clearance_m": float(min_self),
            "closest_link_pair": closest_pair,
            "min_table_clearance_m": None if min_table is None else float(min_table),
            "target_pose_xyz_xyzw": tgt_pose,
            "jaw_flipped_180": False,
            "escape_travel_self_rad": round(float(self_guard.escape_travel), 6),
        }

    def screen_synchronized_paths(
        self,
        arm_plans: Mapping[str, Mapping[str, Any]],
        current_q_by_arm: Mapping[str, Sequence[float]],
        *,
        finger_q_by_arm: Mapping[str, float | Sequence[float] | None] | None = None,
        inter_arm_min_m: float = 0.005,
        table_top_z_m: float | None = 0.765,
        sync_arrival: bool = False,
        stop_policy: str = "independent_latch",
        prior_inter_escape_rad: float = 0.0,
    ) -> dict[str, Any]:
        """Align multi-arm waypoints onto a shared tick grid and screen time-varying inter-arm clearance."""
        arms = sorted(arm_plans)
        if not arms:
            raise ValueError("arm_plans must contain at least one arm")
        steps_by_arm: dict[str, list[list[float]]] = {}
        start_by_arm: dict[str, list[float]] = {}
        base_stops: dict[str, str] = {}
        base_fracs: dict[str, float] = {}
        for arm in arms:
            wps = list(arm_plans[arm].get("waypoints_q") or [])
            q0 = list(wps[0]) if wps else [float(v) for v in current_q_by_arm[arm][: self.dof]]
            start_by_arm[arm] = q0
            steps_by_arm[arm] = [list(w) for w in wps[1:]] if len(wps) > 1 else []
            base_stops[arm] = str(arm_plans[arm].get("stop_reason") or "completed_trajectory")
            base_fracs[arm] = float(arm_plans[arm].get("planned_fraction") or 0.0)

        # Planning-phase coupled_stop: crop every moving arm down to the minimum planned fraction across arms.
        coupled_plan_stops: dict[str, str] = dict(base_stops)
        coupled_plan_fracs: dict[str, float] = dict(base_fracs)
        any_plan_short = any(base_fracs[a] < 1.0 - 1e-6 or base_stops[a] != "completed_trajectory" for a in arms)
        if stop_policy == "coupled_stop" and any_plan_short:
            min_frac = min(base_fracs[a] for a in arms)
            for arm in arms:
                raw_s = steps_by_arm[arm]
                bf = base_fracs[arm]
                if min_frac <= 1e-6:
                    steps_by_arm[arm] = []
                    if raw_s and base_stops[arm] == "completed_trajectory":
                        coupled_plan_fracs[arm] = 0.0
                        coupled_plan_stops[arm] = "stopped_with_partner"
                    elif bf > 1e-6 and base_stops[arm] == "completed_trajectory":
                        coupled_plan_fracs[arm] = 0.0
                        coupled_plan_stops[arm] = "stopped_with_partner"
                elif bf > min_frac + 1e-6 and raw_s:
                    keep_n = max(0, min(len(raw_s), int(round(len(raw_s) * (min_frac / bf)))))
                    steps_by_arm[arm] = raw_s[:keep_n]
                    coupled_plan_fracs[arm] = round(min_frac, 6)
                    if base_stops[arm] == "completed_trajectory":
                        coupled_plan_stops[arm] = "stopped_with_partner"

        orig_lengths = {arm: len(steps_by_arm[arm]) for arm in arms}
        total_ticks = max(orig_lengths.values(), default=0)
        aligned_steps: dict[str, list[list[float]]] = {}
        for arm in arms:
            s_list = steps_by_arm[arm]
            if not s_list or total_ticks == 0:
                aligned_steps[arm] = []
                continue
            if sync_arrival and len(s_list) < total_ticks:
                full = [start_by_arm[arm], *s_list]
                m = len(s_list)
                res: list[list[float]] = []
                for t in range(1, total_ticks + 1):
                    u = (t / total_ticks) * m
                    lo_i = min(m, int(math.floor(u)))
                    hi_i = min(m, lo_i + 1)
                    alpha = u - lo_i
                    q_a = np.asarray(full[lo_i], dtype=np.float64)
                    q_b = np.asarray(full[hi_i], dtype=np.float64)
                    res.append(((1.0 - alpha) * q_a + alpha * q_b).tolist())
                aligned_steps[arm] = res
            else:
                aligned_steps[arm] = list(s_list)

        f_left = (finger_q_by_arm or {}).get("left")
        f_right = (finger_q_by_arm or {}).get("right")
        ql0 = np.asarray(start_by_arm.get("left", current_q_by_arm["left"][: self.dof]), dtype=np.float64)
        qr0 = np.asarray(start_by_arm.get("right", current_q_by_arm["right"][: self.dof]), dtype=np.float64)
        c0 = self.clearance(self.pack_arm_q(ql0, f_left), self.pack_arm_q(qr0, f_right), table_top_z_m=table_top_z_m)
        min_inter = float(c0["inter_arm_m"])
        exec_min_inter = min_inter
        i_mono0 = float(c0["inter_sphere_m"])
        closest_inter_pair: tuple[str, str] = tuple(c0["inter_pair"])
        inter_guard = _EscapeGuard(inter_arm_min_m, min_inter, np.concatenate([ql0, qr0]), start_mono=i_mono0, prior_travel=prior_inter_escape_rad)

        valid_ticks = total_ticks
        inter_blocked = False
        blocked_inter: float | None = None
        ql_prev, qr_prev = ql0, qr0
        for t in range(total_ticks):
            ql_t = np.asarray(aligned_steps["left"][t] if ("left" in aligned_steps and t < len(aligned_steps["left"])) else (aligned_steps["left"][-1] if aligned_steps.get("left") else ql0), dtype=np.float64)
            qr_t = np.asarray(aligned_steps["right"][t] if ("right" in aligned_steps and t < len(aligned_steps["right"])) else (aligned_steps["right"][-1] if aligned_steps.get("right") else qr0), dtype=np.float64)
            step_dq = max(float(np.max(np.abs(ql_t - ql_prev))), float(np.max(np.abs(qr_t - qr_prev))))
            samples = ((0.5 * (ql_prev + ql_t), 0.5 * (qr_prev + qr_t)), (ql_t, qr_t)) if step_dq > 0.06 else ((ql_t, qr_t),)
            for qla, qra in samples:
                clr = self.clearance(self.pack_arm_q(qla, f_left), self.pack_arm_q(qra, f_right), table_top_z_m=table_top_z_m)
                iv, im, ip = float(clr["inter_arm_m"]), float(clr["inter_sphere_m"]), tuple(clr["inter_pair"])
                if iv < min_inter:
                    min_inter, closest_inter_pair = iv, ip
                if not inter_guard.check(iv, np.concatenate([qla, qra]), mono_val=im):
                    valid_ticks = t
                    inter_blocked = True
                    blocked_inter = iv
                    break
                if iv < exec_min_inter:
                    exec_min_inter = iv
            if inter_blocked:
                break
            ql_prev, qr_prev = ql_t, qr_t

        out_wps: dict[str, list[list[float]]] = {}
        out_stops: dict[str, str] = {}
        out_fracs: dict[str, float] = {}
        for arm in arms:
            arm_steps = aligned_steps[arm][:valid_ticks]
            out_wps[arm] = [start_by_arm[arm], *arm_steps] if arm_steps else [start_by_arm[arm]]
            p_stop = coupled_plan_stops[arm]
            p_frac = coupled_plan_fracs[arm]
            if inter_blocked:
                orig_t = len(aligned_steps[arm])
                kept_t = len(arm_steps)
                out_fracs[arm] = round(p_frac * (kept_t / orig_t), 6) if orig_t > 0 else p_frac
                if kept_t < orig_t:
                    out_stops[arm] = "inter_arm_guard"
                else:
                    out_stops[arm] = p_stop
            else:
                out_fracs[arm] = p_frac
                out_stops[arm] = p_stop

        if inter_blocked:
            overall_stop = "inter_arm_guard"
        else:
            non_ok = [out_stops[a] for a in arms if out_stops[a] not in ("completed_trajectory", "stopped_with_partner")]
            if not non_ok:
                non_ok = [out_stops[a] for a in arms if out_stops[a] != "completed_trajectory"]
            overall_stop = non_ok[0] if non_ok else "completed_trajectory"

        max_kept = max((len(out_wps[a]) - 1 for a in arms), default=0)
        return {
            "feasible": overall_stop == "completed_trajectory" and all(out_fracs[a] >= 1.0 - 1e-6 for a in arms),
            "stop_reason": overall_stop,
            "waypoints_by_arm": out_wps,
            "per_arm_stop_reason": out_stops,
            "per_arm_planned_fraction": out_fracs,
            "min_inter_arm_clearance_m": float(min_inter),
            "executed_min_inter_arm_clearance_m": float(exec_min_inter),
            "blocked_inter_arm_clearance_m": blocked_inter,
            "closest_inter_arm_pair": closest_inter_pair,
            "total_motion_ticks": max_kept,
            "escape_travel_inter_rad": round(float(inter_guard.escape_travel), 6),
        }


def estimate_table_plane_from_depth(
    depth_m: np.ndarray, intrinsic_3x3: Sequence[Sequence[float]], cam2world_4x4: Sequence[Sequence[float]], *, expected_z: float = 0.765
) -> dict[str, Any]:
    """Estimate largest horizontal support plane from metric depth + camera calibration (never called ground truth)."""
    depth = np.asarray(depth_m, dtype=np.float64)[::2, ::2]
    k_mat, t_cw = np.asarray(intrinsic_3x3, dtype=np.float64).reshape(3, 3), np.asarray(cam2world_4x4, dtype=np.float64).reshape(4, 4)
    vv, uu = np.mgrid[0 : depth.shape[0], 0 : depth.shape[1]] * 2
    valid = np.isfinite(depth) & (depth > 0.05) & (depth < 5.0)
    z = depth[valid]
    out: dict[str, Any] = {"kind": "depth_estimate", "table_top_z_m": None, "valid_points": int(z.size), "expected_z_m": float(expected_z)}
    if z.size < 500:
        return {**out, "refused": "too_few_valid_depth_points"}

    pts = np.stack([(uu[valid] - k_mat[0, 2]) / k_mat[0, 0] * z, (vv[valid] - k_mat[1, 2]) / k_mat[1, 1] * z, z], axis=1) @ t_cw[:3, :3].T + t_cw[:3, 3]
    bin_m, search_m, inlier_m = 0.002, 0.10, 0.006
    low = float(np.floor(pts[:, 2].min() / bin_m) * bin_m)
    smooth = np.convolve(np.bincount(((pts[:, 2] - low) / bin_m).astype(np.int64)), np.ones(3), mode="same")
    centres = low + (np.arange(len(smooth)) + 0.5) * bin_m
    smooth = np.where(np.abs(centres - float(expected_z)) <= search_m, smooth, 0.0)
    if float(smooth.max()) <= 0.0:
        return {**out, "refused": "no_surface_near_expected_height"}

    normal, offset = np.array([0.0, 0.0, 1.0]), float(low + (int(smooth.argmax()) + 0.5) * bin_m)
    for _ in range(12):
        prev_n, prev_o = normal.copy(), offset
        near = np.abs(pts @ normal - offset) < inlier_m
        if int(near.sum()) < 200:
            return {**out, "refused": "plane_lost_during_refit"}
        centre = pts[near].mean(axis=0)
        _, _, vt = np.linalg.svd(pts[near] - centre, full_matrices=False)
        normal = vt[2] * (1.0 if vt[2, 2] >= 0.0 else -1.0)
        offset = float(normal @ centre)
        if abs(offset - prev_o) < 2e-5 and float(np.max(np.abs(normal - prev_n))) < 2e-5:
            break

    near = np.abs(pts @ normal - offset) < inlier_m
    fraction, tilt_deg = float(near.mean()), float(np.degrees(np.arccos(np.clip(normal[2], -1.0, 1.0))))
    resid = pts[near] @ normal - offset
    out.update(
        inliers=int(near.sum()), inlier_fraction=round(fraction, 4), tilt_from_vertical_deg=round(tilt_deg, 3),
        spread_m=round(float(1.4826 * np.median(np.abs(resid - np.median(resid)))), 5),
        plane_normal=[round(float(v), 6) for v in normal], plane_centre_m=[round(float(v), 4) for v in pts[near].mean(axis=0)],
    )
    if fraction < 0.05 or tilt_deg > 5.0:
        return {**out, "refused": "inlier_fraction_below_minimum" if fraction < 0.05 else "plane_tilted_from_vertical"}
    out["table_top_z_m"] = round(float(offset / normal[2]), 4)
    return out
