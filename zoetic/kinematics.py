"""M08 standalone robot kinematics, collision clearance, Cartesian line planner, and depth table estimator.

Pure Python + NumPy + SciPy (+ optional hppfcl for exact STL convex-hull signed distance).
Zero ORA, robodojo_generic, or simulator imports.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
from typing import Any, Sequence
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


def _load_stl_vertices(stl_path: Path) -> np.ndarray:
    raw = np.fromfile(stl_path, dtype=np.uint8)
    if raw.size > 84:
        tri_count = int(np.frombuffer(raw[80:84], dtype="<u4")[0])
        if 84 + 50 * tri_count == raw.size:
            dt = np.dtype([("n", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
            verts = np.frombuffer(raw[84:], dtype=dt)["v"].reshape(-1, 3).astype(np.float64)
            return np.unique(np.round(verts, 6), axis=0)
    pts = [[float(x) for x in ln.split()[1:4]] for ln in raw.tobytes().decode("utf-8", "ignore").splitlines() if ln.strip().startswith("vertex ")]
    return np.unique(np.round(np.asarray(pts, dtype=np.float64), 6), axis=0)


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
    return _RobotModelData(
        robot, controlled_link, active, tuple(extra_list), default_fingers,
        retract_q[: len(active)], link_spheres, {k: frozenset(v) for k, v in ignore_raw.items()}, table_exempt, hulls,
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
        finger_override = float(q_raw[self.dof]) if q_raw.size > self.dof else None

        frames: dict[str, np.ndarray] = {"base_link": t_base.copy()}
        for idx, j in enumerate(self._model.active_joints):
            tj = np.eye(4, dtype=np.float64)
            tj[:3, :3] = j.origin_rot @ _rodrigues(j.axis, float(q[idx])) if j.joint_type == "revolute" else j.origin_rot
            tj[:3, 3] = j.origin_xyz if j.joint_type == "revolute" else j.origin_xyz + j.axis * float(q[idx])
            frames[j.child] = frames[j.parent] @ tj

        for j in self._model.extra_joints:
            tj = np.eye(4, dtype=np.float64)
            tj[:3, :3] = j.origin_rot
            fval = (finger_override if finger_override is not None else self._model.default_finger_q.get(j.name, 0.0)) if j.joint_type == "prismatic" else 0.0
            tj[:3, 3] = j.origin_xyz + (j.axis * fval if j.joint_type == "prismatic" else 0.0)
            frames[j.child] = frames[j.parent] @ tj
        return frames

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

    def _single_arm_self_clearance(self, frames: dict[str, np.ndarray], wsp: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]]) -> tuple[float, tuple[str, str]]:
        min_d, min_pair = float("inf"), ("none", "none")
        if "link3" in self._model.convex_hulls and "link5" in self._model.convex_hulls:
            min_d = _convex_signed_distance(self._model.convex_hulls["link3"], frames["link3"], self._model.convex_hulls["link5"], frames["link5"])
            min_pair = ("link3", "link5")
        lnames, ignore = list(wsp.keys()), self._model.self_ignore
        for i, la in enumerate(lnames):
            ign_a = ignore.get(la, frozenset())
            ca, ra, ba, bra = wsp[la]
            for lb in lnames[i + 1 :]:
                if lb in ign_a or la in ignore.get(lb, frozenset()):
                    continue
                cb, rb, bb, brb = wsp[lb]
                if float(np.linalg.norm(ba - bb)) - (bra + brb) >= min_d:
                    continue
                d = float(np.min(cdist(ca, cb) - (ra[:, None] + rb[None, :])))
                if d < min_d:
                    min_d, min_pair = d, (la, lb)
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
        l_self, l_pair = self._single_arm_self_clearance(lf, ls)
        r_self, r_pair = self._single_arm_self_clearance(rf, rs)
        inter_d, inter_pair = float("inf"), ("left.none", "right.none")
        for la, (ca, ra, ba, bra) in ls.items():
            for rb_n, (cb, rb, bb, brb) in rs.items():
                if float(np.linalg.norm(ba - bb)) - (bra + brb) >= inter_d:
                    continue
                d = float(np.min(cdist(ca, cb) - (ra[:, None] + rb[None, :])))
                if d < inter_d:
                    inter_d, inter_pair = d, (f"left.{la}", f"right.{rb_n}")
        lt, rt = self._arm_table_clearance(ls, table_top_z_m), self._arm_table_clearance(rs, table_top_z_m)
        min_tbl = None if (lt is None or rt is None) else min(lt, rt)
        return {
            "left_self_m": float(l_self), "left_pair": l_pair,
            "right_self_m": float(r_self), "right_pair": r_pair,
            "inter_arm_m": float(inter_d), "inter_pair": inter_pair,
            "min_table_clearance_m": min_tbl,
        }

    def _plan_single_target(
        self, arm: str, q_start: np.ndarray, other_q: np.ndarray, p_tgt: np.ndarray, q_tgt: np.ndarray,
        *, max_step_rad: float, elbow_min_m: float, inter_arm_min_m: float, table_top_z_m: float | None,
    ) -> dict[str, Any]:
        s_pose = self.fk(arm, q_start)["pose_xyz_xyzw"]
        p0, q0 = np.asarray(s_pose[:3], dtype=np.float64), np.asarray(s_pose[3:], dtype=np.float64)
        dist_m = float(np.linalg.norm(p_tgt - p0))
        angle_rad = float(np.linalg.norm((Rotation.from_quat(q_tgt) * Rotation.from_quat(q0).inv()).as_rotvec()))
        c0 = self.clearance(q_start, other_q, table_top_z_m=table_top_z_m) if arm == "left" else self.clearance(other_q, q_start, table_top_z_m=table_top_z_m)
        min_self = float(c0["left_self_m"] if arm == "left" else c0["right_self_m"])
        closest_pair: tuple[str, str] = c0["left_pair"] if arm == "left" else c0["right_pair"]
        min_inter, min_table = float(c0["inter_arm_m"]), c0["min_table_clearance_m"]
        waypoints: list[list[float]] = [[float(v) for v in q_start]]

        if dist_m < 1e-6 and angle_rad < 1e-5:
            return {
                "feasible": True, "planned_fraction": 1.0, "waypoints_q": waypoints, "stop_reason": "completed_trajectory",
                "min_self_clearance_m": min_self, "closest_link_pair": closest_pair,
                "min_inter_arm_clearance_m": min_inter, "min_table_clearance_m": min_table,
                "target_pose_xyz_xyzw": [*p_tgt.tolist(), *q_tgt.tolist()],
            }

        hops = max(1, int(math.ceil(max(dist_m / 0.01, angle_rad / 0.06))))
        slerp = Slerp([0.0, 1.0], Rotation.from_quat([q0, q_tgt]))
        q_prev, frac_done, stop_reason = q_start.copy(), 0.0, "completed_trajectory"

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
                c = self.clearance(q_sub, other_q, table_top_z_m=table_top_z_m) if arm == "left" else self.clearance(other_q, q_sub, table_top_z_m=table_top_z_m)
                sv, sp, iv = float(c["left_self_m"] if arm == "left" else c["right_self_m"]), c["left_pair"] if arm == "left" else c["right_pair"], float(c["inter_arm_m"])
                _, arm_sp = self._arm_world_geometry(arm, q_sub)
                arm_tbl = self._arm_table_clearance(arm_sp, table_top_z_m)
                if sv < min_self:
                    min_self, closest_pair = sv, sp
                min_inter = min(min_inter, iv)
                if arm_tbl is not None:
                    min_table = arm_tbl if min_table is None else min(min_table, arm_tbl)
                if sv < elbow_min_m:
                    stop_reason, blocked = "self_clearance_guard", True
                    break
                if iv < inter_arm_min_m:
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
            "min_inter_arm_clearance_m": float(min_inter),
            "min_table_clearance_m": None if min_table is None else float(min_table),
            "target_pose_xyz_xyzw": [*p_tgt.tolist(), *q_tgt.tolist()],
        }

    def plan_line(
        self, arm: str, start_q: Sequence[float], other_arm_q: Sequence[float], target_xyz: Sequence[float],
        target_quat_xyzw: Sequence[float], *, current_pose_xyz_xyzw: Sequence[float] | None = None,
        speed_scale: float = 1.0, elbow_min_m: float = 0.0003,
        inter_arm_min_m: float = 0.005, table_top_z_m: float | None = 0.765, open_jaws: bool = False,
    ) -> dict[str, Any]:
        self._validate_arm(arm)
        qs = np.asarray(start_q, dtype=np.float64).reshape(-1)[: self.dof]
        oq = np.asarray(other_arm_q, dtype=np.float64).reshape(-1)[: self.dof]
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

        primary = self._plan_single_target(arm, qs, oq, pt_fk, qt_fk, max_step_rad=step_lim, elbow_min_m=elbow_min_m, inter_arm_min_m=inter_arm_min_m, table_top_z_m=table_top_z_m)
        primary["target_pose_xyz_xyzw"] = [*pt.tolist(), *qt.tolist()]
        primary["jaw_flipped_180"] = False
        if not open_jaws or primary["planned_fraction"] >= 1.0 - 1e-6:
            return primary

        q_flip_out = (Rotation.from_quat(qt) * Rotation.from_rotvec([math.pi, 0.0, 0.0])).as_quat()
        q_flip_fk = (Rotation.from_quat(qt_fk) * Rotation.from_rotvec([math.pi, 0.0, 0.0])).as_quat()
        alt = self._plan_single_target(arm, qs, oq, pt_fk, q_flip_fk, max_step_rad=step_lim, elbow_min_m=elbow_min_m, inter_arm_min_m=inter_arm_min_m, table_top_z_m=table_top_z_m)
        alt["target_pose_xyz_xyzw"] = [*pt.tolist(), *q_flip_out.tolist()]
        alt["jaw_flipped_180"] = True
        return alt if alt["planned_fraction"] > primary["planned_fraction"] + 1e-6 else primary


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
