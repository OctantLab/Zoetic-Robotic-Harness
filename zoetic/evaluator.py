"""Unified host-private four-way offline evaluator (M11) for Zoetic v2."""
from __future__ import annotations

from copy import deepcopy
from itertools import combinations
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from .protocol import EvalReadout
from .task_physics import PUSH_T_TASKS, TASK_OBJECTS, conjunction, task_evidence

_STATIC_FIXTURE_NAMES = frozenset({"camera_stand", "table", "wall", "room", "ground", "background"})
_SELF_CHECK_BOOL_KEYS = ("claimed_success", "task_completed")

HOME_FUNCS = frozenset({"all_robot_back_to_origin", "is_robot_back_to_origin"})
STATEFUL_FUNCS = frozenset({
    "update_object_state",
    "is_joint_position_change",
    "is_joint_position_ratio_change_from_above_to_below",
})
PENETRATION_LIMIT_MM = 0.5
POST_OPEN_DRIFT_LIMIT_MM = 2.0
OPEN_GRIPPER_THRESHOLD = 0.8
TAIL_PHYSICS_STEPS = 500


def format_check_label(check: Any) -> str:
    """Format one condition or nested check tree concisely."""
    if isinstance(check, tuple):
        if len(check) == 2 and isinstance(check[1], Mapping):
            args = ", ".join(f"{k}={v}" for k, v in sorted(check[1].items()) if k != "env_idx")
            return f"{check[0]}({args})"[:240]
        return " ".join(str(x) for x in check)[:240]
    if isinstance(check, list):
        return "[" + ", ".join(format_check_label(x) for x in check[:6]) + ("]" if len(check) <= 6 else ", ...]")
    return str(check)[:240]


def _is_home_check(check: Any) -> bool:
    return isinstance(check, tuple) and bool(check) and str(check[0]) in HOME_FUNCS


def _is_stateful_check(check: Any) -> bool:
    if not (isinstance(check, tuple) and bool(check)):
        return False
    if str(check[0]) in STATEFUL_FUNCS:
        return True
    args = check[1] if len(check) > 1 and isinstance(check[1], Mapping) else None
    return bool(args and args.get("update") is True)


def _strip_home_with_paths(check: Any, path: tuple[int, ...] = (), *, either: bool = True) -> tuple[Any, bool, bool]:
    """Strip `HOME_FUNCS` while preserving original leaf `sub_path` coordinates as `(leaf, path)` pairs."""
    if isinstance(check, tuple):
        return (None, True, False) if _is_home_check(check) else ((check, path), False, False)
    if not isinstance(check, list):
        return (check, path), False, False
    kept: list[Any] = []
    found = or_side = False
    for idx, member in enumerate(check):
        if _is_home_check(member):
            found = True
            or_side = or_side or either
            continue
        inner, had, inner_side = _strip_home_with_paths(member, (*path, idx), either=not either)
        found = found or had
        or_side = or_side or inner_side
        if inner is not None and inner != []:
            kept.append(inner)
        elif had and either:
            or_side = True
    return kept, found, or_side


def _applied_limit(env: Any) -> int | None:
    try:
        return int(env.step_lim)
    except Exception:
        return None


def _within_original_limit(
    limit: int | None, steps_at_end: int, at_limit: Mapping[str, Any] | None,
    success_at_end: bool, applied: int | None,
) -> tuple[bool | None, str]:
    if not limit:
        return None, "original tick limit is not known"
    if at_limit is None or steps_at_end <= int(limit):
        if success_at_end:
            return True, "completed within original tick limit"
        if applied is not None and applied < int(limit) and steps_at_end >= applied:
            return None, "applied tick budget smaller than original limit without success"
        return False, "did not succeed within original tick limit"
    if "error" in at_limit:
        return None, f"snapshot error at original limit: {at_limit['error']}"
    if at_limit.get("environment_marked_failed"):
        return False, "environment marked failed at original limit"
    if at_limit.get("sequential_groups_left") or at_limit.get("triggered_groups_left"):
        return False, "condition groups remained unmet at original limit"
    counters = (at_limit.get("counters_required_and_counted") or []) + (at_limit.get("triggered_counters_required_and_counted") or [])
    if any(req != cnt for req, cnt in counters):
        return False, "counter did not match target at original limit"
    if at_limit.get("end_only_groups_left"):
        return None, "all step groups and counters met at original limit, but end-only groups exist"
    return True, "all groups and counters met at original tick limit with no end-only groups"


# ---------------------------------------------------------------------------
# hppfcl visible-mesh penetration verification + 500-step ring buffer check
# ---------------------------------------------------------------------------

def _ray_parity_inside(pt: np.ndarray, verts: np.ndarray, faces: np.ndarray) -> bool:
    v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    for ax in (2, 0):
        u, v = (ax + 1) % 3, (ax + 2) % 3
        a0, b0, c0 = v0[:, [u, v]] - pt[[u, v]], v1[:, [u, v]] - pt[[u, v]], v2[:, [u, v]] - pt[[u, v]]
        e0 = a0[:, 0] * b0[:, 1] - a0[:, 1] * b0[:, 0]
        e1 = b0[:, 0] * c0[:, 1] - b0[:, 1] * c0[:, 0]
        e2 = c0[:, 0] * a0[:, 1] - c0[:, 1] * a0[:, 0]
        mask = ((e0 > 1e-12) & (e1 > 1e-12) & (e2 > 1e-12)) | ((e0 < -1e-12) & (e1 < -1e-12) & (e2 < -1e-12))
        if np.any(mask):
            denom = e0[mask] + e1[mask] + e2[mask]
            hits = (e1[mask] * v0[mask, ax] + e2[mask] * v1[mask, ax] + e0[mask] * v2[mask, ax]) / denom
            if int(np.sum(hits > pt[ax] + 1e-7)) % 2 == 1:
                return True
    return False


def _transverse_tri(a: np.ndarray, b: np.ndarray, eps_mm: float = 1e-4) -> bool:
    normals = np.array([np.cross(t[1] - t[0], t[2] - t[0]) for t in (a, b)])
    norms = np.linalg.norm(normals, axis=1)
    if norms.min() < 1e-12:
        return False
    normals /= norms[:, None]
    axis = np.cross(normals[0], normals[1])
    alen = float(np.linalg.norm(axis))
    if alen < 1e-9:
        return False
    axis /= alen
    intervals = []
    for tri, other, n in ((a, b, normals[1]), (b, a, normals[0])):
        s = (tri - other[0]) @ n
        if s.min() >= -eps_mm or s.max() <= eps_mm:
            return False
        pts = [float(tri[i] @ axis) for i in range(3) if abs(s[i]) < 1e-10]
        for i in range(3):
            j = (i + 1) % 3
            if s[i] * s[j] < 0.0:
                pts.append(float((tri[i] + (s[i] / (s[i] - s[j])) * (tri[j] - tri[i])) @ axis))
        if len(pts) < 2:
            return False
        intervals.append((min(pts), max(pts)))
    return min(intervals[0][1], intervals[1][1]) - max(intervals[0][0], intervals[1][0]) > eps_mm


def _build_fcl_geom(verts_mm: np.ndarray, faces: np.ndarray) -> dict[str, Any]:
    import hppfcl

    bvh = hppfcl.BVHModelOBBRSS()
    bvh.beginModel(len(faces), len(verts_mm))
    bvh.addVertices(verts_mm)
    bvh.addTriangles(faces)
    bvh.endModel()
    # A volume ratio alone can erase functional slots. Only replace a closed
    # convex surface whose local adjacent faces also pass the convexity test.
    import trimesh
    surface = trimesh.Trimesh(vertices=verts_mm, faces=faces, process=True)
    convex = None
    if surface.is_volume and surface.is_convex and len(surface.split(only_watertight=False)) == 1:
        bvh.buildConvexHull(True, "Qt")
        hull = bvh.convex
        if np.isclose(float(hull.computeVolume()), surface.volume, rtol=1e-10, atol=1e-12):
            convex = hull
    return {"verts_mm": verts_mm, "faces": faces, "bvh": bvh, "convex": convex,
            "closed": bool(surface.is_watertight or trimesh.Trimesh(verts_mm,faces,process=False).is_watertight)}


def _pair_penetration_mm(ga: Mapping[str, Any], tfa: tuple[np.ndarray, np.ndarray], gb: Mapping[str, Any], tfb: tuple[np.ndarray, np.ndarray]) -> float:
    import hppfcl

    ra, pa = tfa
    rb, pb = tfb
    va, vb = ga["verts_mm"] @ ra.T + pa, gb["verts_mm"] @ rb.T + pb
    widths = np.minimum(va.max(0), vb.max(0)) - np.maximum(va.min(0), vb.min(0))
    if widths.min() < -0.001:
        return 0.0

    ta_fcl = hppfcl.Transform3f(np.asarray(ra, dtype=np.float64), np.asarray(pa, dtype=np.float64))
    tb_fcl = hppfcl.Transform3f(np.asarray(rb, dtype=np.float64), np.asarray(pb, dtype=np.float64))

    if ga["convex"] is not None and gb["convex"] is not None:
        # Guard against Coal/hppfcl 2.4.4 degenerate parallel-face EPA returning DBL_MAX.
        for eps in (0.0, 1e-7):
            r_use = rb if eps == 0.0 else (Rotation.from_rotvec(np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0) * eps).as_matrix() @ rb)
            cres = hppfcl.CollisionResult()
            creq = hppfcl.CollisionRequest(); creq.enable_contact = True
            if hppfcl.collide(hppfcl.CollisionObject(ga["convex"], ta_fcl), hppfcl.CollisionObject(gb["convex"], hppfcl.Transform3f(r_use, np.asarray(pb, dtype=np.float64))), creq, cres) == 0:
                return 0.0
            depths = [float(c.penetration_depth) for c in cres.getContacts() if np.isfinite(c.penetration_depth)]
            if depths and max(depths) < 1e5:
                return max(0.0, max(depths))
        return float("nan")

    oa_bvh, ob_bvh = hppfcl.CollisionObject(ga["bvh"], ta_fcl), hppfcl.CollisionObject(gb["bvh"], tb_fcl)
    creq = hppfcl.CollisionRequest(); creq.enable_contact = True; creq.num_max_contacts = 64
    cres = hppfcl.CollisionResult()
    ncol = hppfcl.collide(oa_bvh, ob_bvh, creq, cres)
    dreq = hppfcl.DistanceRequest()
    if ncol == 0:
        a_in_b = bool((va.min(0) >= vb.min(0) - 1e-6).all() and (va.max(0) <= vb.max(0) + 1e-6).all())
        b_in_a = bool((vb.min(0) >= va.min(0) - 1e-6).all() and (vb.max(0) <= va.max(0) + 1e-6).all())
        if a_in_b and gb["closed"] and len(va):
            for pt in va[::max(1, len(va) // 8)]:
                if _ray_parity_inside(pt, vb, gb["faces"]):
                    return max(0.0, float(hppfcl.distance(hppfcl.CollisionObject(hppfcl.Sphere(1e-6), hppfcl.Transform3f(np.eye(3), pt)), ob_bvh, dreq, hppfcl.DistanceResult())))
        if b_in_a and ga["closed"] and len(vb):
            for pt in vb[::max(1, len(vb) // 8)]:
                if _ray_parity_inside(pt, va, ga["faces"]):
                    return max(0.0, float(hppfcl.distance(hppfcl.CollisionObject(hppfcl.Sphere(1e-6), hppfcl.Transform3f(np.eye(3), pt)), oa_bvh, dreq, hppfcl.DistanceResult())))
        return 0.0

    contacts = cres.getContacts()
    max_depth = 0.0
    cand_a = np.unique([int(vi) for c in contacts if c.b1 >= 0 for vi in ga["faces"][c.b1]])
    cand_b = np.unique([int(vi) for c in contacts if c.b2 >= 0 for vi in gb["faces"][c.b2]])
    for pts, ov, of, obvh in ((va[cand_a] if len(cand_a) else (), vb, gb["faces"], ob_bvh), (vb[cand_b] if len(cand_b) else (), va, ga["faces"], oa_bvh)):
        for pt in pts:
            if (gb["closed"] if obvh is ob_bvh else ga["closed"]) and _ray_parity_inside(pt, ov, of):
                max_depth = max(max_depth, float(hppfcl.distance(hppfcl.CollisionObject(hppfcl.Sphere(1e-6), hppfcl.Transform3f(np.eye(3), pt)), obvh, dreq, hppfcl.DistanceResult())))
    if max_depth == 0.0 and any(c.b1 >= 0 and c.b2 >= 0 and _transverse_tri(va[ga["faces"]][c.b1], vb[gb["faces"]][c.b2]) for c in contacts):
        # Intersecting triangles establish a crossing but do not quantify its depth.
        return float("nan")
    return max(0.0, max_depth)


def _is_decal_mesh(name: str, item: Mapping[str, Any]) -> bool:
    cat = str(item.get("category") or "").lower()
    if cat == "t_cushion":
        return True
    if name == "target_t":
        ptype = str(item.get("physics_type") or "").lower()
        if ptype == "geometry":
            return True
        scale = float(item.get("scale_to_mm", 1000.0))
        verts = np.asarray(item["vertices"], dtype=np.float64).reshape(-1, 3) * scale
        if len(verts) and float(np.ptp(verts[:, 2])) <= 0.5:
            return True
    return False


def _is_static_mesh(name: str, item: Mapping[str, Any]) -> bool:
    ptype = str(item.get("physics_type") or "").lower()
    if ptype in ("rigid", "dynamic", "articulation"):
        return False
    if ptype in ("geometry", "static", "fixture"):
        return True
    cat = str(item.get("category") or "").lower()
    return name.lower() in _STATIC_FIXTURE_NAMES or cat in _STATIC_FIXTURE_NAMES


def _extract_claimed_success(model_final_self_check: Mapping[str, Any] | None) -> bool | None:
    if not isinstance(model_final_self_check, Mapping):
        return None
    for key in _SELF_CHECK_BOOL_KEYS:
        if isinstance(model_final_self_check.get(key), bool):
            return model_final_self_check[key]
    nested = model_final_self_check.get("self_check")
    if isinstance(nested, Mapping):
        for key in _SELF_CHECK_BOOL_KEYS:
            if isinstance(nested.get(key), bool):
                return nested[key]
    return None


def check_mesh_penetration(meshes_with_poses: Mapping[str, Mapping[str, Any]], *, threshold_mm: float = PENETRATION_LIMIT_MM) -> dict[str, Any]:
    """Run final-state hppfcl pairwise penetration check across visible solid meshes (skipping static-vs-static pairs)."""
    if len(meshes_with_poses) < 2:
        return {"available": False, "passed": None, "max_penetration_mm": None, "penetrating_pairs": []}
    solid_items = {k: v for k, v in meshes_with_poses.items() if not _is_decal_mesh(k, v)}
    candidate_pairs = [
        (a, b) for a, b in combinations(sorted(solid_items), 2)
        if not (_is_static_mesh(a, solid_items[a]) and _is_static_mesh(b, solid_items[b]))
    ]
    has_movable = any(not _is_static_mesh(k, v) for k, v in solid_items.items())
    if not candidate_pairs:
        if has_movable and len(solid_items) == 1:
            return {
                "available": True, "passed": True, "max_penetration_mm": 0.0, "penetrating_pairs": [],
                "geometry": {next(iter(solid_items)): "single_solid_actor"}, "pairs": [],
                "threshold_mm": threshold_mm, "scope": "single solid movable object with non-colliding target decal",
            }
        return {"available": False, "passed": None, "max_penetration_mm": None, "penetrating_pairs": []}

    active_names = sorted({n for pair in candidate_pairs for n in pair})
    geoms: dict[str, dict[str, Any]] = {}
    tfs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in active_names:
        item = solid_items[name]
        scale = float(item.get("scale_to_mm", 1000.0))
        verts = np.asarray(item["vertices"], dtype=np.float64).reshape(-1, 3) * scale
        faces = np.asarray(item["faces"], dtype=np.int64).reshape(-1, 3)
        pos_mm = np.asarray(item.get("position_m", (0.0, 0.0, 0.0)), dtype=np.float64).reshape(3) * 1000.0
        q_wxyz = np.asarray(item.get("orientation_wxyz", (1.0, 0.0, 0.0, 0.0)), dtype=np.float64).reshape(4)
        geoms[name] = _build_fcl_geom(verts, faces)
        tfs[name] = (Rotation.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]]).as_matrix(), pos_mm)

    import hppfcl
    pairs = []
    unknown = False
    max_mm = 0.0
    bad_pairs: list[tuple[str, str, float]] = []
    for a, b in candidate_pairs:
        depth = _pair_penetration_mm(geoms[a], tfs[a], geoms[b], tfs[b])
        dist = hppfcl.distance(
            hppfcl.CollisionObject(geoms[a]["bvh"], hppfcl.Transform3f(*tfs[a])),
            hppfcl.CollisionObject(geoms[b]["bvh"], hppfcl.Transform3f(*tfs[b])),
            hppfcl.DistanceRequest(), hppfcl.DistanceResult())
        pairs.append({"objects": [a, b], "triangle_surface_distance_mm": max(0., float(dist)),
                      "penetration_estimate_mm": float(depth) if np.isfinite(depth) else None})
        if not np.isfinite(depth):
            unknown = True
            continue
        max_mm = max(max_mm, depth)
        if depth > threshold_mm:
            bad_pairs.append((a, b, depth))
    return {"available": True, "passed": False if bad_pairs else (None if unknown else True),
            "max_penetration_mm": None if unknown else float(max_mm), "penetrating_pairs": bad_pairs,
            "geometry": {name: "verified_convex_hull" if g["convex"] is not None else "visible_triangles"
                         for name, g in geoms.items()}, "pairs": pairs, "threshold_mm": threshold_mm,
            "scope": "terminal sampled poses; static-vs-static pairs skipped; concave depth is a sampled vertex-to-surface estimate"}


def check_ring_buffer_stability(
    rows: np.ndarray | None, columns: Sequence[str] | None, *,
    max_drift_mm: float = POST_OPEN_DRIFT_LIMIT_MM, tail_steps: int = TAIL_PHYSICS_STEPS,
) -> dict[str, Any]:
    """Legacy XYZ-only records have neither target release nor designated support identity."""
    return {"available": False, "passed": None, "open_gripper_support_ratio": None,
            "findings": ["task_scoped_release_and_support_required"]}


def collect_scene_visible_meshes(env: Any, *, missing: dict[str, str] | None = None) -> dict[str, dict[str, Any]]:
    """Read visible shapes from USD, resolving independently moving bodies from live PhysX."""
    import omni.usd
    from pxr import Usd, UsdGeom, UsdPhysics

    stage, lm = omni.usd.get_context().get_stage(), env.scene_manager.layout_manager
    records = {row.get("label"): row for grp in lm.object_records_by_type.values() for row in grp.layout_records_by_env[0] if row.get("label")}
    xc, unit_to_m = UsdGeom.XformCache(), float(UsdGeom.GetStageMetersPerUnit(stage))
    out: dict[str, dict[str, Any]] = {}
    def collect(lbl, rec):
        prim_path = rec.get("prim_path")
        root = stage.GetPrimAtPath(str(prim_path)) if prim_path else None
        if not root or not root.IsValid():
            raise ValueError(f"missing USD root for {lbl}")
        instance = lm.get_instance_name(0, lbl)
        articulation = lm.instance_type_by_env[0].get(instance) == "articulation"
        live_links = {}
        if articulation:
            obj = lm.get_scene_object(0, instance)
            view = getattr(getattr(obj, "_articulation_view", None), "_physics_view", None)
            if view is None:
                raise ValueError(f"live articulation link poses unavailable for {lbl}")
            poses = view.get_link_transforms()
            poses = np.asarray(poses.detach().cpu() if hasattr(poses, "detach") else poses)[0]
            live_links = dict(zip(map(str, view.link_paths[0]), poses, strict=True))
            if not live_links:
                raise ValueError(f"empty live articulation link poses for {lbl}")
        elif not root.HasAPI(UsdPhysics.RigidBodyAPI):
            nested = []
            it = iter(Usd.PrimRange(root))
            for x in it:
                if x != root and x.HasAPI(UsdPhysics.RigidBodyAPI):
                    nested.append(x)
                    it.PruneChildren()
            if nested:
                from isaacsim.core.simulation_manager import SimulationManager
                simulation = SimulationManager.get_physics_sim_view()
                for body in nested:
                    path = str(body.GetPath())
                    view = simulation.create_rigid_body_view(path)
                    if view is None or view.count != 1 or str(view.prim_paths[0]) != path:
                        raise ValueError(f"no unique live rigid body for {path}")
                    poses = view.get_transforms()
                    live_links[path] = np.asarray(poses.detach().cpu() if hasattr(poses, "detach") else poses)[0]
        if live_links:
            origin = lm.scene_manager.env_origins[0]
            origin = np.asarray(origin.detach().cpu() if hasattr(origin, "detach") else origin)
        rmat = np.asarray(xc.GetLocalToWorldTransform(root))
        rax = rmat[:3, :3] / np.maximum(np.linalg.norm(rmat[:3, :3], axis=1)[:, None], 1e-12)
        verts_all: list[np.ndarray] = []
        faces_all: list[np.ndarray] = []
        v_off = 0
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).ComputeVisibility() == "invisible" or UsdGeom.Imageable(prim).ComputePurpose() not in ("default", "render"):
                continue
            pts, counts, indices = UsdGeom.Mesh(prim).GetPointsAttr().Get(), UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get(), UsdGeom.Mesh(prim).GetFaceVertexIndicesAttr().Get()
            if pts is None or not counts:
                continue
            mat = np.asarray(xc.GetLocalToWorldTransform(prim))
            authored_points = np.asarray(pts, dtype=float) @ mat[:3, :3] + mat[3, :3]
            if live_links:
                ancestor = prim
                while ancestor and str(ancestor.GetPath()) not in live_links and ancestor != root:
                    ancestor = ancestor.GetParent()
                link_path = str(ancestor.GetPath())
                if link_path not in live_links:
                    raise ValueError(f"mesh has no measured articulation link: {prim.GetPath()}")
                link = live_links[link_path]
                if not np.isfinite(link).all() or abs(np.linalg.norm(link[3:])-1.) > 1e-3:
                    raise ValueError(f"invalid link pose: {link_path}")
                frame = np.asarray(xc.GetLocalToWorldTransform(ancestor))
                axes = frame[:3,:3] / np.linalg.norm(frame[:3,:3], axis=1)[:,None]
                link_points = ((authored_points - frame[3,:3]) @ axes.T) * unit_to_m
                local_m = Rotation.from_quat(link[3:]).apply(link_points) + link[:3] - origin
            else:
                local_m = ((authored_points - rmat[3,:3]) @ rax.T) * unit_to_m
            k, tris = 0, []
            for n in counts:
                poly = indices[k : k + int(n)]; k += int(n)
                tris.extend((poly[0] + v_off, poly[i] + v_off, poly[i + 1] + v_off) for i in range(1, int(n) - 1))
            if tris:
                verts_all.append(local_m); faces_all.append(np.asarray(tris, dtype=np.int64)); v_off += len(local_m)
        if not verts_all:
            raise ValueError(f"no visible triangles for {lbl}")
        pos, quat = lm.get_instance_pose(0, label=lbl)
        p = np.asarray(pos.detach().cpu().numpy() if hasattr(pos, "detach") else pos, dtype=np.float64).reshape(-1)[:3]
        q = np.asarray(quat.detach().cpu().numpy() if hasattr(quat, "detach") else quat, dtype=np.float64).reshape(-1)[:4]
        vertices = np.concatenate(verts_all)
        if live_links:
            # Re-express the measured world mesh in the label root frame.
            vertices = Rotation.from_quat(q[[1,2,3,0]]).inv().apply(vertices - p)
        return {
            "vertices": vertices,
            "faces": np.concatenate(faces_all),
            "position_m": p,
            "orientation_wxyz": q,
            "physics_type": str((rec.get("physics") or {}).get("type") or "").lower(),
            "category": rec.get("category"),
        }

    for lbl, rec in records.items():
        try:
            out[lbl] = collect(lbl, rec)
        except (AttributeError, TypeError, ValueError, IndexError, KeyError, RuntimeError) as exc:
            if missing is not None:
                missing[lbl] = repr(exc)
    return out


# ---------------------------------------------------------------------------
# FourWayEvaluator
# ---------------------------------------------------------------------------

class FourWayEvaluator:
    """Host-private unified 4-way evaluator attaching cleanly to RoboDojo RewardManager."""

    def __init__(
        self, env: Any, *, original_tick_limit: int | None = None,
        ring_tail_fn: Callable[[], tuple[np.ndarray | None, Sequence[str] | None]] | None = None,
        mesh_provider: Callable[[], Mapping[str, Mapping[str, Any]]] | None = None,
    ) -> None:
        self.env, self.reward = env, getattr(env, "reward_manager", None)
        self.original_tick_limit = original_tick_limit if original_tick_limit is not None else _applied_limit(env)
        self.ring_tail_fn, self.mesh_provider = ring_tail_fn, mesh_provider
        self.steps = self.blocked_online_reads = self._seq_popped = self._final_popped = self._trig_next_id = self._direct_idx = 0
        self.first_met_tick: int | None = None
        self.at_original_limit: dict[str, Any] | None = None
        self.score_defined: bool | None = None
        self.groups_at_start: int | None = None
        self.closed = False
        # Keyed by (section, group_idx, item_idx, sub_path, label) -- eliminates id(check) collisions under rm.repeat().
        self.seen: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._trig_entries: list[tuple[int, int, int]] = []  # (tid, id(when), id(then))
        self._cursor: list[tuple[str, int, int, Any]] = []
        self._frame_stack: list[tuple[str, int, int, tuple[int, ...], list[int], bool]] = []
        self.plain_call: Callable[..., Any] | None = None
        if self.reward is not None:
            self._attach(self.reward)

    def _snapshot_at_limit(self) -> dict[str, Any]:
        r = self.reward
        return {
            "private_steps": self.steps,
            "sequential_groups_left": len(r.check_list[0]),
            "triggered_groups_left": len(r.trigger_check_list[0]),
            "end_only_groups_left": len(r.final_check_list[0]),
            "counters_required_and_counted": [[q[1], q[2]] for q in r.query_list[0]],
            "triggered_counters_required_and_counted": [[q[4], q[5]] for q in r.trigger_query_list[0]],
            "environment_marked_failed": (not bool(self.env.success[0])) if hasattr(self.env, "success") else None,
        }

    def _sync_trigger_ids(self) -> list[int]:
        cur = getattr(self.reward, "trigger_check_list", [[]])[0]
        cur_sigs = [(id(e[0]), id(e[1])) for e in cur]
        matched: list[tuple[int, int, int]] = []
        rem = list(self._trig_entries)
        for sig in cur_sigs:
            pos = next((i for i, row in enumerate(rem) if row[1:] == sig), None)
            if pos is not None:
                matched.append(rem.pop(pos))
            else:
                matched.append((self._trig_next_id, *sig)); self._trig_next_id += 1
        self._trig_entries = matched
        return [row[0] for row in matched]

    def _build_step_cursor(self) -> None:
        r = self.reward
        cursor: list[tuple[str, int, int, Any]] = []
        for qi, q in enumerate(getattr(r, "query_list", [[]])[0]):
            cursor.extend(("query", qi, ii, chk) for ii, chk in enumerate(q[0]))
        if getattr(r, "check_list", [[]])[0]:
            cursor.extend(("check", self._seq_popped, ii, chk) for ii, chk in enumerate(r.check_list[0][0]))
        stm = (getattr(r, "score_trigger_meta", None) or [None])[0]
        if isinstance(stm, Mapping):
            cursor.extend(("score_trigger", 0, ii, chk) for ii, chk in enumerate(stm.get("condition_check_list", ())))
        for si, entry in enumerate(getattr(r, "score_list", [[]])[0]):
            cursor.extend(("score", si, ii, chk) for ii, chk in enumerate(entry[0] if isinstance(entry, tuple) else entry))
        tids = self._sync_trigger_ids()
        for tid, entry in zip(tids, getattr(r, "trigger_check_list", [[]])[0]):
            cursor.extend(("trigger_when", tid, ii, chk) for ii, chk in enumerate(entry[0]))
            cursor.extend(("trigger_then", tid, ii, chk) for ii, chk in enumerate(entry[1]))
        for tqi, entry in enumerate(getattr(r, "trigger_query_list", [[]])[0]):
            cursor.extend(("trigger_query_when", tqi, ii, chk) for ii, chk in enumerate(entry[0]))
            cursor.extend(("trigger_query_cond", tqi, ii, chk) for ii, chk in enumerate(entry[1]))
        self._cursor = cursor

    def _attach(self, rm: Any) -> None:
        orig_step, orig_get = rm.step, rm.get_reward
        orig_call, orig_co, orig_final = getattr(rm, "call_func_parser", None), getattr(rm, "check_once", None), getattr(rm, "_final_check", None)
        self.original_get, self.plain_call = orig_get, orig_call

        def wrapped_call(check: Any, env_idx: int, *a: Any, **kw: Any) -> Any:
            val = orig_call(check, env_idx, *a, **kw)
            try:
                if self._frame_stack:
                    sec, gidx, iidx, path, cnt, frame_is_list = self._frame_stack[-1]
                    sub = (*path, cnt[0]) if frame_is_list else path
                    cnt[0] += 1
                else:
                    sec, gidx, iidx, sub = "direct", 0, self._direct_idx, ()
                    self._direct_idx += 1
                lbl = format_check_label(check)
                key = (sec, gidx, iidx, sub, lbl)
                row = self.seen.setdefault(key, {"section": sec, "group_idx": gidx, "item_idx": iidx, "sub_path": sub, "label": lbl, "evaluations": 0, "last_value": None, "last_tick_evaluated": None})
                row["evaluations"] += 1
                row["last_value"] = None if val is None else float(val)
                row["last_tick_evaluated"] = self.steps
            except Exception:
                pass
            return val

        def wrapped_check_once(check: Any, env_idx: int, op: str = "or") -> bool:
            if not self._frame_stack:
                matched = next((idx for idx, (_, _, _, expected) in enumerate(self._cursor) if expected is check), None)
                if matched is not None:
                    sec, gidx, iidx, _ = self._cursor[matched]
                    del self._cursor[: matched + 1]
                else:
                    sec, gidx, iidx = "ad_hoc", 0, self._direct_idx
                    self._direct_idx += 1
                self._frame_stack.append((sec, gidx, iidx, (), [0], isinstance(check, list)))
            else:
                sec, gidx, iidx, path, cnt, _ = self._frame_stack[-1]
                child_idx = cnt[0]
                cnt[0] += 1
                self._frame_stack.append((sec, gidx, iidx, (*path, child_idx), [0], isinstance(check, list)))
            try:
                return bool(orig_co(check, env_idx, op=op))
            finally:
                self._frame_stack.pop()

        def wrapped_step(*a: Any, **kw: Any) -> Any:
            if self.groups_at_start is None:
                self.groups_at_start = len(rm.check_list[0]) + len(rm.trigger_check_list[0])
                self.score_defined = bool(getattr(rm, "score_list", [[]])[0])
            self.steps += 1
            seq_before = len(rm.check_list[0])
            self._build_step_cursor()
            out = orig_step(*a, **kw)
            self._seq_popped += max(0, seq_before - len(rm.check_list[0]))
            self._sync_trigger_ids()
            if self.first_met_tick is None and self.groups_at_start and (len(rm.check_list[0]) + len(rm.trigger_check_list[0])) == 0:
                self.first_met_tick = self.steps
            if self.at_original_limit is None and self.original_tick_limit and self.steps >= int(self.original_tick_limit):
                self.at_original_limit = self._snapshot_at_limit()
            return out

        def wrapped_final(*a: Any, **kw: Any) -> Any:
            fin_before = len(rm.final_check_list[0])
            self._cursor = [("final", self._final_popped, ii, chk) for ii, chk in enumerate(rm.final_check_list[0][0])] if rm.final_check_list[0] else []
            out = orig_final(*a, **kw)
            self._final_popped += max(0, fin_before - len(rm.final_check_list[0]))
            return out

        def deny(*a: Any, **kw: Any) -> Any:
            self.blocked_online_reads += 1
            raise RuntimeError("private evaluator unavailable during online execution")

        rm.step, rm.get_reward = wrapped_step, deny
        if orig_call is not None:
            rm.call_func_parser = wrapped_call
        if orig_co is not None:
            rm.check_once = wrapped_check_once
        if orig_final is not None:
            rm._final_check = wrapped_final

    def seen_for_check_group(self, group_idx: int, section: str = "check") -> list[dict[str, Any]]:
        """Return recorded condition rows for one `(section, group_idx)` ordered by `item_idx`."""
        return [deepcopy(v) for k, v in sorted(self.seen.items()) if k[0] == section and k[1] == group_idx]

    def without_arms_home(self) -> dict[str, Any]:
        """Re-read remaining sequential, end-only, and triggered groups without `all_robot_back_to_origin` or `is_robot_back_to_origin`."""
        r = self.reward
        listener = getattr(r, "call_func_parser", None)
        if self.plain_call is not None:
            r.call_func_parser = self.plain_call

        def eval_leaf(leaf_and_path: tuple[Any, tuple[int, ...]], *, section: str, group_idx: int, item_idx: int) -> tuple[bool | None, list[str]]:
            cond, sub_path = leaf_and_path
            lbl = format_check_label(cond)
            row = self.seen.get((section, group_idx, item_idx, sub_path, lbl))
            if row and row.get("last_tick_evaluated") == self.steps and row.get("last_value") is not None:
                return float(row["last_value"]) >= 1.0, []
            if _is_stateful_check(cond):
                return None, [f"{lbl}: stateful condition skipped (not evaluated on final tick)"]
            try:
                val = self.plain_call(cond, 0) if self.plain_call else r.call_func_parser(cond, 0)
                return (None, [f"{lbl}: returned None"]) if val is None else (float(val) >= 1.0, [])
            except Exception as exc:
                return None, [f"{lbl}: error ({exc!r})"]

        def holds(node: Any, *, section: str, group_idx: int, item_idx: int, either: bool = True) -> tuple[bool | None, list[str]]:
            if isinstance(node, tuple):
                return eval_leaf(node, section=section, group_idx=group_idx, item_idx=item_idx)
            reasons: list[str] = []
            open_unknown = False
            for member in node:
                res, why = holds(member, section=section, group_idx=group_idx, item_idx=item_idx, either=not either)
                if res is True and either:
                    return True, []  # Fix OR branch leakage: satisfied OR drops prior unknown reasons.
                if res is False and not either:
                    return False, []
                if res is None:
                    open_unknown = True
                    reasons.extend(why)
            return (None, reasons) if open_unknown else ((False if either else True), [])

        def eval_group(checks: Sequence[Any], *, section: str, group_idx: int) -> tuple[bool | None, list[str], list[str]]:
            unmet, unknown = [], []
            saw_false = saw_none = False
            for item_idx, chk in enumerate(checks):
                stripped, _, or_side = _strip_home_with_paths(chk, either=True)
                if stripped is None or stripped == []:
                    if or_side:
                        saw_none = True; unknown.append(f"{format_check_label(chk)}: home condition was sole side of OR")
                    continue
                res, why = holds(stripped, section=section, group_idx=group_idx, item_idx=item_idx, either=True)
                if or_side and res is False:
                    res, why = None, [f"{format_check_label(chk)}: home condition was other side of OR"]
                if res is False:
                    saw_false = True; unmet.append(format_check_label(chk))
                elif res is None:
                    saw_none = True; unknown.extend(why)
            return (False, unmet, []) if saw_false else ((None, [], unknown) if saw_none else (True, [], []))

        try:
            results: list[bool | None] = []
            unmet_all: list[str] = []
            unknown_all: list[str] = []
            for idx, grp in enumerate(r.check_list[0]):
                ok, u, unk = eval_group(grp, section="check", group_idx=self._seq_popped + idx)
                results.append(ok); unmet_all.extend(u); unknown_all.extend(unk)
            for idx, grp in enumerate(r.final_check_list[0]):
                ok, u, unk = eval_group(grp, section="final", group_idx=self._final_popped + idx)
                results.append(ok); unmet_all.extend(u); unknown_all.extend(unk)
            tids = self._sync_trigger_ids()
            for idx, entry in enumerate(r.trigger_check_list[0]):
                tid = tids[idx] if idx < len(tids) else idx
                w_ok, w_u, w_unk = eval_group(entry[0], section="trigger_when", group_idx=tid)
                t_ok, t_u, t_unk = eval_group(entry[1], section="trigger_then", group_idx=tid)
                if w_ok is True:
                    results.append(t_ok); unmet_all.extend(t_u); unknown_all.extend(t_unk)
                elif w_ok is False:
                    results.append(False); unmet_all.extend(w_u)
                else:
                    results.append(None); unknown_all.extend(w_unk)
            counters_ok = all(q[1] == q[2] for q in r.query_list[0]) and all(q[4] == q[5] for q in r.trigger_query_list[0])
            failed = not bool(self.env.success[0]) if hasattr(self.env, "success") else False
        finally:
            if listener is not None:
                r.call_func_parser = listener
        held: bool | None = False if (False in results or not counters_ok or failed) else (None if None in results else True)
        return {"passed": held, "unmet": unmet_all, "unknown_reasons": unknown_all if held is None else []}

    def evaluate(
        self, *, model_declared_finished: bool, model_final_self_check: dict[str, Any] | None = None,
        run_mode: str = "formal",
    ) -> EvalReadout:
        """Compute complete 4-way host-private offline evaluation readout."""
        if self.closed:
            raise RuntimeError("FourWayEvaluator already finalized")
        self.closed = True
        orig_reward: float | None = None
        orig_score: float | None = None
        unmet_orig: list[str] = []
        within_orig: bool | None = None
        wo_home: dict[str, Any] = {"passed": None, "unmet": []}
        ticks_used = int(getattr(self.env, "take_action_cnt", [self.steps])[0])

        if self.reward is not None:
            self.reward.get_reward = self.original_get
            rew_lst = [float(x) for x in self.reward.get_reward(final_check=True)]
            orig_reward = rew_lst[0] if rew_lst else None
            if self.score_defined:
                try:
                    sc = self.reward.get_score(rew_lst)
                    orig_score = float(sc[0]) if sc and sc[0] is not None else None
                except Exception:
                    orig_score = None
            unmet_orig = (
                [format_check_label(c) for g in self.reward.check_list[0] for c in g]
                + [format_check_label(c) for g in self.reward.final_check_list[0] for c in g]
                + [f"trigger:{format_check_label(e[0])}->{format_check_label(e[1])}" for e in self.reward.trigger_check_list[0]]
                + [f"query:{format_check_label(q[0])}(aim={q[1]},count={q[2]})" for q in self.reward.query_list[0] if q[1] != q[2]]
                + [f"trigger_query:{format_check_label(q[1])}(aim={q[4]},count={q[5]})" for q in self.reward.trigger_query_list[0] if q[4] != q[5]]
            )
            if hasattr(self.env, "success") and not bool(self.env.success[0]):
                unmet_orig.append("environment_marked_failed")
            within_orig, _ = _within_original_limit(
                self.original_tick_limit, self.steps, self.at_original_limit,
                bool(orig_reward is not None and orig_reward >= 1.0), _applied_limit(self.env),
            )
            wo_home = self.without_arms_home()

        mesh_res: dict[str, Any] = {"available": False, "passed": None, "max_penetration_mm": None, "penetrating_pairs": []}
        task = getattr(self.env, "task_name", None)
        meshes = {}
        missing_meshes = {}
        try:
            meshes = self.mesh_provider() if self.mesh_provider is not None else (collect_scene_visible_meshes(self.env, missing=missing_meshes) if hasattr(self.env, "scene_manager") else {})
            required = TASK_OBJECTS.get(task, ())
            if task in PUSH_T_TASKS:
                scoped = dict(meshes)
            elif required:
                scoped = {k: meshes[k] for k in required if k in meshes}
            else:
                scoped = dict(meshes)
            if scoped:
                mesh_res = check_mesh_penetration(scoped)
            relevant_errors = {k:v for k,v in missing_meshes.items() if not required or task in PUSH_T_TASKS or k in required}
            if relevant_errors:
                mesh_res["missing_pose_or_mesh"] = relevant_errors
                mesh_res["passed"] = conjunction([mesh_res["passed"], None])
            if set(required) - set(meshes):
                mesh_res["missing_objects"] = sorted(set(required) - set(meshes))
                mesh_res["passed"] = conjunction([mesh_res["passed"], None])
        except (AttributeError, TypeError, RuntimeError, ValueError, KeyError, ImportError) as exc:
            mesh_res["error"] = repr(exc)

        rows, cols = self.ring_tail_fn() if self.ring_tail_fn is not None else (None, None)
        physical = task_evidence(task, rows, cols, meshes, mesh_res,
                                 egg_evidence=getattr(self, "egg_evidence", None))
        evidence = {"task": physical, "visible_mesh": mesh_res}
        common_evidence = getattr(self, "common_evidence", None)
        if common_evidence is not None:
            evidence["common_physics"] = common_evidence(rows, cols, meshes)
        findings = [f"mesh_penetration:{a}<->{b}:{d:.3f}mm>{PENETRATION_LIMIT_MM}mm" for a, b, d in mesh_res["penetrating_pairs"]]
        findings.extend(physical["findings"])
        phys_passed = conjunction([mesh_res["passed"], physical["passed"]])
        wo_passed = wo_home["passed"]
        arms_only = bool(orig_reward is not None and orig_reward < 1.0 and wo_passed is True)
        claimed = _extract_claimed_success(model_final_self_check) if run_mode == "formal" else None
        self_matches = None if claimed is None or phys_passed is None else claimed == phys_passed

        return EvalReadout(
            original_reward=orig_reward, original_score=orig_score, met_within_original_tick_limit=within_orig,
            original_ticks_used=ticks_used, original_ticks_limit=self.original_tick_limit,
            unmet_original_conditions=unmet_orig, without_arms_home_passed=wo_passed,
            arms_home_was_only_blocker=arms_only, without_arms_home_unmet=list(wo_home["unmet"]),
            physical_verification_passed=phys_passed, max_mesh_penetration_mm=mesh_res["max_penetration_mm"],
            open_gripper_support_ratio=physical.get("support_ratio"), physical_findings=findings,
            model_declared_finished=bool(model_declared_finished),
            model_final_self_check=deepcopy(model_final_self_check) if model_final_self_check is not None else None,
            self_check_matches_physical=self_matches, physical_evidence=evidence,
        )
