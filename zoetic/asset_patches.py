"""Declarative B601 + CPU physics asset patch table and settle precheck (M10)."""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence
import uuid

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

PATCH_TABLE_PATH = Path(__file__).with_name("asset_patches.json")


def patches_enabled(robot: str, physics_device: str, task: str | None = None) -> bool:
    """Use corrected egg geometry on both devices. Other repairs remain CPU-specific."""
    return robot == "b601" and (physics_device == "cpu" or (task == "fill_egg_holder" and physics_device == "cuda:0"))


@lru_cache(maxsize=None)
def file_sha256(path: str | Path) -> str:
    with Path(path).resolve(strict=True).open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def load_patch_table(path: Path | None = None) -> dict[str, Any]:
    return json.loads(Path(path or PATCH_TABLE_PATH).read_text(encoding="utf-8"))


def load_verified_profile(table: Mapping[str, Any], name: str) -> dict[str, Any]:
    spec = table["profiles"][name]
    prof_path = Path(spec["path"])
    if not prof_path.is_absolute():
        prof_path = PATCH_TABLE_PATH.parent / prof_path
    actual = file_sha256(prof_path)
    if actual != spec["sha256"]:
        raise ValueError(f"Profile {name} SHA-256 mismatch: {actual} != {spec['sha256']}")
    return json.loads(prof_path.read_text(encoding="utf-8"))


def _is_unit_scale(scale: Sequence[float] | None, target: Sequence[float] = (1.0, 1.0, 1.0)) -> bool:
    if scale is None:
        return True
    vals = [float(x) for x in scale]
    return len(vals) == 3 and all(math.isclose(a, b, rel_tol=0.0, abs_tol=1e-6) for a, b in zip(vals, target))


def _mass_matches(mass: float | None, rule: Any) -> bool:
    if rule is None:
        return True
    if mass is None or not math.isfinite(float(mass)):
        return False
    m = float(mass)
    return m > 0.0 if rule == "positive" else math.isclose(m, float(rule), rel_tol=1e-6, abs_tol=1e-9)


def match_asset_patch(
    task: str, *, prim_path: str, usd_path: str | Path, scale: Sequence[float] | None,
    mass: float | None, robot: str = "b601", physics_device: str = "cpu",
    category: str | None = None, model_idx: int | None = None, table: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Match an asset against `asset_patches.json` by SHA-256, category, unit scale, and mass."""
    if not patches_enabled(robot, physics_device, task):
        return None
    tbl = table or load_patch_table()
    task_spec = tbl.get("tasks", {}).get(task)
    if not task_spec:
        return None
    parts = Path(str(prim_path)).parts
    folder = parts[-3].lower() if len(parts) >= 3 else ""
    cat = category or (parts[-2] if len(parts) >= 2 else "")
    idx = int(model_idx) if model_idx is not None else None
    if idx is None and cat and parts:
        m = re.fullmatch(re.escape(cat) + r"_(\d+)_\d+", parts[-1])
        idx = int(m[1]) if m else None
    if idx is None:
        return None
    try:
        sha = file_sha256(usd_path)
    except OSError:
        return None
    for spec in task_spec.get("assets", ()):
        if spec["folder"] != folder or spec["category"] != cat:
            continue
        models = tbl[spec["models_ref"]] if "models_ref" in spec else spec.get("models", {})
        if models.get(str(idx)) != sha:
            continue
        if not _is_unit_scale(scale, spec.get("unit_scale", (1.0, 1.0, 1.0))) or not _mass_matches(mass, spec["mass_kg"]):
            continue
        return {
            "task": task, "folder": folder, "category": cat, "model_idx": idx,
            "kind": spec["kind"], "usd_sha256": sha,
            "mass_kg": (0.0 if mass is None else float(mass)), "spec": spec,
        }
    return None


def _set_sdf(prim: Any, res: int, contact_m: float, rest_m: float) -> None:
    from pxr import PhysxSchema, UsdPhysics

    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("sdf")
    PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(prim).CreateSdfResolutionAttr(res)
    col = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    col.CreateContactOffsetAttr(contact_m)
    col.CreateRestOffsetAttr(rest_m)


def _add_convex_mesh(stage: Any, path: Any, points: Any, faces: Sequence[Sequence[int]], *, contact_m: float | None = None) -> Any:
    from pxr import PhysxSchema, UsdGeom, UsdPhysics

    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([j for f in faces for j in f])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
    mesh.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    prim = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
    UsdPhysics.MassAPI.Apply(prim).CreateDensityAttr(1e-8)
    if contact_m is not None:
        PhysxSchema.PhysxCollisionAPI.Apply(prim).CreateContactOffsetAttr(contact_m)
    return mesh


def _apply_egg_shell(stage: Any, root: Any, mass_kg: float, material: Sequence[float], profile: Mapping[str, Any]) -> dict[str, Any]:
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

    orig = root.GetChild("collision")
    if not orig or not orig.HasAPI(UsdPhysics.CollisionAPI) or UsdGeom.Imageable(orig).ComputeVisibility() != UsdGeom.Tokens.invisible:
        raise ValueError(f"Expected invisible source egg collider under {root.GetPath()}")
    grp = UsdGeom.Xform.Define(stage, root.GetPath().AppendChild("ShellContact"))
    grp.CreatePurposeAttr(UsdGeom.Tokens.guide); grp.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    mat = UsdShade.Material.Define(stage, root.GetPath().AppendChild("ShellPhysicsMaterial"))
    mapi = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    mapi.CreateStaticFrictionAttr(float(material[0])); mapi.CreateDynamicFrictionAttr(float(material[1])); mapi.CreateRestitutionAttr(float(material[2]))
    for i, (ctr, rad) in enumerate(zip(profile["centers_m"], profile["radii_m"], strict=True)):
        sp = UsdGeom.Sphere.Define(stage, grp.GetPath().AppendChild(f"Sphere_{i:02d}"))
        sp.CreateRadiusAttr(float(rad)); UsdGeom.Xformable(sp).AddTranslateOp().Set(Gf.Vec3d(*ctr))
        UsdPhysics.CollisionAPI.Apply(sp.GetPrim()).CreateCollisionEnabledAttr(True)
        UsdShade.MaterialBindingAPI.Apply(sp.GetPrim()).Bind(mat, UsdShade.Tokens.strongerThanDescendants, "physics")
    orig.SetActive(False)
    ma = UsdPhysics.MassAPI.Apply(root); ma.CreateMassAttr(mass_kg); ma.CreateCenterOfMassAttr(Gf.Vec3f(*profile["shell_centroid_m"]))
    moments = [mass_kg * float(x) for x in profile["principal_inertia_per_kg_m2"]]
    ma.CreateDiagonalInertiaAttr(Gf.Vec3f(*moments))
    q = profile["principal_axes_wxyz"]; ma.CreatePrincipalAxesAttr(Gf.Quatf(float(q[0]), Gf.Vec3f(*map(float, q[1:]))))
    return {"spheres": len(profile["radii_m"])}


def _apply_tube_prisms(stage: Any, root: Any, spec: Mapping[str, Any]) -> dict[str, Any]:
    from pxr import Gf, PhysxSchema, UsdGeom, Vt

    visual = root.GetChild("visual").GetChild("model").GetChild("centrifuge_tube_50ml_body_001")
    xc = UsdGeom.XformCache()
    mat = np.asarray(xc.GetLocalToWorldTransform(visual)) @ np.linalg.inv(np.asarray(xc.GetLocalToWorldTransform(root)))
    verts = np.asarray(UsdGeom.Mesh(visual).GetPointsAttr().Get()) @ mat[:3, :3] + mat[3, :3]
    floor = float(verts[:, 1].min())
    foot = np.unique(verts[verts[:, 1] < floor + 1e-6][:, [0, 2]].round(8), axis=0); foot = foot[ConvexHull(foot).vertices]
    wall = np.unique(verts[(np.abs(verts[:, 1] - 0.0158802) < 1e-6) & (np.linalg.norm(verts[:, [0, 2]], axis=1) > 0.0135)][:, [0, 2]].round(8), axis=0)
    wall = wall[ConvexHull(wall).vertices]

    def prism(name: str, outline: np.ndarray, heights: tuple[float, float], radial: np.ndarray) -> None:
        pts = np.array([[x, y, z] for y in heights for x, z in outline])
        r = radial / np.linalg.norm(radial)
        axes = np.array([[r[1], 0.0, -r[0]], [0.0, 1.0, 0.0], [r[0], 0.0, r[1]]])
        loc = pts @ axes.T; size, ctr = np.ptp(loc, axis=0), (loc.max(0) + loc.min(0)) / 2.0
        xf = np.eye(4); xf[:3, :3], xf[3, :3] = size[:, None] * axes, ctr @ axes
        n = len(outline)
        faces = [list(range(n)), list(range(2 * n - 1, n - 1, -1))] + [[i, i + n, (i + 1) % n + n, (i + 1) % n] for i in range(n)]
        mesh = _add_convex_mesh(stage, root.GetPath().AppendChild(name), Vt.Vec3fArray([Gf.Vec3f(*v) for v in (loc - ctr) / size]), faces)
        mesh.AddTransformOp().Set(Gf.Matrix4d(*xf.reshape(-1)))

    for sec in range(12):
        idx = (np.arange(4) + sec * 3) % 36
        prism(f"tube_foot_sector_{sec:02}", np.vstack((foot[idx], [[0.0, 0.0]])), (floor, floor + 0.001), foot[idx][0] + foot[idx][-1])
        w_arc = wall[idx]
        prism(f"tube_wall_sector_{sec:02}", np.vstack((w_arc, w_arc[[3, 0]] * (1.0 - 0.00022 / 0.01397))), (0.016, 0.095), w_arc[0] + w_arc[-1])
    rigid = PhysxSchema.PhysxRigidBodyAPI.Apply(root)
    rigid.CreateEnableSpeculativeCCDAttr(bool(spec.get("speculative_ccd", True)))
    rigid.CreateSolverPositionIterationCountAttr(int(spec.get("position_iterations", 32)))
    return {"foot_sectors": 12, "wall_sectors": 12}


def build_patched_asset_layer(
    match: Mapping[str, Any], source_usd: str | Path, output_usdc: str | Path,
    table: Mapping[str, Any], material: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Create a per-run USD override referencing the frozen asset before PhysX body creation."""
    from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics

    src, dst = Path(source_usd).resolve(strict=True), Path(output_usdc).absolute()
    if dst.resolve() == src:
        raise ValueError("Refusing to overwrite original USD asset")
    orig = Usd.Stage.Open(str(src))
    kind, spec, mass_kg = match["kind"], match["spec"], float(match["mass_kg"])
    tmp = dst.with_name(f".{dst.stem}-{uuid.uuid4().hex[:8]}.usdc")
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        stage = Usd.Stage.CreateNew(str(tmp))
        UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(orig) or 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(orig) or "Z")
        UsdPhysics.SetStageKilogramsPerUnit(stage, UsdPhysics.GetStageKilogramsPerUnit(orig) or 1.0)
        dprim = orig.GetDefaultPrim()
        root = stage.DefinePrim("/World", "Xform") if kind in ("xylophone_mesh", "mallet_sphere") or not dprim else stage.DefinePrim(dprim.GetPath())
        root.GetReferences().AddReference(str(src)); stage.SetDefaultPrim(root)
        detail: dict[str, Any] = {"kind": kind, "mass_kg": mass_kg, "source_sha256": match["usd_sha256"]}
        if kind == "digit_pre_mass_ccd":
            # Pre-cook mass + CCD eliminates ~6.5x inertia distortion across all 50 digit models.
            UsdPhysics.MassAPI.Apply(root).CreateMassAttr(mass_kg)
            PhysxSchema.PhysxRigidBodyAPI.Apply(root).CreateEnableSpeculativeCCDAttr(True)
        elif kind == "egg_shell":
            detail.update(_apply_egg_shell(stage, root, mass_kg, material or spec["material"], load_verified_profile(table, spec["profile"])))
        elif kind == "test_tube_prisms":
            detail.update(_apply_tube_prisms(stage, root, spec))
        elif kind == "broom_shovel_sdf":
            _set_sdf(root.GetChild("collision").GetChild("model"), int(spec["sdf_resolution"]), float(spec["contact_offset_m"]), float(spec["rest_offset_m"]))
            ma = UsdPhysics.MassAPI.Apply(root); ma.CreateMassAttr(mass_kg); ma.CreateCenterOfMassAttr(Gf.Vec3f(*spec["com_m"]))
            q = spec["axes_xyzw"]; ma.CreatePrincipalAxesAttr(Gf.Quatf(float(q[3]), Gf.Vec3f(*map(float, q[:3]))))
            ma.CreateDiagonalInertiaAttr(Gf.Vec3f(*spec["moments_kg_m2"]))
        elif kind == "xylophone_mesh":
            UsdPhysics.RigidBodyAPI(root).CreateRigidBodyEnabledAttr(False)
            UsdPhysics.MeshCollisionAPI(stage.GetPrimAtPath("/World/collision")).CreateApproximationAttr("none")
        elif kind == "mallet_sphere":
            head = UsdGeom.Sphere.Define(stage, "/World/contact_head_r13mm")
            head.CreateRadiusAttr(float(spec["head_radius_m"])); head.CreateVisibilityAttr("invisible")
            UsdPhysics.CollisionAPI.Apply(head.GetPrim()); PhysxSchema.PhysxRigidBodyAPI.Apply(root).CreateEnableSpeculativeCCDAttr(True)
            moment, axes = np.linalg.eigh(np.asarray(spec["tensor"], dtype=np.float64))
            if np.linalg.det(axes) < 0:
                axes[:, 0] *= -1.0
            q = Rotation.from_matrix(axes).as_quat()
            ma = UsdPhysics.MassAPI.Apply(root); ma.CreateMassAttr(mass_kg); ma.CreateCenterOfMassAttr(Gf.Vec3f(*spec["com_m"]))
            ma.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, moment))); ma.CreatePrincipalAxesAttr(Gf.Quatf(float(q[3]), Gf.Vec3f(*map(float, q[:3]))))
        else:
            raise ValueError(f"Unsupported asset patch kind {kind!r}")
        if not stage.GetRootLayer().Save():
            raise RuntimeError(f"Failed saving patched USD {dst}")
        del stage; os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
    return {**detail, "layer": str(dst)}


def _uninstance_fingers(stage: Any, robot_paths: Sequence[str]) -> list[Any]:
    from pxr import UsdGeom, UsdPhysics

    out = []
    for rp in robot_paths:
        for side in ("left", "right"):
            parent = stage.GetPrimAtPath(f"{rp}/Geometry/gripper_{side}/gripper_{side}")
            if parent and parent.IsInstance():
                parent.SetInstanceable(False)
            mesh = stage.GetPrimAtPath(f"{rp}/Geometry/gripper_{side}/gripper_{side}/gripper_{side}")
            if mesh and mesh.IsA(UsdGeom.Mesh) and mesh.HasAPI(UsdPhysics.CollisionAPI):
                out.append(mesh)
    return out


def _apply_egg_tray(stage: Any, holder: Mapping[str, Any], sp: Mapping[str, Any], table: Mapping[str, Any]) -> str:
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade

    if file_sha256(holder["usd_path"]) != sp["holder_sha256"] or holder.get("physics", {}).get("fixed_base") is not sp["fixed_base"]:
        raise ValueError("Unverified egg_holder asset or fixed_base setting")
    prof, base, xc = load_verified_profile(table, sp["profile"]), stage.GetPrimAtPath(str(holder["prim_path"])).GetChild("E_body_5"), UsdGeom.XformCache()
    for sub, is_rim in (("P_966ad814d7ae68ac", True), ("E_part_01_39/P_6ae187f8ffadf82", False)):
        prim = stage.GetPrimAtPath(base.GetPath().AppendPath(sub))
        pts = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype="<f4")
        if hashlib.sha256(pts.tobytes()).hexdigest() != prof[sub]["point_sha256"]:
            raise ValueError(f"Egg tray surface mismatch at {sub}")
        PhysxSchema.PhysxCollisionAPI.Apply(prim).CreateContactOffsetAttr(0.005)
        xf_rel = np.asarray(xc.ComputeRelativeTransform(prim, base)[0]); pts_rel = pts @ xf_rel[:3, :3] + xf_rel[3, :3]
        grp = UsdGeom.Xform.Define(stage, base.GetPath().AppendChild("RimContacts" if is_rim else "PlateContactSurface"))
        grp.CreatePurposeAttr(UsdGeom.Tokens.guide); grp.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
        if mat:
            UsdShade.MaterialBindingAPI.Apply(grp.GetPrim()).Bind(mat, UsdShade.Tokens.strongerThanDescendants, "physics")
        if is_rim:
            spine = pts_rel[prof[sub]["crown_indices"]].copy(); spine[:, 2] -= 0.000202
            for idx, (s0, s1) in enumerate(zip(spine, np.roll(spine, -1, axis=0), strict=True)):
                seg = s1 - s0; ln = float(np.linalg.norm(seg))
                cap = UsdGeom.Capsule.Define(stage, grp.GetPath().AppendChild(f"Edge_{idx:03d}"))
                cap.CreateAxisAttr(UsdGeom.Tokens.z); cap.CreateRadiusAttr(0.000190); cap.CreateHeightAttr(ln)
                cap.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*((s0 + s1) / 2.0)))
                cap.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*(seg / ln))).GetQuat())
                UsdPhysics.CollisionAPI.Apply(cap.GetPrim()).CreateCollisionEnabledAttr(True)
                PhysxSchema.PhysxCollisionAPI.Apply(cap.GetPrim()).CreateContactOffsetAttr(0.0005); UsdPhysics.MassAPI.Apply(cap.GetPrim()).CreateDensityAttr(1e-8)
        else:
            for idx, poly in enumerate(prof[sub]["top_polygons"]):
                top = pts_rel[poly]; auth = np.asarray(np.vstack([top, top - [0, 0, 0.00065]]), dtype=np.float32).astype(np.float64)
                ctr = auth.mean(axis=0); loc = auth - ctr
                _, axes = np.linalg.eigh(loc[:, :2].T @ loc[:, :2]); ang = float(np.arctan2(axes[1, -1], axes[0, -1]))
                loc[:, :2] = loc[:, :2] @ np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]); dims = np.ptp(loc, axis=0); n = len(top)
                perim = list(range(n)) if np.sum(top[:, 0] * np.roll(top[:, 1], -1) - top[:, 1] * np.roll(top[:, 0], -1)) > 0 else list(reversed(range(n)))
                faces = [perim, [j + n for j in reversed(perim)]] + [[a, a + n, b + n, b] for a, b in zip(perim, perim[1:] + perim[:1])]
                tm = _add_convex_mesh(stage, grp.GetPath().AppendChild(f"Tile_{idx:03d}"), [Gf.Vec3f(*map(float, v)) for v in loc / dims], faces, contact_m=0.0005)
                tm.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*ctr)); tm.AddRotateZOp(UsdGeom.XformOp.PrecisionDouble).Set(float(np.rad2deg(ang))); tm.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*dims))
    return str(base.GetPath())


def apply_stage_patches(env: Any, task: str, table: Mapping[str, Any]) -> dict[str, Any]:
    """Apply articulation, finger, and button patches on the active USD session layer."""
    import omni.usd
    from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics

    sp = table.get("tasks", {}).get(task, {}).get("stage_patch")
    if not sp:
        return {}
    stage, kind = omni.usd.get_context().get_stage(), sp["kind"]
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        if kind == "egg_tray_and_fingers":
            holders = env.scene_manager.config["env0"].get("Articulation", {}).get(sp["holder_category"], [])
            if len(holders) != 1:
                raise ValueError("Expected single egg_holder articulation")
            hpath = _apply_egg_tray(stage, holders[0], sp, table)
            for rp in ("/World/envs/env_0/robot0", "/World/envs/env_0/robot1"):
                art = PhysxSchema.PhysxArticulationAPI.Apply(stage.GetPrimAtPath(f"{rp}/Geometry"))
                art.CreateSolverPositionIterationCountAttr(int(sp["solver_pos_iters"])); art.CreateSolverVelocityIterationCountAttr(int(sp["solver_vel_iters"]))
            for fmesh in _uninstance_fingers(stage, ("/World/envs/env_0/robot0", "/World/envs/env_0/robot1")):
                cd = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(fmesh)
                cd.CreateShrinkWrapAttr(True); cd.CreateMinThicknessAttr(0.00015); cd.CreateErrorPercentageAttr(0.5); cd.CreateMaxConvexHullsAttr(128); cd.CreateVoxelResolutionAttr(500000)
                pc = PhysxSchema.PhysxCollisionAPI.Apply(fmesh); pc.CreateContactOffsetAttr(float(sp["finger_contact_offset_m"])); pc.CreateRestOffsetAttr(float(sp["finger_rest_offset_m"]))
            return {"stage_patch": kind, "holder": hpath}
        if kind == "right_fingers_sdf":
            fingers = _uninstance_fingers(stage, ("/World/envs/env_0/robot1",))
            for fmesh in fingers:
                _set_sdf(fmesh, int(sp["sdf_resolution"]), float(sp["contact_offset_m"]), float(sp["rest_offset_m"]))
            return {"stage_patch": kind, "fingers": len(fingers)}
        if kind == "spring_button_and_fingers":
            buttons = env.scene_manager.config["env0"].get("Articulation", {}).get("SpringButton", [])
            if sorted(int(b["category_idx"]) for b in buttons) != [2, 2, 3]:
                raise ValueError("Expected two SpringButton model 2 and one model 3")
            for b in buttons:
                if not _is_unit_scale(b.get("scale")) or file_sha256(b["usd_path"]) != sp["models"][str(b["category_idx"])]:
                    raise ValueError("SpringButton asset or scale mismatch")
            _uninstance_fingers(stage, ("/World/envs/env_0/robot0", "/World/envs/env_0/robot1"))
            caps = sleeves = 0
            for p in stage.Traverse():
                ps = str(p.GetPath())
                if "/articulation/SpringButton/" in ps and p.HasAPI(UsdPhysics.ArticulationRootAPI):
                    art = PhysxSchema.PhysxArticulationAPI.Apply(p)
                    art.CreateSolverPositionIterationCountAttr(int(sp["solver_pos_iters"])); art.CreateSolverVelocityIterationCountAttr(int(sp["solver_vel_iters"]))
                cap = "/articulation/SpringButton/" in ps and "/E_button_01_13/" in ps
                if cap and p.HasAPI(UsdPhysics.CollisionAPI):
                    PhysxSchema.PhysxCollisionAPI.Apply(p).CreateRestOffsetAttr(float(sp["rest_offset_m"]))
                if cap and p.GetName() == "Cylinder" and p.IsA(UsdGeom.Mesh):
                    top = max(v[2] for v in UsdGeom.Mesh(p.GetParent().GetChild("P_457ecac1bfb05df0")).GetPointsAttr().Get())
                    coords = UsdGeom.Mesh(p).GetPointsAttr().Get(); dz = max(v[2] for v in coords); rad = max((v[0] ** 2 + v[1] ** 2) ** 0.5 for v in coords)
                    sc, tr = p.GetAttribute("xformOp:scale"), p.GetAttribute("xformOp:translate")
                    sz, zt = sc.Get(), tr.Get(); sz[0] = sz[1] = 0.015 / rad; zt[2] = top - 0.00002 - dz * sz[2]; sc.Set(sz); tr.Set(zt); sleeves += 1
                finger = any(ps.endswith(f"/Geometry/{g}/{g}/{g}") for g in ("gripper_left", "gripper_right"))
                if (finger or cap) and p.IsA(UsdGeom.Mesh) and p.GetAttribute("physics:approximation").Get() == "convexDecomposition":
                    cd = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(p)
                    cd.CreateShrinkWrapAttr(True); cd.CreateMinThicknessAttr(0.0002); cd.CreateErrorPercentageAttr(1.0); cd.CreateMaxConvexHullsAttr(64); caps += 1
            return {"stage_patch": kind, "decomposed": caps, "sleeves": sleeves}
    return {}


def install_asset_patches(env: Any, *, config: Any, run_dir: Path, db: Any = None) -> dict[str, Any]:
    """Attach pre-cook USD layer patching + stage patching to a RoboDojo task environment."""
    enabled, table = patches_enabled(config.robot, config.physics_device, config.task), load_patch_table()
    summary: dict[str, Any] = {"enabled": enabled, "robot": config.robot, "physics_device": config.physics_device, "task": config.task, "applied": {}, "stage_patch": {}}
    if config.task == "fill_egg_holder" and config.physics_device == "cuda:0":
        summary["scientific_device_comparison"] = "CUDA egg physics is diagnostic. CPU is the reference device for cross-version comparisons. The fixed-load fixture produced different contact forces and empty CUDA native contact headers under confirmed load. Filtered tensor forces are a separate channel."
    if not enabled or config.task not in table.get("tasks", {}):
        if db is not None:
            db.set_meta("asset_patches", summary)
        return summary
    layers: dict[tuple[Any, ...], dict[str, Any]] = {}
    asset_dir, sm = Path(run_dir) / "runtime/asset-patches", env.scene_manager
    orig_create, orig_post = sm.create_scene_object, env._post_setup_scene

    def patched_create(env_id: int, asset_to_spawn: str, prim_path: str, inst_cfg: dict[str, Any], default_pos: Any, default_ori: Any, scale: Any):
        phys = inst_cfg.get("physics") or {}
        match = match_asset_patch(
            config.task, prim_path=str(prim_path), usd_path=asset_to_spawn, scale=scale, mass=phys.get("mass"),
            robot=config.robot, physics_device=config.physics_device, table=table,
        )
        if match is not None and match["kind"] != "stage_only":
            mat = ((float(phys.get("static_friction", 0.6)), float(phys.get("dynamic_friction", 1.5)), float(phys.get("restitution", 0.0)))
                   if match["kind"] == "egg_shell" else None)
            key = (str(asset_to_spawn), match["kind"], match["mass_kg"], mat)
            if key not in layers:
                layers[key] = build_patched_asset_layer(match, asset_to_spawn, asset_dir / f"{match['category']}-{match['model_idx']}-{len(layers)}.usdc", table, material=mat)
            asset_to_spawn = layers[key]["layer"]
            summary["applied"][str(prim_path)] = layers[key]
        return orig_create(env_id, asset_to_spawn, prim_path, inst_cfg, default_pos, default_ori, scale)

    def patched_post(sim: Any):
        out = orig_post(sim)
        summary["stage_patch"] = apply_stage_patches(env, config.task, table)
        if db is not None:
            db.set_meta("asset_patches", summary)
        return out

    sm.create_scene_object = patched_create
    env._post_setup_scene = patched_post
    return summary


def run_settle_precheck(
    env: Any, steps: int = 500, *, task: str | None = None, eval_seed: int | None = None,
    layout_id: int | None = None, db: Any = None, max_disp_m: float = 0.015, max_rot_deg: float = 15.0,
) -> dict[str, Any]:
    """Run idle physics settle precheck and write `settle_diagnostic` into RunDB metadata."""
    task_name = str(task or getattr(env, "task_name", ""))
    rolling_allowed = task_name == "fill_egg_holder"
    lm = env.scene_manager.layout_manager
    labels = [lbl for lbl in lm.get_labels_by_prefix(0, "") if not lbl.startswith("_")]
    from .task_physics import TASK_OBJECTS
    labels = list(dict.fromkeys([*labels, *TASK_OBJECTS.get(task_name, ())]))
    cats = {
        rec["label"]: rec.get("category")
        for grp in getattr(lm, "object_records_by_type", {}).values()
        for rec in getattr(grp, "layout_records_by_env", [[]])[0] if rec.get("label")
    }

    if task_name == "match_and_pick_from_conveyor":
        labels = list(dict.fromkeys([*labels, "target0", "target1", "other0", "other1", "other2"]))

    def _pose(lbl: str) -> tuple[np.ndarray, Rotation] | None:
        try:
            pos, quat = lm.get_instance_pose(env_idx=0, label=lbl)
            p = np.asarray(pos.detach().cpu().numpy() if hasattr(pos, "detach") else pos, dtype=np.float64).reshape(-1)[:3]
            q = np.asarray(quat.detach().cpu().numpy() if hasattr(quat, "detach") else quat, dtype=np.float64).reshape(-1)[:4]
            if p.shape != (3,) or not np.isfinite(p).all():
                return None
            return p.copy(), Rotation.from_quat([q[1], q[2], q[3], q[0]])
        except Exception:
            return None

    initial = {lbl: p for lbl in labels if (p := _pose(lbl)) is not None}
    peaks = {lbl: {"max_disp_m": 0.0, "max_rot_deg": 0.0, "category": cats.get(lbl)} for lbl in initial}
    # This task declares these five rigid payloads on the conveyor surface.
    # The stock belt carries them along world +X at 0.1 m/s (250 physics Hz).
    belt = {"target0", "target1", "other0", "other1", "other2"} if task_name == "match_and_pick_from_conveyor" else set()
    for lbl in belt.intersection(peaks):
        peaks[lbl].update(max_transport_error_m=0.0, max_cross_track_m=0.0, final_along_m=0.0)
    missing = {lbl: int(lbl not in initial) for lbl in labels}
    for tick in range(1, int(steps) + 1):
        env.sim_step(render=False)
        for lbl in labels:
            cur = _pose(lbl)
            if cur is None:
                missing[lbl] += 1
                continue
            if lbl not in initial:
                continue
            p0, r0 = initial[lbl]
            if lbl in belt:
                delta = cur[0] - p0
                row = peaks[lbl]
                row["max_transport_error_m"] = max(row["max_transport_error_m"], abs(float(delta[0]) - tick * 0.0004))
                row["max_cross_track_m"] = max(row["max_cross_track_m"], float(np.linalg.norm(delta[1:])))
                row["final_along_m"] = float(delta[0])
            peaks[lbl]["max_disp_m"] = max(peaks[lbl]["max_disp_m"], float(np.linalg.norm(cur[0] - p0)))
            peaks[lbl]["max_rot_deg"] = max(peaks[lbl]["max_rot_deg"], float(np.rad2deg((r0.inv() * cur[1]).magnitude())))
    failures = [
        lbl for lbl, row in peaks.items()
        if not (rolling_allowed and (cats.get(lbl) == "egg" or ("egg" in lbl.lower() and "holder" not in lbl.lower())))
        and ((max(row["max_transport_error_m"], row["max_cross_track_m"]) if lbl in belt else row["max_disp_m"]) > max_disp_m
             or row["max_rot_deg"] > max_rot_deg)
    ]
    diag = {
        "task": task_name, "eval_seed": eval_seed, "layout_id": layout_id, "steps": int(steps),
        "rolling_allowed": rolling_allowed, "max_disp_limit_m": float(max_disp_m), "max_rot_limit_deg": float(max_rot_deg),
        "max_observed_disp_m": max((r["max_disp_m"] for r in peaks.values()), default=None),
        "max_observed_rot_deg": max((r["max_rot_deg"] for r in peaks.values()), default=None),
        "expected_transport_labels": sorted(belt), "unstable_labels": failures, "per_object": peaks, "missing_pose_samples": missing,
        "expected_labels": labels, "samples_expected_per_label": int(steps) + 1,
        "passed": False if failures else (True if labels and steps > 0 and not any(missing.values()) else None),
    }
    if db is not None:
        db.set_meta("settle_diagnostic", diag)
    return diag
