"""Restore contact with the measured rim and aperture plate on the layout-26 egg tray."""
import hashlib
import json
from pathlib import Path

import numpy as np
from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade


_OUTER_WALL = "P_966ad814d7ae68ac"
_APERTURE_PLATE = "E_part_01_39/P_6ae187f8ffadf82"
_PREDICTION_M = 0.005
_SUPPLEMENTAL_PREDICTION_M = 0.0005
_RIM_RADIUS_M = 0.000190
_RIM_TOP_INSET_M = 0.000012
_PLATE_THICKNESS_M = 0.00065


def _surface_points(stage, base, name, profile):
    prim = stage.GetPrimAtPath(base.GetPath().AppendPath(name))
    if not prim or not prim.IsA(UsdGeom.Mesh) or not prim.HasAPI(UsdPhysics.CollisionAPI):
        raise ValueError(f"Missing egg-tray collision mesh {base.GetPath()}/{name}")
    if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
        raise ValueError(f"Disabled egg-tray collider {prim.GetPath()}")
    points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype="<f4")
    if hashlib.sha256(points.tobytes()).hexdigest() != profile["point_sha256"]:
        raise ValueError(f"Unrecognized egg-tray surface at {prim.GetPath()}")
    transform = np.asarray(UsdGeom.XformCache().ComputeRelativeTransform(prim, base)[0])
    return prim, points @ transform[:3, :3] + transform[3, :3]


def _contact_group(stage, base, name, original):
    group = UsdGeom.Xform.Define(stage, base.GetPath().AppendChild(name))
    group.CreatePurposeAttr(UsdGeom.Tokens.guide)
    group.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    material, _ = UsdShade.MaterialBindingAPI(original).ComputeBoundMaterial("physics")
    if material:
        UsdShade.MaterialBindingAPI.Apply(group.GetPrim()).Bind(
            material, UsdShade.Tokens.strongerThanDescendants, "physics"
        )
    return group.GetPath()


def _enable_contact(prim):
    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
    PhysxSchema.PhysxCollisionAPI.Apply(prim).CreateContactOffsetAttr(_SUPPLEMENTAL_PREDICTION_M)
    # These surfaces lie inside the original solid. A zero density requests the
    # engine default; this positive value preserves its float32 mass and inertia.
    UsdPhysics.MassAPI.Apply(prim).CreateDensityAttr(1e-8)


def _add_rim(stage, path, spine):
    spine = spine.copy()
    spine[:, 2] -= _RIM_RADIUS_M + _RIM_TOP_INSET_M
    for index, (start, end) in enumerate(zip(spine, np.roll(spine, -1, axis=0), strict=True)):
        segment = end - start
        length = float(np.linalg.norm(segment))
        cap = UsdGeom.Capsule.Define(stage, path.AppendChild(f"Edge_{index:03d}"))
        cap.CreateAxisAttr(UsdGeom.Tokens.z)
        cap.CreateRadiusAttr(_RIM_RADIUS_M)
        cap.CreateHeightAttr(length)
        cap.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*((start + end) / 2)))
        rotation = Gf.Rotation(Gf.Vec3d(0, 0, 1), Gf.Vec3d(*(segment / length)))
        cap.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(rotation.GetQuat())
        _enable_contact(cap.GetPrim())


def _add_plate(stage, path, vertices, polygons):
    for index, polygon in enumerate(polygons):
        top = vertices[polygon]
        bottom = top - [0, 0, _PLATE_THICKNESS_M]
        # Cook each thin prism in its own normalized frame. Directly cooking
        # narrow world-size plate pieces inflates some solver hulls by 0.7 mm.
        # Reproduce the float vertices that the unscaled source USD mesh stores.
        authored = np.asarray(np.vstack([top, bottom]), dtype=np.float32).astype(np.float64)
        center = authored.mean(axis=0)
        local = authored - center
        _, axes = np.linalg.eigh(local[:, :2].T @ local[:, :2])
        major_axis = axes[:, -1]
        angle = np.arctan2(major_axis[1], major_axis[0])
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        local[:, :2] = local[:, :2] @ rotation
        dimensions = np.ptp(local, axis=0)
        if np.any(dimensions <= 1e-10):
            raise ValueError(f"Degenerate egg-tray top tile {index}")
        points = [Gf.Vec3f(*map(float, v)) for v in local / dimensions]
        n = len(top)
        xy = top[:, :2]
        signed_area = np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - xy[:, 1] * np.roll(xy[:, 0], -1))
        perimeter = list(range(n)) if signed_area > 0 else list(reversed(range(n)))
        faces = [perimeter, [j + n for j in reversed(perimeter)]]
        for a, b in zip(perimeter, perimeter[1:] + perimeter[:1]):
            faces.append([a, a + n, b + n, b])
        mesh = UsdGeom.Mesh.Define(stage, path.AppendChild(f"Tile_{index:03d}"))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreatePointsAttr(points)
        mesh.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*center))
        mesh.AddRotateZOp(UsdGeom.XformOp.PrecisionDouble).Set(float(np.rad2deg(angle)))
        mesh.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*dimensions))
        mesh.CreateFaceVertexCountsAttr([len(face) for face in faces])
        mesh.CreateFaceVertexIndicesAttr([j for face in faces for j in face])
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
        _enable_contact(mesh.GetPrim())


def apply(stage, tray_root):
    """Author both supplemental surfaces on the original base before PhysX creates its articulation."""
    root = tray_root if hasattr(tray_root, "GetPath") else stage.GetPrimAtPath(tray_root)
    if not root or not root.GetChild("E_body_5"):
        raise ValueError(f"Missing egg tray base at {tray_root}")
    base = root.GetChild("E_body_5")
    profile = json.loads(Path(__file__).with_name("egg_tray_contact_profile.json").read_text())
    outer, outer_points = _surface_points(stage, base, _OUTER_WALL, profile[_OUTER_WALL])
    plate, plate_points = _surface_points(stage, base, _APERTURE_PLATE, profile[_APERTURE_PLATE])
    crown = profile[_OUTER_WALL]["crown_indices"]
    tiles = profile[_APERTURE_PLATE]["top_polygons"]
    for prim in (outer, plate):
        PhysxSchema.PhysxCollisionAPI.Apply(prim).CreateContactOffsetAttr(_PREDICTION_M)
    for name, original, count, build in [
        ("RimContacts", outer, len(crown), lambda path: _add_rim(stage, path, outer_points[crown])),
        ("PlateContactSurface", plate, len(tiles), lambda path: _add_plate(stage, path, plate_points, tiles)),
    ]:
        group = base.GetChild(name)
        if group:
            if len(group.GetChildren()) != count:
                raise ValueError(f"Incomplete egg-tray contact surface {group.GetPath()}")
        else:
            build(_contact_group(stage, base, name, original))
    return {
        "tray_root": str(root.GetPath()), "colliders": [str(outer.GetPath()), str(plate.GetPath())],
        "contact_offset_m": _PREDICTION_M, "supplemental_contact_offset_m": _SUPPLEMENTAL_PREDICTION_M,
        "normalized_plate_tiles": True, "rim_capsules": len(crown), "plate_tiles": len(tiles),
        "rim_radius_m": _RIM_RADIUS_M, "rim_top_inset_m": _RIM_TOP_INSET_M,
        "plate_thickness_m": _PLATE_THICKNESS_M, "supplemental_density_kg_m3": 1e-8,
    }
