"""Host-private visible triangle meshes and four measured aperture contours."""

import numpy as np
import shapely
from scipy.spatial.transform import Rotation
from shapely.geometry import Polygon


def visible_mesh(stage, path):
    """Visible USD mesh in the physical root's rigid frame, in mm, including scale."""
    from pxr import Usd, UsdGeom

    root = stage.GetPrimAtPath(path)
    if not root or not root.IsValid():
        raise ValueError(f"missing root {path}")
    cache = UsdGeom.XformCache()
    root_matrix = np.asarray(cache.GetLocalToWorldTransform(root))
    rigid_axes = root_matrix[:3, :3] / np.linalg.norm(root_matrix[:3, :3], axis=1)[:, None]
    if not np.allclose(rigid_axes @ rigid_axes.T, np.eye(3), atol=1e-6) or np.linalg.det(rigid_axes) < 0:
        raise ValueError(f"unsupported sheared or mirrored root {path}")
    unit = 1000.0 * UsdGeom.GetStageMetersPerUnit(stage)
    parts = []
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        image = UsdGeom.Imageable(prim)
        if image.ComputeVisibility() == "invisible" or image.ComputePurpose() not in ("default", "render"):
            continue
        mesh = UsdGeom.Mesh(prim)
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim))
        world = np.asarray(mesh.GetPointsAttr().Get()) @ matrix[:3, :3] + matrix[3, :3]
        vertices = ((world - root_matrix[3, :3]) @ rigid_axes.T) * unit
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=int)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
        if not len(counts):
            continue
        starts = counts.cumsum() - counts
        for index in range(2, counts.max()):
            start = starts[counts > index]
            parts.append(vertices[indices[np.column_stack([start, start + index - 1, start + index])]])
    if not parts:
        raise ValueError(f"no visible triangles at {path}")
    return np.concatenate(parts)


def _segments(triangles, height):
    candidates = triangles[(triangles[:, :, 2].min(1) < height) & (triangles[:, :, 2].max(1) > height)]
    if not len(candidates):
        return np.empty((0, 2, 2))
    # Assign on-plane vertices to one half-space, including exact tube vertex heights.
    following = np.roll(candidates, -1, axis=1)
    crossed = (candidates[:, :, 2] < height) != (following[:, :, 2] < height)
    start, end = candidates[crossed], following[crossed]
    ratio = (height - start[:, 2]) / (end[:, 2] - start[:, 2])
    return (start[:, :2] + (end[:, :2] - start[:, :2]) * ratio[:, None]).reshape(-1, 2, 2)


def _openings(triangles, height):
    lines = np.round(_segments(triangles, height), 7)
    lines = lines[np.any(lines[:, 0] != lines[:, 1], axis=1)]
    if not len(lines):
        return []
    boundaries = shapely.get_parts(shapely.union_all(shapely.linestrings(lines)))
    faces = shapely.get_parts(shapely.polygonize(boundaries))
    holes = [Polygon(ring) for face in faces for ring in face.interiors]
    return sorted(holes, key=lambda item: (round(item.centroid.y, 3), round(item.centroid.x, 3)))


def array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _rigid_world(stage, path):
    from pxr import UsdGeom

    matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(path)))
    axes = matrix[:3, :3] / np.linalg.norm(matrix[:3, :3], axis=1)[:, None]
    if not np.allclose(axes @ axes.T, np.eye(3), atol=1e-6) or np.linalg.det(axes) <= 0:
        raise ValueError("non-rigid actor axes")
    return Rotation.from_matrix(axes.T), matrix[3, :3] * UsdGeom.GetStageMetersPerUnit(stage)


def _fixed_basket(stage, path):
    from pxr import Usd, UsdGeom, UsdPhysics

    root = stage.GetPrimAtPath(path)
    if not root:
        raise ValueError("missing basket root")
    ancestors = []
    prim = root.GetParent()
    while prim and not prim.IsPseudoRoot():
        ancestors.append(prim)
        prim = prim.GetParent()
    subtree = list(Usd.PrimRange(root, Usd.TraverseInstanceProxies()))
    if not any(p.HasAPI(UsdPhysics.CollisionAPI) for p in subtree):
        raise ValueError("missing static collision geometry")
    for prim in subtree + ancestors:
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI) or (
            prim.HasAPI(UsdPhysics.RigidBodyAPI)
            and UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get() is not False
        ):
            raise ValueError("basket contains a simulated body")
        xform = UsdGeom.Xformable(prim)
        if xform and xform.TransformMightBeTimeVarying():
            raise ValueError("animated basket transform")
    rot, pos = _rigid_world(stage, path)
    return np.r_[pos, rot.as_quat()]


def socket_contours(stage, root):
    # Identify the asset's actual perforated plate. Compute each aperture from
    # its visible mid-thickness cross-section in the base link's rigid frame.
    path = root + "/E_part_01_39/P_6ae187f8ffadf82"
    triangles = visible_mesh(stage, path)
    rp, pp = _rigid_world(stage, path)
    rb, pb = _rigid_world(stage, root)
    plate = rb.inv().apply(rp.apply(triangles.reshape(-1, 3)) + (pp - pb) * 1000).reshape(-1, 3, 3)
    low, high = plate[:, :, 2].min(), plate[:, :, 2].max()
    height = float((low + high) / 2)
    holes = _openings(plate, height)
    if len(holes) != 4 or any(not h.is_valid or h.area <= 0 for h in holes):
        raise ValueError(f"expected four visible plate apertures, observed {len(holes)}")
    return height, holes


def seat_at_plane(vertices, faces, height, holes):
    from shapely.geometry import MultiPoint

    z = vertices[:, 2]
    low, high = float(z.min()), float(z.max())
    result = {"socket_id": None, "inside": False, "shell_min_z_mm": low, "shell_max_z_mm": high}
    if low >= height:
        return result
    if high <= height:
        # A submerged shell does not intersect the aperture plane; its socket
        # membership requires a verified cavity profile below this height.
        result["inside"] = None
        return result
    segments = _segments(vertices[faces], height)
    if not len(segments):
        result["inside"] = None
        return result
    shell = MultiPoint(segments.reshape(-1, 2)).convex_hull
    contained = [i for i, hole in enumerate(holes) if hole.covers(shell)]
    if len(contained) == 1:
        idx = contained[0]
        result.update(
            socket_id=f"socket_{idx}",
            inside=True,
            section_clearance_mm=float(holes[idx].boundary.distance(shell)),
        )
    elif any(hole.intersects(shell) for hole in holes):
        result["inside"] = None  # The measured section straddles a lip.
    return result
