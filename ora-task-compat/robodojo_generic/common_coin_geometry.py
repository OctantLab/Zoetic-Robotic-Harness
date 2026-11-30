"""Host-only slot traversal on the actual bank mesh, in its instance frame."""

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from shapely.geometry import MultiPoint, Polygon, box
from shapely.ops import unary_union
import trimesh
import hppfcl

HOLD = 125


def _section(points, edges, z):
    a, b = points[edges[:, 0]], points[edges[:, 1]]
    cross = ((a[:, 2] < z) & (b[:, 2] > z)) | ((a[:, 2] > z) & (b[:, 2] < z))
    a, b = a[cross], b[cross]
    pts = a + (b - a) * ((z - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None]
    return np.vstack([points[np.abs(points[:, 2] - z) < 1e-10], pts])


def _bvh(verts, faces):
    m = hppfcl.BVHModelOBBRSS()
    m.beginModel(len(faces), len(verts))
    m.addVertices(np.ascontiguousarray(verts, dtype=float))
    m.addTriangles(np.ascontiguousarray(faces, dtype=np.int32))
    m.endModel()
    return m


def _bank_parts(item):
    # The calibrated 00000 shell has a single 48-edge rim. Refuse differing topology/scale.
    bank = trimesh.Trimesh(item["vertices"], item["faces"], process=True)
    bank.update_faces(bank.unique_faces())
    bank.update_faces(bank.nondegenerate_faces())
    edge = bank.edges_unique[np.bincount(bank.edges_unique_inverse) == 1]
    ids, degree = np.unique(edge, return_counts=True)
    rim = bank.vertices[ids]
    if (
        len(edge) != 48
        or not np.all(degree == 2)
        or not np.all((rim[:, 2] > 0.107) & (rim[:, 2] < 0.110))
    ):
        raise ValueError("unrecognized bank aperture topology or scale")
    half = len(bank.vertices)
    center = rim.mean(0)
    shell = trimesh.Trimesh(
        np.vstack([bank.vertices, center]),
        np.vstack([bank.faces, np.c_[edge, np.full(len(edge), half)]]),
        process=False,
    )
    shell.fix_normals()
    if not shell.is_volume or shell.body_count != 1 or shell.euler_number != 2:
        raise ValueError("rim cap did not form a single closed bank")
    # Clip every triangle above the bottom of the calibrated entry band.
    # The connected free footprint at the rim center is the usable aperture.
    floor, top = 0.102, 0.110
    tris = bank.triangles
    window = box(*(rim[:, :2].min(0) - 0.002), *(rim[:, :2].max(0) + 0.002))
    x0, y0, x1, y1 = window.bounds
    lo, hi = tris.min(1), tris.max(1)
    selected = tris[
        (hi[:, 2] >= floor)
        & (lo[:, 0] <= x1)
        & (hi[:, 0] >= x0)
        & (lo[:, 1] <= y1)
        & (hi[:, 1] >= y0)
    ]
    polygons = []
    for pts in selected:
        p = np.vstack(
            [
                pts[pts[:, 2] >= floor],
                _section(pts, np.array([[0, 1], [1, 2], [2, 0]]), floor),
            ]
        )
        if len(p) >= 3:
            shape = MultiPoint(p[:, :2]).convex_hull
            if shape.area > 1e-14:
                polygons.append(shape)
    free = window.difference(unary_union(polygons))
    holes = [
        g
        for g in getattr(free, "geoms", [free])
        if isinstance(g, Polygon)
        and g.area > 2e-7
        and not g.intersects(window.boundary)
    ]
    if len(holes) != 1:
        raise ValueError("could not identify one bounded slot")
    return shell, holes[0], floor, top


def verify_coin(rows, idx, meshes):
    names = ("coin0", "piggy_bank")
    poses = []
    for label in names:
        p = rows[:, [idx[label + "__" + k] for k in "xyz"]]
        q = rows[:, [idx[label + "__q" + k] for k in "xyzw"]]
        if not np.isfinite(p).all() or not np.isfinite(q).all():
            raise ValueError("nonfinite target pose")
        poses.append((p, Rotation.from_quat(q)))
    (pc, qc), (pb, qb) = poses
    rel = qb.inv()
    p = rel.apply(pc - pb)
    q = rel * qc
    v = np.unique(meshes["coin0"]["vertices"], axis=0)
    hull = ConvexHull(v)
    v = v[hull.vertices]
    hull = ConvexHull(v)
    edges = np.vstack(
        [
            hull.simplices[:, [0, 1]],
            hull.simplices[:, [1, 2]],
            hull.simplices[:, [2, 0]],
        ]
    )
    vs = np.einsum("tij,nj->tni", q.as_matrix(), v) + p[:, None, :]
    final = vs[-1]
    bank = meshes["piggy_bank"]["vertices"]
    if np.any(final.max(0) < bank.min(0)) or np.any(final.min(0) > bank.max(0)):
        return dict(
            passed=False,
            final_region="outside_visible_bank_bounds",
            continuous_passage=None,
        )
    shell, slot, low, high = _bank_parts(meshes["piggy_bank"])
    bank_obj = hppfcl.CollisionObject(_bvh(shell.vertices, shell.faces))
    coin_geom = _bvh(v, hull.simplices)
    radius = np.linalg.norm(v, axis=1).max()

    def region(i):
        obj = hppfcl.CollisionObject(
            coin_geom, hppfcl.Transform3f(q[i].as_matrix(), p[i])
        )
        if hppfcl.collide(
            obj, bank_obj, hppfcl.CollisionRequest(), hppfcl.CollisionResult()
        ):
            return "boundary", 0.0
        d = float(
            hppfcl.distance(
                obj, bank_obj, hppfcl.DistanceRequest(), hppfcl.DistanceResult()
            )
        )
        if not np.isfinite(d) or d <= 1e-7:
            return "boundary", 0.0
        return (
            "inside" if shell.contains(vs[i].mean(axis=0)[None])[0] else "outside"
        ), d

    state, dist = region(-1)
    out = dict(
        passed=None,
        final_region=state,
        final_surface_distance_mm=dist * 1000,
        continuous_passage=None,
        aperture_bounds_m=list(slot.bounds),
        band_m=[low, high],
        source="live visible triangles and relative object poses",
    )
    if state == "outside" or final[:, 2].max() >= high:
        return {**out, "passed": False}
    if state != "inside" or final[:, 2].max() >= low:
        return out
    ticks = rows[:, idx["step_idx"]]
    if len(rows) < HOLD or not np.all(np.diff(ticks) == 1):
        return out
    last_below = None
    start = None
    spans = False
    for i, verts in enumerate(vs):
        if verts[:, 2].min() > high:
            start = i
            spans = False
            last_below = None
            continue
        if start is None:
            if verts[:, 2].max() >= low:
                last_below = None
            continue
        if i == 0:
            continue
        # Bound all samples between successive poses under linear translation
        # and shortest-arc rotation. Clip their convex envelope to the entry band.
        bow = radius * (1 - np.cos((q[i] * q[i - 1].inv()).magnitude() / 2))
        both = np.vstack([vs[i - 1], verts])
        e = ConvexHull(both).simplices
        e = np.vstack([e[:, [0, 1]], e[:, [1, 2]], e[:, [2, 0]]])
        z0, z1 = low - bow, high + bow
        section = np.vstack(
            [
                both[(both[:, 2] >= z0) & (both[:, 2] <= z1)],
                _section(both, e, z0),
                _section(both, e, z1),
            ]
        )
        if len(section):
            footprint = MultiPoint(section[:, :2]).convex_hull
            if (
                not slot.covers(footprint)
                or slot.boundary.distance(footprint) + 1e-10 < bow
            ):
                start = None
                continue
        spans |= verts[:, 2].min() <= low and verts[:, 2].max() >= high
        if verts[:, 2].max() < low:
            if spans:
                last_below = i
                out["passage_step_range"] = [int(ticks[start]), int(ticks[i])]
            start = None
    if last_below is None:
        return out
    out["continuous_passage"] = True
    # Verify that no interval between entry and the final window left the shell.
    anchor = last_below
    reg, clearance = region(anchor)
    retained = 0
    for i in range(last_below, len(rows)):
        travel = (
            np.linalg.norm(p[i] - p[anchor])
            + radius * (q[i] * q[anchor].inv()).magnitude()
        )
        if travel >= clearance - 1e-7:
            reg, clearance = region(i)
            anchor = i
        if reg == "outside":
            return {**out, "passed": False, "exit_step": int(ticks[i])}
        retained = retained + 1 if reg == "inside" else 0
    return {
        **out,
        "retained_consecutive_samples": retained,
        "passed": True if retained >= HOLD else None,
    }
