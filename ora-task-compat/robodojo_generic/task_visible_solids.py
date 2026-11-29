"""Host-only measurements on current USD meshes, in a named object's rigid frame (mm)."""

import hashlib

import numpy as np
import shapely
from scipy.spatial.transform import Rotation
from shapely.geometry import Polygon

from tube_evaluation import Surface, _segments, pose, visible_mesh

# All geometry arithmetic is in millimetres. Only transverse crossings well above
# floating-point noise are classified as material interference.
EPS_MM = 1e-4


class Mesh(Surface):
    def __init__(self, triangles):
        triangles = np.ascontiguousarray(triangles, dtype=float)
        if (
            triangles.ndim != 3
            or triangles.shape[1:] != (3, 3)
            or not len(triangles)
            or not np.isfinite(triangles).all()
        ):
            raise ValueError("missing or nonfinite visible mesh")
        super().__init__(triangles)
        self.triangles = self.vertices[self.faces]


class Placed:
    def __init__(self, mesh, rotation, position):
        import hppfcl

        self.mesh = mesh
        self.rotation = rotation
        self.position = np.asarray(position, dtype=float)
        if self.position.shape != (3,) or not np.isfinite(self.position).all():
            raise ValueError("missing finite rigid-body position")
        self.vertices = rotation.apply(mesh.vertices) + self.position
        self.triangles = self.vertices[mesh.faces]
        self.low = self.vertices.min(0)
        self.high = self.vertices.max(0)
        self.object = hppfcl.CollisionObject(
            mesh.bvh, hppfcl.Transform3f(rotation.as_matrix(), self.position)
        )


def read_scene(session, pivot, labels):
    import omni.usd

    stage = omni.usd.get_context().get_stage()
    manager = session.environment.scene_manager.layout_manager
    records = {
        row.get("label"): row
        for group in manager.object_records_by_type.values()
        for row in group.layout_records_by_env[0]
    }
    shapes, poses, cache = {}, {}, {}
    for label in (pivot, *labels):
        triangles = visible_mesh(stage, records[label]["prim_path"])
        digest = hashlib.sha256(triangles.tobytes()).digest()
        if digest not in cache:
            cache[digest] = Mesh(triangles)
        shapes[label] = cache[digest]
        transform = manager.get_instance_pose(0, label=label)
        if transform is None or any(part is None for part in transform):
            raise ValueError(f"{label}: missing rigid-body pose")
        poses[label] = pose(*transform)
    base, origin = poses[pivot]
    placed = {
        k: Placed(
            shapes[k], base.inv() * poses[k][0], base.inv().apply(poses[k][1] - origin)
        )
        for k in labels
    }
    name = manager.get_instance_name(0, label=pivot)
    info = manager.get_instance_metadata(0, inst_name=name)
    return Placed(shapes[pivot], Rotation.identity(), np.zeros(3)), placed, info


def contours(triangles, height):
    """Enumerate bounded faces of a horizontal cut. A centre enclosed by a hole alone is not material."""
    segments = np.round(_segments(triangles, height), decimals=5)
    segments = segments[np.any(segments[:, 0] != segments[:, 1], axis=1)]
    if not len(segments):
        return []
    edges = shapely.get_parts(shapely.union_all(shapely.linestrings(segments)))
    return [
        p for p in shapely.get_parts(shapely.polygonize(edges)) if p.area > EPS_MM**2
    ]


def openings(triangles, height):
    return [
        Polygon(ring) for face in contours(triangles, height) for ring in face.interiors
    ]


def solid_section(triangles, height):
    """Even/odd filling of closed contours, retaining holes in a solid ring."""
    faces = contours(triangles, height)
    shells = [Polygon(f.exterior) for f in faces]
    return shapely.union_all(
        [
            f
            for f in faces
            if sum(s.covers(f.representative_point()) for s in shells) % 2
        ]
    )


def _transverse(a, b):
    """Prove interior-of-triangle intersections along a nonzero common segment."""
    normals = np.array([np.cross(t[1] - t[0], t[2] - t[0]) for t in (a, b)])
    lengths = np.linalg.norm(normals, axis=1)
    if min(lengths) < 1e-12:
        return False
    normals /= lengths[:, None]
    axis = np.cross(*normals)
    length = np.linalg.norm(axis)
    if length < 1e-9:
        return False
    axis /= length
    intervals = []
    for tri, other, normal in ((a, b, normals[1]), (b, a, normals[0])):
        signed = (tri - other[0]) @ normal
        if signed.min() >= -EPS_MM or signed.max() <= EPS_MM:
            return False
        points = []
        for i in range(3):
            j = (i + 1) % 3
            if abs(signed[i]) < 1e-10:
                points.append(tri[i] @ axis)
            if signed[i] * signed[j] < 0:
                u = signed[i] / (signed[i] - signed[j])
                points.append((tri[i] + u * (tri[j] - tri[i])) @ axis)
        if len(points) < 2:
            return False
        intervals.append((min(points), max(points)))
    return min(x[1] for x in intervals) - max(x[0] for x in intervals) > EPS_MM


def relation(a, b, *, solid_slices=False):
    """Return separated, intersecting, or unresolved_contact; touching alone does not prove intrusion."""
    import hppfcl

    widths = np.minimum(a.high, b.high) - np.maximum(a.low, b.low)
    if (widths < -EPS_MM).any():
        return "separated"
    req = hppfcl.CollisionRequest()
    req.num_max_contacts = 32
    req.enable_contact = True
    hit = hppfcl.CollisionResult()
    collided = hppfcl.collide(a.object, b.object, req, hit)
    if collided:
        for contact in hit.getContacts():
            if (
                contact.b1 >= 0
                and contact.b2 >= 0
                and _transverse(a.triangles[contact.b1], b.triangles[contact.b2])
            ):
                return "intersecting"
    if solid_slices and min(widths) > EPS_MM:
        z0 = max(a.low[2], b.low[2])
        for fraction in (0.371, 0.619):
            z = z0 + fraction * widths[2]
            common = solid_section(a.triangles, z).intersection(
                solid_section(b.triangles, z)
            )
            if not common.is_empty and not common.buffer(-EPS_MM).is_empty:
                return "intersecting"
    return "unresolved_contact" if collided else "separated"


def unavailable(method, message):
    return dict(
        method=method,
        available=False,
        passed=None,
        status="unavailable",
        reason=str(message),
        shown_to_model=False,
        physical_support_assessed=False,
    )
