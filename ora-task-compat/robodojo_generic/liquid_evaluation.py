"""Private fluid containment for pour_liquid_into_cup, in the live vessel frames."""
from functools import wraps

import numpy as np


from liquid_cuda_runtime import install_cuda_fluid


def visible_mesh(stage, root):
    from pxr import Usd, UsdGeom
    from truth_tools import _triangles
    cache = UsdGeom.XformCache()
    inverse = np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(root)))
    parts = []
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        image = UsdGeom.Imageable(prim)
        if image.ComputeVisibility() == 'invisible' or image.ComputePurpose() not in ('default', 'render'):
            continue
        mesh = UsdGeom.Mesh(prim)
        mat = np.asarray(cache.GetLocalToWorldTransform(prim)) @ inverse
        vertices = np.asarray(mesh.GetPointsAttr().Get()) @ mat[:3, :3] + mat[3, :3]
        faces = _triangles(mesh.GetFaceVertexCountsAttr().Get(), mesh.GetFaceVertexIndicesAttr().Get())
        parts.append(vertices[faces])
    return np.concatenate(parts)


def holes_at_height(tri, z):
    """Horizontal cuts of the visible vessel wall. Interior rings bound empty cavities."""
    from shapely import polygonize, multilinestrings
    from shapely.geometry import Polygon
    zz = tri[:, :, 2]
    selected = tri[(zz.min(1) < z) & (zz.max(1) > z)]
    if not len(selected):
        return []
    end = np.roll(selected, -1, axis=1)
    a = selected[(selected[:, :, 2] > z) != (end[:, :, 2] > z)]
    b = end[(selected[:, :, 2] > z) != (end[:, :, 2] > z)]
    xy = a[:, :2] + (b[:, :2] - a[:, :2]) * ((z - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None]
    segments = np.round(xy.reshape(-1, 2, 2), 7)
    segments = segments[np.any(segments[:, 0] != segments[:, 1], axis=1)]
    if not len(segments):
        return []
    polys = polygonize(multilinestrings(segments).geoms).geoms
    return [Polygon(ring) for poly in polys for ring in poly.interiors]


class Vessel:
    """Follow the central cavity downwards from its mouth, ignoring disconnected voids."""
    def __init__(self, triangles, pitch=.0005):
        tri = np.asarray(triangles, dtype=float)
        self.pitch = pitch
        self.bottom = float(tri[:, :, 2].min())
        count = int(np.ceil((tri[:, :, 2].max() - self.bottom) / pitch))
        self.slices = {}
        previous = None
        for k in reversed(range(count)):
            rings = holes_at_height(tri, self.bottom + (k + .500013) * pitch)
            if previous is None:
                if not rings:
                    continue
                chosen = max(rings, key=lambda r: r.area)
            else:
                rings = [r for r in rings if r.intersects(previous)]
                if not rings:
                    break
                chosen = max(rings, key=lambda r: r.intersection(previous).area)
            self.slices[k] = previous = chosen
        if not self.slices:
            raise ValueError('No connected vessel cavity resolved from the visible mesh')

    def classify(self, xyz):
        """1 inside adjoining cavity sections, -1 near a section boundary, 0 outside."""
        from shapely import contains_xy
        xyz = np.asarray(xyz)
        lower = np.floor((xyz[:, 2] - self.bottom) / self.pitch - .500013).astype(int)
        state = np.zeros(len(xyz), np.int8)
        for k in np.unique(lower):
            idx = np.flatnonzero(lower == k)
            a, b = self.slices.get(k), self.slices.get(k + 1)
            if a is None and b is None:
                continue
            x, y = xyz[idx, 0], xyz[idx, 1]
            left = contains_xy(a, x, y) if a is not None else np.zeros(len(idx), bool)
            right = contains_xy(b, x, y) if b is not None else np.zeros(len(idx), bool)
            state[idx[left & right]] = 1
            state[idx[left ^ right]] = -1
        return state


def evaluate(session):
    from liquid_cuda_runtime import particle_input_status
    source_status = particle_input_status(session)
    if not source_status['available']:
        return dict(available=False, cup=None, bottle=None, outside_both=None, unresolved=None,
                    cup_fraction_all=None, particle_input=source_status)
    from pxr import UsdGeom
    from scipy.spatial.transform import Rotation
    from bottle_cavity import BottleCavity
    lm = session.environment.scene_manager.layout_manager

    def live(label):
        return lm.get_scene_object(0, lm.get_instance_name(0, label))

    wine = live('wine')
    inst = wine.point_instancer
    pts = np.asarray(inst.GetPositionsAttr().Get())
    if pts.ndim != 2 or pts.shape[1] != 3 or not len(pts) or not np.isfinite(pts).all():
        raise ValueError('Fluid particle positions unavailable')
    stage = inst.GetPrim().GetStage()
    if not np.isclose(UsdGeom.GetStageMetersPerUnit(stage), 1.0):
        raise ValueError('Unsupported stage length units for metric fluid containment')
    transform_cache = UsdGeom.XformCache()
    matrix = np.asarray(transform_cache.GetLocalToWorldTransform(inst.GetPrim()))
    world = pts @ matrix[:3, :3] + matrix[3, :3]
    states = {}
    for label in ('cup', 'bottle'):
        body = live(label)
        root = stage.GetPrimAtPath(body.prim_path)
        linear = np.asarray(transform_cache.GetLocalToWorldTransform(root))[:3, :3]
        if not np.allclose(linear @ linear.T, np.eye(3), atol=1e-5) or np.linalg.det(linear) <= 0:
            raise ValueError(f'Unsupported non-rigid world transform for {label}')
        tri = visible_mesh(stage, root)
        pos, quat = lm.get_instance_pose(env_idx=0, label=label, relative=False)
        if hasattr(pos, 'detach'):
            pos, quat = pos.detach().cpu().numpy(), quat.detach().cpu().numpy()
        local = Rotation.from_quat(np.roll(quat, -1)).inv().apply(world - pos)
        cavity = BottleCavity(tri) if label == 'bottle' else Vessel(tri)
        states[label] = cavity.classify(local)
    cup, bottle = states['cup'], states['bottle']
    inside = int(np.sum((cup == 1) & (bottle == 0)))
    residual = int(np.sum((bottle == 1) & (cup == 0)))
    outside = int(np.sum((cup == 0) & (bottle == 0)))
    unknown = len(pts) - inside - residual - outside
    return dict(available=True, particle_input=source_status, total=len(pts), cup=inside, bottle=residual,
                outside_both=outside, unresolved=unknown, cup_fraction_all=inside / len(pts),
                denominator='all recorded particle centers',
                outside_scope='outside both cavities, including airborne, spilled, and vessel material',
                unresolved_scope='near a cavity boundary, no bottle wall ray hit, or inside both vessels',
                method='visible_cup_slices_and_bottle_centerline_v2',
                frame='PointInstancer local to stage world; inverse live rigid-body world pose for each vessel',
                cavity_slice_pitch_m=.0005, bottle_boundary_tolerance_m=BottleCavity.tolerance,
                physics_device=session.config['physics_device'])
