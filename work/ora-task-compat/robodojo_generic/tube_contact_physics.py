"""CPU contact corrections for the original RoboDojo test_tube/00002. Author before body creation."""
import hashlib
import os
from pathlib import Path
import uuid

import numpy as np
from scipy.spatial import ConvexHull
from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics, Vt


def tip_polygon(visible_points_m):
    """Recover the original flat outer foot polygon in asset-local XZ coordinates."""
    vertices = np.asarray(visible_points_m, dtype=float)
    floor = float(vertices[:, 1].min())
    bottom = vertices[vertices[:, 1] < floor + 1e-6]
    ring = np.unique(bottom[:, [0, 2]].round(8), axis=0)
    perimeter = ring[ConvexHull(ring).vertices]
    if not 34 <= len(perimeter) <= 40 or abs(floor) > 1e-5:
        raise ValueError('Unrecognized test-tube bottom ring')
    radii = np.linalg.norm(perimeter, axis=1)
    if radii.min() < .00481 or radii.max() > .00483:
        raise ValueError('Unsupported test-tube foot dimensions')
    return perimeter, floor


def _wall_ring(vertices):
    # On this specific asset, the straight 36-sided outer cylinder starts at y=15.8802 mm.
    ring = vertices[(np.abs(vertices[:, 1] - .0158802) < 1e-6)
                    & (np.linalg.norm(vertices[:, [0, 2]], axis=1) > .0135)]
    outline = np.unique(ring[:, [0, 2]].round(8), axis=0)
    outline = outline[ConvexHull(outline).vertices]
    if len(outline) != 36 or np.max(np.abs(np.linalg.norm(outline, axis=1) - .01397)) > 1e-7:
        raise ValueError("Unexpected original tube wall profile")
    return outline


def _prism(stage, root, name, outline, heights, radial):
    """Normalize each prism on three local axes to avoid minimum-thickness expansion when cooking."""
    vertices = np.array([[x, y, z] for y in heights for x, z in outline])
    radial = radial / np.linalg.norm(radial)
    axes = np.array([[radial[1], 0, -radial[0]], [0, 1, 0], [radial[0], 0, radial[1]]])
    local = vertices @ axes.T
    size = np.ptp(local, axis=0)
    center = (local.max(0) + local.min(0)) / 2
    normalized = (local - center) / size
    matrix = np.eye(4)
    matrix[:3, :3] = size[:, None] * axes
    matrix[3, :3] = center @ axes

    mesh = UsdGeom.Mesh.Define(stage, root.GetPath().AppendChild(name))
    n = len(outline)
    faces = [list(range(n)), list(range(2*n-1, n-1, -1))]
    faces.extend([i, i+n, (i+1)%n+n, (i+1)%n] for i in range(n))
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*v) for v in normalized]))
    mesh.CreateFaceVertexCountsAttr([len(face) for face in faces])
    mesh.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
    mesh.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    mesh.AddTransformOp().Set(Gf.Matrix4d(*matrix.reshape(-1)))
    prim = mesh.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
    # These shapes cover material already included in the original mass properties.
    UsdPhysics.MassAPI.Apply(prim).CreateDensityAttr(1e-8)


def _add_shapes(stage, root):
    visual = root.GetChild('visual').GetChild('model').GetChild('centrifuge_tube_50ml_body_001')
    transform = UsdGeom.XformCache()
    matrix = (np.asarray(transform.GetLocalToWorldTransform(visual))
              @ np.linalg.inv(np.asarray(transform.GetLocalToWorldTransform(root))))
    vertices = np.asarray(UsdGeom.Mesh(visual).GetPointsAttr().Get()) @ matrix[:3, :3] + matrix[3, :3]
    foot, floor = tip_polygon(vertices)
    wall = _wall_ring(vertices)
    if len(foot) != len(wall) or len(foot) != 36:
        raise ValueError("Unexpected tube outline")
    for sector in range(12):
        indices = (np.arange(4) + sector*3) % 36
        arc = foot[indices]
        _prism(stage, root, f"tube_foot_sector_{sector:02}", np.vstack((arc, [[0., 0.]])),
               (floor, floor + .001), arc[0] + arc[-1])
        arc = wall[indices]
        inner = arc[[3, 0]] * (1 - .00022 / .01397)
        _prism(stage, root, f"tube_wall_sector_{sector:02}", np.vstack((arc, inner)),
               (.016, .095), arc[0] + arc[-1])
    return dict(foot_sectors=12, wall_sectors=12, source_ring_vertices=36,
                foot_height_m=.001, visible_foot_y_m=floor, wall_height_band_m=[.016, .095])


SOURCE_SHA256 = 'e7ef90e9bf1fa1db63359c5317d6bd990dcb3475576478741fead8f6977e004e'


def write_layer(source, target, *, speculative=True, position_iterations=32):
    """Write a run-owned clone referring to the original sealed asset before PhysX constructs the body."""
    source = Path(source).resolve(strict=True)
    target = Path(target)
    if target.suffix != '.usdc' or source == target.resolve():
        raise ValueError('A separate per-run USDC output is required')
    with source.open('rb') as fh:
        if hashlib.file_digest(fh, 'sha256').hexdigest() != SOURCE_SHA256:
            raise ValueError('Tube contact correction is defined only for the verified test_tube/00002 geometry')
    if type(position_iterations) is not int or not 0 <= position_iterations <= 255:
        raise ValueError('Invalid number of PhysX position iterations')
    asset = Usd.Stage.Open(str(source))
    prim = asset.GetDefaultPrim()
    temp = target.with_name(f'.{target.stem}-{uuid.uuid4().hex}.usdc')
    try:
        stage = Usd.Stage.CreateNew(str(temp))
        UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(asset))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(asset))
        UsdPhysics.SetStageKilogramsPerUnit(stage, UsdPhysics.GetStageKilogramsPerUnit(asset))
        root = stage.DefinePrim(prim.GetPath())
        root.GetReferences().AddReference(str(source))
        stage.SetDefaultPrim(root)
        receipt = _add_shapes(stage, root)
        rigid = PhysxSchema.PhysxRigidBodyAPI.Apply(root)
        if speculative:
            rigid.CreateEnableSpeculativeCCDAttr(True)
        if position_iterations:
            rigid.CreateSolverPositionIterationCountAttr(position_iterations)
        receipt.update(source=str(source), sha256=SOURCE_SHA256, asset_override=str(target),
                       speculative_ccd=bool(speculative), position_iterations=position_iterations)
        if not stage.GetRootLayer().Save():
            raise RuntimeError(f'Failed to write the corrected collision asset {target}')
        os.replace(temp, target)
        return receipt
    finally:
        if temp.exists():
            temp.unlink()
