"""M10 collider settings for the digit 3 asset (category "number", model 13) in arrange_largest_number.

Made and tested on evaluation seed 0, layout 29. The caller checks the task and the asset file and passes the fully
composed rigid asset before its PhysX collision shapes are cooked.
"""

def apply(root, *, mass_kg=None, speculative=False, decompose=True):
    """Set only the requested pre-cook attributes and return a scoped readback."""
    import math
    import re

    from pxr import PhysxSchema, UsdGeom, UsdPhysics

    # Model 13 of the category "number" (the digit 3 asset); the caller has checked the asset file.
    if re.fullmatch(r"number_13_\d+", root.GetName()) is None:
        return {}
    if mass_kg is not None and (not math.isfinite(mass_kg) or mass_kg <= 0):
        raise ValueError(f"Invalid layout mass for digit 3: {mass_kg}")
    collider = root.GetStage().GetPrimAtPath(root.GetPath().AppendPath("collision/model"))
    if not collider or not collider.IsA(UsdGeom.Mesh) or not collider.HasAPI(UsdPhysics.CollisionAPI):
        raise ValueError(f"Missing digit 3 collision mesh under {root.GetPath()}")
    changes = []
    if mass_kg is not None:
        changes.append((UsdPhysics.MassAPI.Apply(root).GetMassAttr(), mass_kg))
    if speculative:
        body = PhysxSchema.PhysxRigidBodyAPI.Apply(root)
        changes.append((body.GetEnableSpeculativeCCDAttr(), True))
    if decompose:
        mesh_collision = UsdPhysics.MeshCollisionAPI.Apply(collider)
        decomp = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(collider)
        changes.extend((
            (mesh_collision.GetApproximationAttr(), "convexDecomposition"),
            (decomp.GetHullVertexLimitAttr(), 64),
            (decomp.GetMaxConvexHullsAttr(), 32),
            (decomp.GetMinThicknessAttr(), 0.0005),
        ))
    before = {attr.GetName(): attr.Get() for attr, _ in changes}
    for attr, value in changes:
        if not attr.Set(value):
            raise RuntimeError(f"Failed to set {attr.GetPath()}")
    return {
        "collider": str(collider.GetPath()),
        "before": before,
        "after": {attr.GetName(): attr.Get() for attr, _ in changes},
    }
