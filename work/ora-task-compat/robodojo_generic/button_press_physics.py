"""Fit the B601 finger and SpringButton contact surfaces on the published button layouts."""


def apply(stage):
    """Apply the physically replayed settings and return the ten edited shape paths."""
    return _fit_meshes(
        stage, surface_margin_m=0.00030, position_iterations=192, velocity_iterations=4
    )


def _fit_meshes(stage, *, surface_margin_m, position_iterations, velocity_iterations):
    """Fit the stock cap and B601 finger convex pieces to their visual meshes."""
    from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics

    changed = []
    sleeves = []
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        nodes = [
            p.GetPath()
            for p in stage.Traverse()
            if p.IsInstance()
            and any(
                str(p.GetPath()).endswith(f"/Geometry/{name}/{name}")
                for name in ("gripper_left", "gripper_right")
            )
        ]
        for path in nodes:
            stage.GetPrimAtPath(path).SetInstanceable(False)
        for p in stage.Traverse():
            path = str(p.GetPath())
            finger = any(
                path.endswith(f"/Geometry/{name}/{name}/{name}")
                for name in ("gripper_left", "gripper_right")
            )
            cap = "/articulation/SpringButton/" in path and "/E_button_01_13/" in path
            if "/articulation/SpringButton/" in path and p.HasAPI(
                UsdPhysics.ArticulationRootAPI
            ):
                art = PhysxSchema.PhysxArticulationAPI.Apply(p)
                art.CreateSolverPositionIterationCountAttr(position_iterations)
                art.CreateSolverVelocityIterationCountAttr(velocity_iterations)
            if cap and p.HasAPI(UsdPhysics.CollisionAPI) and surface_margin_m:
                PhysxSchema.PhysxCollisionAPI.Apply(p).CreateRestOffsetAttr(
                    surface_margin_m
                )
            if cap and p.GetName() == "Cylinder" and p.IsA(UsdGeom.Mesh):
                # Keep the stock solid interior inside the original central face,
                # including when the original visible cap is an open shell.
                face = p.GetParent().GetChild("P_457ecac1bfb05df0")
                top = max(v[2] for v in UsdGeom.Mesh(face).GetPointsAttr().Get())
                coords = UsdGeom.Mesh(p).GetPointsAttr().Get()
                dz = max(v[2] for v in coords)
                r = max((v[0] ** 2 + v[1] ** 2) ** 0.5 for v in coords)
                scale = p.GetAttribute("xformOp:scale")
                translation = p.GetAttribute("xformOp:translate")
                sz = scale.Get()
                zt = translation.Get()
                sz[0] = sz[1] = 0.015 / r
                zt[2] = top - 0.00002 - dz * sz[2]
                scale.Set(sz)
                translation.Set(zt)
                sleeves.append(path)
            if (
                not (finger or cap)
                or not p.IsA(UsdGeom.Mesh)
                or p.GetAttribute("physics:approximation").Get()
                != "convexDecomposition"
            ):
                continue
            c = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(p)
            c.CreateShrinkWrapAttr(True)
            c.CreateMinThicknessAttr(0.0002)
            c.CreateErrorPercentageAttr(1.0)
            c.CreateMaxConvexHullsAttr(64)
            changed.append(path)
    if len(changed) != 7:
        raise ValueError(f"Expected four fingers and three caps: {changed}")
    if len(sleeves) != 3:
        raise ValueError(sleeves)
    return changed + sleeves
