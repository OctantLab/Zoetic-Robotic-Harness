"""Session-layer B601 finger collision settings for the layout-26 egg pressure test."""
_ROBOTS = ("/World/envs/env_0/robot0", "/World/envs/env_0/robot1")


def apply(stage, *, robot_paths=_ROBOTS):
    """Prepare both fingers on each requested B601 before creating native physics."""
    from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics

    robots = tuple(robot_paths)
    if not robots or len(robots) != len(set(robots)) or set(robots) - set(_ROBOTS):
        raise ValueError(f"Invalid B601 robot paths {robots!r}")
    if abs(UsdGeom.GetStageMetersPerUnit(stage) - 1.0) > 1e-9:
        raise ValueError("B601 finger contact distances require a metre stage")

    # Check the entire requested assembly before changing instances or solver settings.
    fingers = []
    for robot in robots:
        articulation = stage.GetPrimAtPath(f"{robot}/Geometry")
        if not articulation or not articulation.HasAPI(UsdPhysics.ArticulationRootAPI):
            raise ValueError(f"Expected B601 articulation at {robot}/Geometry")
        for side in ("left", "right"):
            name = f"gripper_{side}"
            parent = f"{robot}/Geometry/{name}/{name}"
            path = f"{parent}/{name}"
            mesh = stage.GetPrimAtPath(path)
            if (
                not mesh
                or not mesh.IsA(UsdGeom.Mesh)
                or not mesh.HasAPI(UsdPhysics.CollisionAPI)
                or UsdGeom.Imageable(mesh).ComputePurpose() != UsdGeom.Tokens.guide
                or UsdPhysics.MeshCollisionAPI(mesh).GetApproximationAttr().Get()
                != "convexDecomposition"
            ):
                raise ValueError(f"Missing stock B601 finger collision geometry at {path}")
            fingers.append((parent, path))

    edited = []
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        # Solver iterations belong to the entire robot articulation, including both fingers.
        for robot in robots:
            art = PhysxSchema.PhysxArticulationAPI.Apply(stage.GetPrimAtPath(f"{robot}/Geometry"))
            art.CreateSolverPositionIterationCountAttr(80)
            art.CreateSolverVelocityIterationCountAttr(8)
        for parent, path in fingers:
            instance = stage.GetPrimAtPath(parent)
            if instance.IsInstance():
                instance.SetInstanceable(False)
            mesh = stage.GetPrimAtPath(path)
            cook = PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(mesh)
            cook.CreateShrinkWrapAttr(True)
            cook.CreateMinThicknessAttr(0.00015)
            cook.CreateErrorPercentageAttr(0.5)
            cook.CreateMaxConvexHullsAttr(128)
            cook.CreateVoxelResolutionAttr(500000)
            contact = PhysxSchema.PhysxCollisionAPI.Apply(mesh)
            contact.CreateContactOffsetAttr(0.00042)
            contact.CreateRestOffsetAttr(0.00030)
            edited.append({
                "path": path,
                "contact_offset_m": contact.GetContactOffsetAttr().Get(),
                "rest_offset_m": contact.GetRestOffsetAttr().Get(),
                "maximum_hulls": cook.GetMaxConvexHullsAttr().Get(),
                "voxel_resolution": cook.GetVoxelResolutionAttr().Get(),
                "robot_articulation_position_iterations": 80,
                "robot_articulation_velocity_iterations": 8,
            })
    return edited
