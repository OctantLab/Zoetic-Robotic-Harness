"""Correct the B601 right fingers and dustpan surfaces for the CPU sweep scene."""
import hashlib
import math
import os
from pathlib import Path
import uuid


_PAN_PATH = "/World/envs/env_0/rigid/broom_shovel/broom_shovel_0_1"
_PAN_ASSET_SHA256 = "d0a7c11437705ab739d8fbc9e580a35f754126176f77776d5ed706171b221218"
# Native CPU readback from the stock shape. Changing the surface representation
# must not change the original tray's mass distribution or lever arm.
_PAN_COM = (-0.00016253694775514305, -0.02584693394601345, -0.009795153513550758)
_PAN_AXES_XYZW = (0.07811139523983002, 0.0015481531154364347, 0.002341761952266097, 0.9969407320022583)
_PAN_MOMENTS = (0.0007328541384809292, 0.0004223830267693659, 0.0011201616507317473)


def _mesh(prim):
    from pxr import UsdGeom, UsdPhysics

    if (not prim or not prim.IsA(UsdGeom.Mesh)
            or not prim.HasAPI(UsdPhysics.CollisionAPI)
            or UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
            not in ("convexDecomposition", "sdf")):
        raise ValueError(f"Expected the original collision mesh at {prim}")
    return prim


def _surface(prim, contact_m, rest_m):
    from pxr import PhysxSchema, UsdPhysics

    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("sdf")
    PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(prim).CreateSdfResolutionAttr(256)
    collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    collision.CreateContactOffsetAttr(contact_m)
    collision.CreateRestOffsetAttr(rest_m)
    return {"path": str(prim.GetPath()), "approximation": "sdf", "resolution": 256,
            "contact_offset_m": contact_m, "rest_offset_m": rest_m}


def apply_robot(stage):
    """Match the two guide meshes on the right B601 before PhysX creates them."""
    from pxr import Usd, UsdGeom, UsdPhysics

    root = stage.GetPrimAtPath("/World/envs/env_0/robot1/Geometry")
    if (not root or not root.HasAPI(UsdPhysics.ArticulationRootAPI)
            or abs(UsdGeom.GetStageMetersPerUnit(stage) - 1.0) > 1e-9):
        raise ValueError("Expected the right B601 in a metre stage")
    fingers = []
    for side in ("left", "right"):
        name = f"gripper_{side}"
        parent = root.GetChild(name).GetChild(name)
        mesh = _mesh(parent.GetChild(name))
        if UsdGeom.Imageable(mesh).ComputePurpose() != UsdGeom.Tokens.guide:
            raise ValueError(f"Expected B601 guide geometry at {mesh.GetPath()}")
        fingers.append((parent, name))
    result = []
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        for parent, name in fingers:
            if parent.IsInstance():
                parent.SetInstanceable(False)
            result.append(_surface(parent.GetChild(name), 0.00070, 0.00035))
    return result


def _pan(root, mass_kg):
    from pxr import Gf, UsdPhysics

    if not math.isclose(mass_kg, 0.15, rel_tol=1e-6):
        raise ValueError(f"The calibrated dustpan mass is 0.15 kg, received {mass_kg}")
    mesh = _mesh(root.GetChild("collision").GetChild("model"))
    attrs = UsdPhysics.MassAPI.Apply(root)
    attrs.CreateMassAttr(mass_kg)
    attrs.CreateCenterOfMassAttr(Gf.Vec3f(*_PAN_COM))
    attrs.CreatePrincipalAxesAttr(Gf.Quatf(_PAN_AXES_XYZW[3], Gf.Vec3f(*_PAN_AXES_XYZW[:3])))
    attrs.CreateDiagonalInertiaAttr(Gf.Vec3f(*_PAN_MOMENTS))
    return {**_surface(mesh, 0.00095, 0.0), "mass_kg": mass_kg,
            "center_of_mass_m": _PAN_COM, "principal_axes_xyzw": _PAN_AXES_XYZW,
            "principal_moments_kg_m2": _PAN_MOMENTS}


def write_pan_layer(source_usd, output_usd, mass_kg):
    """Reference the frozen pan, creating an isolated asset before rigid-body spawn."""
    from pxr import Usd, UsdGeom, UsdPhysics

    source = Path(source_usd).resolve(strict=True)
    target = Path(output_usd).absolute()
    if target.resolve() == source or target.suffix != ".usdc":
        raise ValueError("The dustpan override requires a separate .usdc file")
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != _PAN_ASSET_SHA256:
            raise ValueError("Dustpan geometry differs from the checked CPU asset")
    original = Usd.Stage.Open(str(source))
    if not original.GetDefaultPrim() or abs(UsdGeom.GetStageMetersPerUnit(original) - 1.0) > 1e-9:
        raise ValueError("Expected the metre-scale dustpan with a default prim")
    tmp = target.with_name(f".{target.stem}-{uuid.uuid4().hex}.usdc")
    try:
        stage = Usd.Stage.CreateNew(str(tmp))
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(original))
        UsdPhysics.SetStageKilogramsPerUnit(stage, UsdPhysics.GetStageKilogramsPerUnit(original))
        root = stage.DefinePrim(original.GetDefaultPrim().GetPath())
        root.GetReferences().AddReference(str(source))
        stage.SetDefaultPrim(root)
        result = _pan(root, mass_kg)
        if not stage.GetRootLayer().Save():
            raise RuntimeError(f"Could not save {target}")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return {**result, "source_sha256": _PAN_ASSET_SHA256, "layer": str(target)}


def apply(stage):
    """Use on a fully composed layout-27 scene for host-only short replays."""
    from pxr import Usd

    pan = stage.GetPrimAtPath(_PAN_PATH)
    if not pan:
        raise ValueError(f"Missing dustpan {_PAN_PATH}")
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        return {"fingers": apply_robot(stage), "pan": _pan(pan, 0.15)}
