"""Build a per-run USD override for a RoboDojo egg before its rigid body is created."""
import math
import os
from pathlib import Path
import uuid


def _add_shell_contacts(root, profile, mass_kg, material=(0.6, 1.5, 0.0)):
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade
    original = root.GetChild("collision")
    if not original or not original.HasAPI(UsdPhysics.CollisionAPI):
        raise ValueError(f"Missing source egg collider at {root.GetPath()}")
    group = UsdGeom.Xform.Define(root.GetStage(), root.GetPath().AppendChild("ShellContact"))
    group.CreatePurposeAttr(UsdGeom.Tokens.guide)
    group.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    static, dynamic, restitution = material
    if not all(math.isfinite(x) and x >= 0 for x in material) or restitution > 1:
        raise ValueError("The egg requires finite non-negative friction and restitution in [0, 1]")
    contact_material = UsdShade.Material.Define(root.GetStage(), root.GetPath().AppendChild("ShellPhysicsMaterial"))
    properties = UsdPhysics.MaterialAPI.Apply(contact_material.GetPrim())
    properties.CreateStaticFrictionAttr(static)
    properties.CreateDynamicFrictionAttr(dynamic)
    properties.CreateRestitutionAttr(restitution)
    for index, (center, radius) in enumerate(zip(profile["centers_m"], profile["radii_m"], strict=True)):
        shape = UsdGeom.Sphere.Define(root.GetStage(), group.GetPath().AppendChild(f"Sphere_{index:02d}"))
        shape.CreateRadiusAttr(radius)
        UsdGeom.Xformable(shape).AddTranslateOp().Set(Gf.Vec3d(*center))
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim()).CreateCollisionEnabledAttr(True)
        UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(
            contact_material, UsdShade.Tokens.strongerThanDescendants, "physics"
        )
    if UsdGeom.Imageable(original).ComputeVisibility() != UsdGeom.Tokens.invisible:
        raise ValueError("The replaced egg collider must be separate from the visible shell")
    # An inactive collider has no native PhysX shape. Merely disabling collision
    # leaves the original convex mesh in the rigid body's native shape list.
    original.SetActive(False)
    # Counting all overlapping balls as mass would count the same interior many times.
    # Use the homogeneous inertia of the same closed visible shell at the layout mass.
    mass = UsdPhysics.MassAPI.Apply(root)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*profile["shell_centroid_m"]))
    moments = [mass_kg * x for x in profile["principal_inertia_per_kg_m2"]]
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*moments))
    q = profile["principal_axes_wxyz"]
    mass.CreatePrincipalAxesAttr(Gf.Quatf(q[0], Gf.Vec3f(*q[1:])))
    return {"group": str(group.GetPath()), "spheres": len(profile["radii_m"]),
            "contact_material": [static, dynamic, restitution],
            "shell_volume_m3": profile["shell_volume_m3"], "principal_inertia_kg_m2": moments}


def write_asset_layer(source_usd, output_usd, mass_kg, *, refine_shell, match_mass, material=(0.6, 1.5, 0.0)):
    """Reference the unmodified egg asset. Apply the requested physical corrections before spawn."""
    import hashlib
    import json
    from pxr import Usd, UsdGeom, UsdPhysics

    source = Path(source_usd).resolve(strict=True)
    target = Path(output_usd).absolute()
    if target.resolve() == source or target.suffix != ".usdc":
        raise ValueError("A separate per-run .usdc asset layer is required")
    if not (refine_shell or match_mass):
        raise ValueError("No egg correction was selected")
    if not math.isfinite(mass_kg) or mass_kg <= 0:
        raise ValueError("The layout must declare a positive finite mass")
    profile = json.loads(Path(__file__).with_name("egg_contact_profile.json").read_text())
    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != profile["source_sha256"]:
            raise ValueError("The checked egg geometry differs from this asset")
    if refine_shell and not match_mass:
        raise ValueError("A compound egg requires the layout mass and a single shell inertia")
    reference = Usd.Stage.Open(str(source))
    base = reference.GetDefaultPrim()
    if not base:
        raise ValueError("The egg asset has no default prim")
    tmp = target.with_name(f".{target.stem}-{uuid.uuid4().hex}.usdc")
    result = {"source": str(source), "override": str(target)}
    try:
        stage = Usd.Stage.CreateNew(str(tmp))
        UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(reference))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(reference))
        UsdPhysics.SetStageKilogramsPerUnit(stage, UsdPhysics.GetStageKilogramsPerUnit(reference))
        root = stage.DefinePrim(base.GetPath())
        root.GetReferences().AddReference(str(source))
        stage.SetDefaultPrim(root)
        if match_mass:
            inertia = root.GetAttribute("physics:diagonalInertia")
            if inertia and inertia.HasAuthoredValueOpinion():
                raise ValueError("The egg asset already declares an explicit inertia")
            UsdPhysics.MassAPI.Apply(root).CreateMassAttr(float(mass_kg))
            result["mass_kg_before_physics_creation"] = float(mass_kg)
        if refine_shell:
            result["shell"] = _add_shell_contacts(root, profile, mass_kg, material)
        stage.GetRootLayer().Save()
        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink()
    return result
