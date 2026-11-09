"""Extract the production cell's exact vial as a reusable robot-free USD asset."""
import hashlib
import json
from pathlib import Path
from pxr import Usd, UsdGeom, UsdPhysics, Sdf, Gf

ROOT = Path(__file__).resolve().parents[2]
source = ROOT/'deliverables/b601-acrylic-cell-20261025/scene.usda'
destination = Path(__file__).parent/'scene-assets'
destination.mkdir(exist_ok=True)
stage = Usd.Stage.Open(str(source))
source_path = Sdf.Path('/World/Line/Conveyor/Vials/TableVial_0_0')
material_prefix = Sdf.Path('/World/Line/Conveyor/Materials')
flat = stage.Flatten()
out = Usd.Stage.CreateNew(str(destination/'production-vial.usdc'))
Sdf.CopySpec(flat, source_path, out.GetRootLayer(), '/Vial')
vial = out.GetPrimAtPath('/Vial')
out.SetDefaultPrim(vial)
UsdGeom.SetStageMetersPerUnit(out, 1.)
UsdGeom.SetStageUpAxis(out, UsdGeom.Tokens.z)
UsdGeom.Scope.Define(out, '/Vial/Looks')
materials = set()
for prim in list(Usd.PrimRange(vial)):
    for rel in prim.GetRelationships():
        targets = rel.GetTargets()
        for target in targets:
            if target.HasPrefix(material_prefix):
                materials.add(target.GetPrimPath())
        rel.SetTargets([t.ReplacePrefix(material_prefix, Sdf.Path('/Vial/Looks')) if t.HasPrefix(material_prefix) else t for t in targets])
for material in sorted(materials):
    Sdf.CopySpec(flat, material, out.GetRootLayer(), material.ReplacePrefix(material_prefix, Sdf.Path('/Vial/Looks')))
# Shader connections inside copied materials also refer to the old namespace.
for prim in Usd.PrimRange(vial):
    for attr in prim.GetAttributes():
        connections = attr.GetConnections()
        if connections:
            attr.SetConnections([p.ReplacePrefix(material_prefix, Sdf.Path('/Vial/Looks')) if p.HasPrefix(material_prefix) else p for p in connections])
    for rel in prim.GetRelationships():
        targets=rel.GetTargets()
        rel.SetTargets([p.ReplacePrefix(material_prefix, Sdf.Path('/Vial/Looks')) if p.HasPrefix(material_prefix) else p for p in targets])
# Remove only the old episode placement and residual velocity. Keep the meshes,
# collider, material, mass, inertia, contact offsets and solver parameters.
for prop in list(vial.GetProperties()):
    if prop.GetName().startswith('xformOp'):
        vial.RemoveProperty(prop.GetName())
UsdGeom.Xformable(vial).AddTranslateOp().Set(Gf.Vec3d(0,0,0))
UsdPhysics.RigidBodyAPI(vial).GetVelocityAttr().Set(Gf.Vec3f(0))
UsdPhysics.RigidBodyAPI(vial).GetAngularVelocityAttr().Set(Gf.Vec3f(0))
meshes=[]
for original in Usd.PrimRange(stage.GetPrimAtPath(source_path)):
    if not original.IsA(UsdGeom.Mesh): continue
    copied=out.GetPrimAtPath(original.GetPath().ReplacePrefix(source_path,Sdf.Path('/Vial')))
    for name in ('points','faceVertexCounts','faceVertexIndices'):
        assert original.GetAttribute(name).Get()==copied.GetAttribute(name).Get(), name
    meshes.append(str(copied.GetPath()))
for prim in Usd.PrimRange(vial):
    for rel in prim.GetRelationships():
        for target in rel.GetTargets():
            assert out.GetPrimAtPath(target.GetPrimPath()), str(target)
out.GetRootLayer().Save()
bounds=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy']).ComputeUntransformedBound(vial).ComputeAlignedRange()
report={'source':str(source),'source_prim':str(source_path),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'asset':str(destination/'production-vial.usdc'),'asset_sha256':hashlib.sha256((destination/'production-vial.usdc').read_bytes()).hexdigest(),
        'geometry_equality_checked':True,'mesh_count':len(meshes),'meshes':meshes,
        'bounds_m':[list(bounds.GetMin()),list(bounds.GetMax())],
        'mass_kg':UsdPhysics.MassAPI(vial).GetMassAttr().Get(),
        'changes':['reset root placement to origin','zero old residual linear/angular velocities','remap material targets and shader connections into asset'],
        'isolation':'host scene asset; never publish to restricted CLI'}
(destination/'production-vial-provenance.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
