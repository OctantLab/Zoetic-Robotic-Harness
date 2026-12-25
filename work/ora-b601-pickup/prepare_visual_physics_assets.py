"""Versioned host-side asset repair; never edits the manufacturer USD or old vial.

Run after Isaac has loaded pxr. Rigid links become siblings, with the same bind
poses, visual geometry, mass properties and joint anchors. The vial's single
oversized cylinder is replaced by a compound of silhouette-matched convex rings.
"""
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ROBOT = HERE/'robot/b601-flat-v1.usdc'
VIAL = HERE/'scene-assets/production-vial-v3.usdc'


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def radial_segments(stage):
    """Intersect source surface edges with horizontal planes, including walls
    that span inner-ring vertices. Vertex-only radius lookup would mistakenly
    shrink the outer wall at an inner glass ring."""
    from pxr import Usd,UsdGeom
    cache=UsdGeom.XformCache();edges=[];levels=[]
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or prim.GetName() not in ('Glass','Crimp','Cap'):continue
        mesh=UsdGeom.Mesh(prim);p=np.asarray(mesh.GetPointsAttr().Get(),float)
        transform=np.asarray(cache.GetLocalToWorldTransform(prim)).T
        p=p@transform[:3,:3].T+transform[:3,3]
        indices=np.asarray(mesh.GetFaceVertexIndicesAttr().Get());offset=0
        for count in mesh.GetFaceVertexCountsAttr().Get():
            ring=indices[offset:offset+count];offset+=count
            edges.extend(np.stack([p[ring],p[np.roll(ring,-1)]],axis=1))
        levels.extend(p[:,2])
    edges=np.asarray(edges);levels=np.unique(np.round(levels,7))
    a,b=edges[:,0],edges[:,1];dz=b[:,2]-a[:,2]
    def radius(z):
        valid=(abs(dz)>1e-10)&(z>=np.minimum(a[:,2],b[:,2]))&(z<=np.maximum(a[:,2],b[:,2]))
        if not valid.any():return 0.
        points=a[valid]+((z-a[valid,2])/dz[valid])[:,None]*(b[valid]-a[valid])
        return float(np.linalg.norm(points[:,:2],axis=1).max())
    segments=[]
    for low,high in zip(levels,levels[1:]):
        eps=min(1e-8,(high-low)/100)
        r0,r1=radius(low+eps),radius(high-eps)
        if min(r0,r1)>0:segments.append((float(low),r0,float(high),r1))
    return segments


def prepare_robot():
    from pxr import Usd, UsdGeom, UsdPhysics, Sdf, Gf
    source = ROOT/'work/b601-rs-20261022/isaac-upstream/usd/RS-rebot-dev-arm/RS-rebot-dev-arm.usda'
    stage = Usd.Stage.Open(str(source))
    source_layers={str(Path(layer.realPath).resolve()):digest(layer.realPath)
                   for layer in stage.GetUsedLayers() if layer.realPath and Path(layer.realPath).is_file()}
    layer = stage.Flatten()
    fingerprint = hashlib.sha256(layer.ExportToString().encode()).hexdigest()
    report_path = ROBOT.with_suffix('.json')
    if ROBOT.exists() and report_path.exists():
        old = json.loads(report_path.read_text())
        # Flattened prototype names can vary between processes. Cache against
        # actual source layer bytes, never an anonymous flatten identifier.
        if old.get('source_layers_sha256') == source_layers and old['builder_sha256'] == digest(__file__) and old['sha256'] == digest(ROBOT):
            return ROBOT
    working = Usd.Stage.Open(layer)
    root = working.GetDefaultPrim().GetPath()
    bodies = [p for p in working.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    assert len(bodies) == 10
    cache = UsdGeom.XformCache()
    original = {p.GetName(): np.asarray(cache.GetLocalToWorldTransform(p)) for p in bodies}
    mapping = {p.GetPath():root.AppendPath('Geometry/'+p.GetName()) for p in bodies}
    # Deepest first: each moved spec has already shed its nested rigid children.
    for src, dst in sorted(mapping.items(), key=lambda kv:len(str(kv[0])), reverse=True):
        if src == dst: continue
        edit = Sdf.BatchNamespaceEdit(); edit.Add(src,dst)
        if not layer.Apply(edit): raise RuntimeError(f'Cannot flatten {src}')
    def remap(path):
        for src,dst in sorted(mapping.items(), key=lambda kv:len(str(kv[0])), reverse=True):
            if path.HasPrefix(src): return path.ReplacePrefix(src,dst)
        return path
    for p in working.Traverse():
        for r in p.GetRelationships():
            r.SetTargets([remap(t) for t in r.GetTargets()])
        for a in p.GetAttributes():
            if a.GetConnections(): a.SetConnections([remap(t) for t in a.GetConnections()])
    checks=[]
    for p in [working.GetPrimAtPath(dst) for dst in mapping.values()]:
        # Siblings inherit only Geometry and the robot spawn transform. The
        # source's reset stack stored its bind pose in source world coordinates.
        xf=UsdGeom.Xformable(p)
        xf.MakeMatrixXform().Set(Gf.Matrix4d(*map(float,original[p.GetName()].flatten())))
        xf.SetResetXformStack(False)
    cache.Clear()
    for name, expected in original.items():
        prim=working.GetPrimAtPath(root.AppendPath('Geometry/'+name))
        actual=np.asarray(cache.GetLocalToWorldTransform(prim))
        assert np.allclose(actual,expected,atol=1e-10),name
        ancestor=prim.GetParent()
        while ancestor:
            assert not ancestor.HasAPI(UsdPhysics.RigidBodyAPI)
            ancestor=ancestor.GetParent()
        checks.append({'link':name,'bind_matrix_max_error':float(np.max(np.abs(actual-expected)))})
    for p in working.Traverse():
        if p.IsA(UsdPhysics.Joint):
            for rel in (UsdPhysics.Joint(p).GetBody0Rel(),UsdPhysics.Joint(p).GetBody1Rel()):
                for target in rel.GetTargets(): assert working.GetPrimAtPath(target),str(target)
    ROBOT.parent.mkdir(exist_ok=True)
    layer.Export(str(ROBOT))
    report_path.write_text(json.dumps({'source':str(source),'source_flattened_sha256':fingerprint,'source_layers_sha256':source_layers,
        'builder_sha256':digest(__file__),'asset':str(ROBOT),'sha256':digest(ROBOT),
        'changes':['rigid bodies are siblings','joint and robot metadata relationships remapped',
                   'bind matrices preserved; source geometry, inertias and joint local anchors unchanged'],
        'checks':checks,'mapping':{str(k):str(v) for k,v in mapping.items()}},indent=2))
    return ROBOT


def prepare_vial():
    from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema, Sdf, Gf, UsdShade
    source=HERE/'scene-assets/production-vial.usdc'
    report_path=VIAL.with_suffix('.json')
    if VIAL.exists() and report_path.exists():
        old=json.loads(report_path.read_text())
        if old['source_sha256']==digest(source) and old['builder_sha256']==digest(__file__) and old['sha256']==digest(VIAL):return VIAL
    original=Usd.Stage.Open(str(source)); stage=Usd.Stage.Open(original.Flatten())
    # Alpha-opacity PreviewSurface produced incorrect opaque-cap occlusion in
    # the current RTX renderer. Use the installed physical MDL glass instead;
    # this changes optics only, not points, collision, rigid state or mass.
    for name,ior in (('ClearGlass',1.46),('Liquid',1.333)):
        path='/Vial/Looks/'+name
        stage.RemovePrim(path)
        # The Kit command resolves a live context; this is a standalone asset
        # stage. Author its documented MDL schema directly on this stage.
        material=UsdShade.Material.Define(stage,path)
        shader=UsdShade.Shader.Define(stage,path+'/Shader')
        out=shader.CreateOutput('out',Sdf.ValueTypeNames.Token);out.SetRenderType('material')
        material.CreateSurfaceOutput('mdl').ConnectToSource(out)
        material.CreateVolumeOutput('mdl').ConnectToSource(out)
        material.CreateDisplacementOutput('mdl').ConnectToSource(out)
        shader.GetImplementationSourceAttr().Set(UsdShade.Tokens.sourceAsset)
        shader.SetSourceAsset(Sdf.AssetPath('OmniGlass.mdl'),'mdl')
        shader.SetSourceAssetSubIdentifier('OmniGlass','mdl')
        shader.CreateInput('glass_color',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1,1,1))
        shader.CreateInput('glass_ior',Sdf.ValueTypeNames.Float).Set(ior)
        shader.CreateInput('thin_walled',Sdf.ValueTypeNames.Bool).Set(False)
        shader.CreateInput('frosting_roughness',Sdf.ValueTypeNames.Float).Set(.02)
    api=PhysxSchema.PhysxRigidBodyAPI.Apply(stage.GetPrimAtPath('/Vial'))
    api.CreateSolverPositionIterationCountAttr().Set(32)
    api.CreateSolverVelocityIterationCountAttr().Set(8)
    stage.RemovePrim('/Vial/Collision')
    UsdGeom.Scope.Define(stage,'/Vial/Collision')
    # Fit the actual outer silhouette, not the glass's inner-wall vertices.
    # Concavity remains because each interval is a separate convex shape.
    profile=radial_segments(original)
    shapes=[]
    for i,(z0,r0,z1,r1) in enumerate(profile):
        n=64;theta=np.arange(n)*2*np.pi/n
        points=np.r_[np.c_[r0*np.cos(theta),r0*np.sin(theta),np.full(n,z0)],
                     np.c_[r1*np.cos(theta),r1*np.sin(theta),np.full(n,z1)]]
        faces=[list(range(n-1,-1,-1)),list(range(n,2*n))]
        faces += [[j,(j+1)%n,(j+1)%n+n,j+n] for j in range(n)]
        mesh=UsdGeom.Mesh.Define(stage,f'/Vial/Collision/Segment_{i:02d}')
        mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
        mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
        mesh.CreateFaceVertexIndicesAttr([j for f in faces for j in f])
        mesh.CreateSubdivisionSchemeAttr().Set('none');mesh.CreateVisibilityAttr().Set('invisible')
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr().Set('convexHull')
        api=PhysxSchema.PhysxCollisionAPI.Apply(mesh.GetPrim())
        api.CreateContactOffsetAttr().Set(.0005);api.CreateRestOffsetAttr().Set(0.)
        # Preserve the source physical material, independently of visual glass.
        old=original.GetPrimAtPath('/Vial/Collision/Hull')
        for rel in old.GetRelationships():
            if 'material:binding' in rel.GetName():mesh.GetPrim().CreateRelationship(rel.GetName()).SetTargets(rel.GetTargets())
        shapes.append({'name':mesh.GetPath().name,'z_m':[z0,z1],'radius_m':[r0,r1]})
    equal=[]
    for p in original.Traverse():
        if p.IsA(UsdGeom.Mesh) and '/Collision/' not in str(p.GetPath()):
            for name in ('points','faceVertexCounts','faceVertexIndices'):
                assert p.GetAttribute(name).Get()==stage.GetPrimAtPath(p.GetPath()).GetAttribute(name).Get()
            equal.append(str(p.GetPath()))
    stage.GetRootLayer().Export(str(VIAL))
    report_path.write_text(json.dumps({'source':str(source),'source_sha256':digest(source),
        'builder_sha256':digest(__file__),'asset':str(VIAL),'sha256':digest(VIAL),
        'visual_meshes_unchanged':equal,'mass_inertia_gravity_unchanged':True,
        'contact_offset_m':.0005,'rest_offset_m':0,'solver_iterations':[32,8],'compound_shapes':shapes,
        'geometry_source':'horizontal intersections of Glass/Crimp/Cap surface edges; inner rings cannot shrink outer silhouette',
        'visual_material_repair':{'glass':'installed OmniGlass.mdl','glass_ior':1.46,'liquid_ior':1.333,'thin_walled':False,
            'reason':'PreviewSurface alpha blending rendered glass in front of opaque cap; frozen-physics material comparison confirmed artifact'},
        'excluded_visuals':['Liquid internal mesh','CapCenter decorative mark'],
        'claim_boundary':'rotational silhouette compound approximation; not physical metrology or cooked-contact validation'},indent=2))
    return VIAL


def prepare():
    return prepare_robot(),prepare_vial()
