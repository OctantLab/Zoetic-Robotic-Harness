from pxr import Usd,UsdGeom
st=Usd.Stage.Open('/srv/zrh/ora-runtime/robodojo-runtime/assets/Assets/Robots/x5/ARX.usd')
keys=('physics:','physxCollision','physxMaterial','drive:','material:binding:physics','physxJoint','limit')
for p in st.Traverse(Usd.TraverseInstanceProxies()):
    path=str(p.GetPath())
    if not any(s in path.lower() for s in ('link7','link8','joint7','joint8','material','finger','gripper')):continue
    attrs={a.GetName():a.Get() for a in p.GetAttributes() if any(k in a.GetName() for k in keys) and a.Get() is not None and 'Points' not in a.GetName()}
    rels={r.GetName():[str(t) for t in r.GetTargets()] for r in p.GetRelationships() if 'physics' in r.GetName()}
    apis=[s for s in p.GetAppliedSchemas() if 'Physics' in s or 'Physx' in s]
    if attrs or rels or apis:
        n=len(UsdGeom.Mesh(p).GetPointsAttr().Get() or []) if p.IsA(UsdGeom.Mesh) else ''
        print(path,p.GetTypeName(),n,apis,{k:(round(v,5) if isinstance(v,float) else v) for k,v in attrs.items() if 'mass' not in k.lower() or 'mass'==k.split(':')[-1]},rels)
