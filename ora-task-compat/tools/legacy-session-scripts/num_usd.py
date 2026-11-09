import sys
from pxr import Usd,UsdGeom
for i in sys.argv[1:]:
    st=Usd.Stage.Open(f'/srv/zrh/ora-runtime/robodojo-runtime/assets/Assets/Object/RoboDojo/Rigid/number/{i}/object.usdz')
    print('==',i,'up',UsdGeom.GetStageUpAxis(st),'mpu',UsdGeom.GetStageMetersPerUnit(st),'default',st.GetDefaultPrim().GetPath())
    cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render'])
    for p in st.Traverse():
        apis=[a for a in p.GetAppliedSchemas() if 'Physics' in a or 'Physx' in a]
        ops=[(o.GetOpName(),o.Get()) for o in UsdGeom.Xformable(p).GetOrderedXformOps()] if p.IsA(UsdGeom.Xformable) else []
        line=f'  {p.GetPath()} {p.GetTypeName()} {apis} {ops}'
        if p.IsA(UsdGeom.Mesh):
            b=cache.ComputeWorldBound(p).ComputeAlignedRange();line+=f' worldbbox z[{b.GetMin()[2]:.4f},{b.GetMax()[2]:.4f}]'
        print(line[:400])
