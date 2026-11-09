from pxr import Usd,UsdPhysics
import os
base='/srv/zrh/ora-runtime/robodojo-runtime/assets/Assets/Object/RoboDojo/Rigid/number'
for i in sorted(os.listdir(base)):
    st=Usd.Stage.Open(f'{base}/{i}/object.usdz'); p=st.GetPrimAtPath('/root/collision/model')
    a=UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr()
    attrs={x.GetName():x.Get() for x in p.GetAttributes() if 'physx' in x.GetName().lower() or 'physics' in x.GetName().lower()}
    r=st.GetPrimAtPath('/root'); ra={x.GetName():x.Get() for x in r.GetAttributes() if 'physics' in x.GetName() or 'physx' in x.GetName()}
    print(int(i),a.Get() if a else None,{k:v for k,v in attrs.items() if 'approx' not in k},{k:v for k,v in ra.items() if k in ('physics:kinematicEnabled','physics:rigidBodyEnabled','physics:mass')})
