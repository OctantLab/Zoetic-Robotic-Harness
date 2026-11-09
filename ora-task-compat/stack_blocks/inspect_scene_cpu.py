"""CPU-only authored collision/material audit, including USD instance proxies."""
from pathlib import Path
import argparse,json,os,subprocess,sys
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'work'))
from isaac_storage import require_data_path

def main():
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path);args=parser.parse_args()
    run=require_data_path(args.run)
    usd=ROOT/'ora-runtime/robodojo-runtime/env/lib/python3.11/site-packages/isaacsim/extscache/omni.usd.libs-1.0.1+69cbf6ad.lx64.r.cp311'
    env=dict(os.environ);env['PYTHONPATH']=str(usd)
    env['LD_LIBRARY_PATH']=':'.join(map(str,[usd/'bin',usd/'bin/deps',ROOT/'ora-runtime/robodojo-runtime/python/cpython-3.11.15-linux-x86_64-gnu/lib']))
    code="""from pxr import Usd,UsdPhysics
from pathlib import Path
import sys,json
run=Path(sys.argv[1]);stage=Usd.Stage.Open(str(run/'private-initial-scene.usdc'));rows=[];materials=[]
for p in stage.Traverse(Usd.TraverseInstanceProxies()):
 if p.HasAPI(UsdPhysics.CollisionAPI):
  rows.append({'path':str(p.GetPath()),'instance_proxy':p.IsInstanceProxy(),'enabled':UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get(),'approximation':UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get() if p.HasAPI(UsdPhysics.MeshCollisionAPI) else None,'attributes':{str(a.GetName()):a.Get() for a in p.GetAttributes() if str(a.GetName()).startswith(('physics:','physx'))}})
 if p.HasAPI(UsdPhysics.MaterialAPI):materials.append({'path':str(p.GetPath()),'attributes':{str(a.GetName()):a.Get() for a in p.GetAttributes() if str(a.GetName()).startswith(('physics:','physx'))}})
v={'source':'exported live-stage authored settings including instance proxies','runtime_cooked_geometry_certified':False,'colliders':rows,'materials':materials};t=run/'collision-instance-proxy-audit.json.tmp';t.write_text(json.dumps(v,indent=2,default=str));t.replace(run/'collision-instance-proxy-audit.json');print(json.dumps({'colliders':len(rows),'fingers':len([x for x in rows if 'gripper_left' in x['path'] or 'gripper_right' in x['path']]),'materials':len(materials)}))
"""
    subprocess.run([str(ROOT/'ora-runtime/robodojo-runtime/env/bin/python'),'-B','-c',code,str(run)],env=env,check=True)

if __name__=='__main__':main()
