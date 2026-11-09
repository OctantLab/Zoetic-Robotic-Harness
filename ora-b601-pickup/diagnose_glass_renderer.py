"""Host-only private close-up: compare renderer settings at frozen physics."""
import json,os,sys,uuid
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from isaac_storage import new_run
sys.path.insert(0,str(HERE.parents[1]/'ORA'))
from session import B601Session

def main():
    r=new_run('ora-b601-pickup','glass-render-diagnostic')
    (r.parent/'latest-glass-render-diagnostic.txt').write_text(str(r))
    cfg=json.loads((HERE/'grasp-qualification-clutter-74eebc83/config.json').read_text())
    cfg.update(output_root=str(r),runtime_directory=str(r/'runtime'),execution_capture={'enabled':False})
    (r/'runtime').mkdir(exist_ok=True);(r/'runtime/graphics-compat').symlink_to(HERE.parents[1]/'ora-runtime/robodojo-runtime/graphics-compat',target_is_directory=True)
    (r/'config.json').write_text(json.dumps(cfg,indent=2))
    s=B601Session(cfg,r);s.start()
    import numpy as np,carb,usdrt
    from PIL import Image
    from scipy.spatial.transform import Rotation
    from isaacsim.sensors.camera import Camera
    env=s.environment
    position=env.production_vials[0].get_world_pose()[0]
    if hasattr(position,'detach'):position=position.detach().cpu().numpy()
    focus=position+np.array([0,0,.045]);eye=focus+np.array([0,-.12,.16])
    z=(eye-focus)/np.linalg.norm(eye-focus);x=np.cross([0,0,1],z);x/=np.linalg.norm(x);y=np.cross(z,x)
    q=Rotation.from_matrix(np.column_stack((x,y,z))).as_quat()
    cam=Camera(prim_path='/World/PrivateGlassDiagnostic',resolution=(640,480))
    cam.initialize();cam.set_world_pose(position=eye,orientation=np.r_[q[3],q[:3]],camera_axes='usd')
    cam.set_focal_length(24.)
    cam.set_clipping_range(.005,10.)
    desired=np.eye(4);desired[:3,:3]=np.column_stack((x,y,z));desired[:3,3]=eye
    hierarchy=cam._prim_view._get_fabric_hierarchy()
    def render():
        # New Camera initialization can leave an independent Fabric matrix.
        # The private diagnostic must use the same explicit optical sync as
        # the repaired production cameras, or it can look at the table edge.
        hierarchy.set_world_xform(usdrt.Sdf.Path(cam.prim_path),usdrt.Gf.Matrix4d(*map(float,desired.T.flatten())))
        hierarchy.update_world_xforms();env.render()
    (r/'private-camera.json').write_text(json.dumps({'eye':eye.tolist(),'focus':focus.tolist(),'world_from_optical_usd':desired.tolist()},indent=2))
    settings=carb.settings.get_settings();step=s._clock()
    keys=['/rtx/rendermode','/rtx/translucency/enabled','/rtx/translucency/worldEps','/rtx/translucency/virtualMotion','/rtx/translucency/maxRefractionBounces']
    original={k:settings.get(k) for k in keys};rows=[]
    variants=[('baseline',{}),('exact-refraction',{'/rtx/translucency/enabled':True,'/rtx/translucency/worldEps':0.0,'/rtx/translucency/maxRefractionBounces':12}),
        ('exact-no-motion',{'/rtx/translucency/virtualMotion':False}),('pathtracing',{'/rtx/rendermode':'PathTracing','/rtx/pathtracing/spp':16,'/rtx/pathtracing/totalSpp':128})]
    for name,patch in variants:
        for k,v in patch.items():settings.set(k,v)
        for _ in range(64):render()
        rgba=cam.get_rgba();assert rgba.size
        Image.fromarray(rgba[:,:,:3]).save(r/(name+'.png'))
        rows.append({'name':name,'settings':{k:settings.get(k) for k in keys}})
        print('GLASS_RENDER',name,flush=True)
        assert s._clock()==step
    (r/'result.json').write_text(json.dumps({'host_only':True,'llm_called':False,'no_physics_advanced':True,'original':original,'variants':rows},indent=2))
    print('DIAGNOSTIC',r,flush=True);sys.stdout.flush();os._exit(0)
if __name__=='__main__':main()
