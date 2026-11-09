"""Private, post-task frozen-state material diagnostic. Never a policy input."""
import json
from pathlib import Path
import numpy as np


def audit(session, output):
    from PIL import Image
    import omni.usd
    import carb
    import omni.replicator.core as rep
    from pxr import Semantics
    from scipy.spatial.transform import Rotation
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    env=session.environment;stage=omni.usd.get_context().get_stage()
    before=session._clock();saved=[]
    paths=[]
    for body in env.production_vials:
        for name in ('Glass','Liquid','Crimp','Cap','CapCenter'):
            path=body.prim_path+'/Visual/'+name;paths.append(path)
            sem=Semantics.SemanticsAPI.Apply(stage.GetPrimAtPath(path),'privateRenderAudit')
            sem.CreateSemanticTypeAttr().Set('class');sem.CreateSemanticDataAttr().Set(name)
    annotations=[]
    for view in env.capture_manager.tiled_cameras:
        ann=rep.AnnotatorRegistry.get_annotator('bounding_box_3d');ann.attach([view._render_product_path]);annotations.append(ann)
    rows=[]
    def capture(label):
        for _ in range(64):env.render()
        for name,view,ann in zip(('head','left_wrist','right_wrist'),env.capture_manager.tiled_cameras,annotations):
            rgba,_=view.get_data('rgba');Image.fromarray(rgba[0,:,:,:3]).save(output/(label+'-'+name+'.png'))
            data=ann.get_data()
            for path,record in zip(data.get('info',{}).get('primPaths',[]),data.get('data',[])):
                if path in paths:rows.append({'label':label,'camera':name,'path':path,'transform':np.asarray(record['transform']).T.tolist()})
    try:
        capture('original')
        for body in env.production_vials:
            for name in ('ClearGlass','Liquid'):
                prim=stage.GetPrimAtPath(body.prim_path+'/Looks/'+name+'/Surface')
                # MDL v3 can omit the old alpha PreviewSurface entirely.
                # Missing diagnostic opacity is not a failed physical run.
                if not prim:continue
                attr=prim.GetAttribute('inputs:opacity')
                if attr:
                    saved.append((attr,attr.Get()));attr.Set(1.)
        if saved:capture('opaque-diagnostic-only')
    finally:
        for attr,value in saved:attr.Set(value)
        capture('restored')
    physical=[]
    for body in env.production_vials:
        pos,q=body.get_world_pose();pos=pos.detach().cpu().numpy() if hasattr(pos,'detach') else pos;q=q.detach().cpu().numpy() if hasattr(q,'detach') else q
        matrix=np.eye(4);matrix[:3,3]=pos;matrix[:3,:3]=Rotation.from_quat([*q[1:],q[0]]).as_matrix()
        physical.append({'path':body.prim_path,'transform':matrix.tolist()})
    assert before==session._clock()
    (output/'audit.json').write_text(json.dumps({'physics_step':before,'physics_advanced':False,
        'refraction_settings':{k:carb.settings.get_settings().get(k) for k in
            ('/rtx/translucency/enabled','/rtx/translucency/worldEps','/rtx/translucency/maxRefractionBounces')},
        'temporary_materials_restored':True,'alpha_material_comparison_performed':bool(saved),
        'physical':physical,'rendered':rows},indent=2))
