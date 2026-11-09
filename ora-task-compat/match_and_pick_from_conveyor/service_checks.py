"""Exercise both real models on this run's approved sensor data."""
import json
import numpy as np
from PIL import Image
from formal_io import save


def check_services(run,publisher,tools):
    raw,root=publisher.raw;files=raw['cameras']['head']['files']
    rgb=np.asarray(Image.open(root/files['rgb_lossless_png']['path']).convert('RGB'))
    depth=np.load(root/files['depth_numpy_m_f32']['path'],allow_pickle=False)
    calibration=json.loads((root/files['calibration']['path']).read_text())
    sam=tools.runtime.segmentation_backend;cgn=tools.runtime.grasp_backend
    masks,ground=sam.ground(rgb_u8=rgb,text='object',max_candidates=1)
    point=(320,240)
    if masks:
        pixels=np.argwhere(masks[0]['mask'])
        center=pixels.mean(axis=0);v0,u0=pixels[np.argmin(np.linalg.norm(pixels-center,axis=1))]
        point=(int(u0),int(v0))
    mask,segment=sam.segment(rgb_u8=rgb,depth_m=depth,point_uv=point)
    v,u=np.indices(depth.shape);valid=np.isfinite(depth)&(depth>0)
    rays=np.linalg.solve(np.asarray(calibration['intrinsic_cv']),np.stack((u[valid],v[valid],np.ones(valid.sum()))))
    cloud=(rays*depth[valid]).T
    region=np.asarray(mask,dtype=bool)[valid]
    target=cloud[region]
    if len(target)<16:raise RuntimeError('segmentation returned insufficient valid target points')
    from b601_tools import B601_COMPILER_IDENTITIES
    candidates,metadata=cgn.propose(scene_points_camera_m=cloud,target_points_camera_m=target,
        camera_to_world=np.asarray(calibration['cam2world_cv']),target_ref='current-sensor-service-probe',
        workspace_bounds_m=tools.session.config['workspace_bounds_m'],max_candidates=1,
        compiler_identity=B601_COMPILER_IDENTITIES['left'])
    rows=[]
    for p in sorted((run/'isolated-services').glob('*/isolation.json')):
        s=json.loads(p.read_text());audit=json.loads((p.parent/'audit.json').read_text())
        rows.append({'path':str(p.relative_to(run)),'isolation':s,'returncode':audit['returncode']})
    ok=bool(rows) and all(r['returncode']==0 and all(r['isolation'][k] for k in
        ('private_run_unmounted','host_credentials_unmounted','scene_assets_unmounted','other_processes_hidden'))
        and all(name=='lo' for _,name in r['isolation']['network_interfaces']) for r in rows)
    result={'passed':ok,'segmentation_pixels':int(np.asarray(mask).sum()),'grounded_candidates':len(masks),
        'grasp_candidates':len(candidates),'grasp_model_metadata':metadata,'segmentation_metadata':segment,
        'grounding_metadata':ground,'processes':rows,'models_are_predictions':True,
        'no_grasp_success_inferred':True,'fresh_process_per_request':True}
    save(run/'private-service-validation.json',result)
    return {'passed':ok,'segmentation_pixels':result['segmentation_pixels'],'grasp_candidates':len(candidates),
            'isolated_processes':len(rows),'evidence':'private-service-validation.json'}
