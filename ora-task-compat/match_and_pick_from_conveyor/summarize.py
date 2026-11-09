"""Offline host-only evidence reduction. No scoring/feedback to future CLI."""
from pathlib import Path
import json, sys, math
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'work'))
from isaac_storage import require_data_path
run=require_data_path(sys.argv[1])
def load(name):return json.loads((run/name).read_text())
def distance(a,b):return math.dist(a,b)
res=load('result.json');summary={'completed':res.get('completed'), 'error':res.get('error'),'llm_calls':res['llm_calls'],'task_model_calls':res['grasp_or_recognition_model_calls'],'forbidden_modules':res['loaded_forbidden_modules'],'compatibility_is_not_task_success':True}
if res.get('completed'):
    checks=res['checks'];summary['pause']=checks['pause'];summary['reachability']=checks['reachability'];summary['gravity_hold']=checks['gravity_hold']
    summary['expanded_reachability']=checks.get('expanded_reachability')
    summary['belt_approach_refusals']=checks.get('belt_approach_refusals',[])
    summary['geometry']={}
    for key in ('initial','after-motion','end'):
        data=load('geometry-'+key+'.json');summary['geometry'][key]={}
        for field in ('fabric_physx','urdf_fk_tcp','urdf_finger_fk_vs_physx'):
            rows=data[field];summary['geometry'][key][field]={'max_position_error_m':max(r['position_m'] for r in rows),'max_rotation_error_rad':max(r['rotation_rad'] for r in rows),'rows':len(rows)}
        summary['geometry'][key]['rtx_gate']=data['rtx_render_gate']['passed']
    actions=load('action-checks.json');summary['actions']=[]
    for a in actions:
        r=a['result'].get('receipt',a['result'])
        summary['actions'].append({'action':a['request']['action'],'arguments':a['request']['arguments'],'status':r.get('execution_status'),'failure_code':r.get('failure_code'),'arms':r.get('arms'),'step':a['state']['physics_step']})
    timeline=load('state-timeline.json');sample=[r for r in timeline if r['label'].startswith('belt-') and r['label']!='belt-end']
    summary['belt']={}
    for label in ('target0','target1','other0','other1','other2'):
        pts=[(r['simulation_seconds'],r['objects'][label]['position_m']) for r in sample]
        # Approximate supported interval excludes falling objects. Height gate
        # is only an offline diagnostic filter, not an official predicate.
        valid=[(a,b) for a,b in zip(pts,pts[1:]) if b[0]>a[0] and .70<a[1][2]<1.15 and .70<b[1][2]<1.15]
        vx=[(b[1][0]-a[1][0])/(b[0]-a[0]) for a,b in valid]
        entering=[t for t,p in pts if -.5<=p[0]<=.5 and .70<p[2]<1.15]
        summary['belt'][label]={'start_xyz_m':pts[0][1],'end_xyz_m':pts[-1][1],'supported_interval_velocity_x_mps_mean':sum(vx)/len(vx) if vx else None,'supported_interval_pairs':len(vx),'within_diagnostic_x_strip_time_s':[min(entering),max(entering)] if entering else None,'strip_scope':'x in [-0.5,0.5], height filter only; not an IK/full-arm reach certificate'}
    contacts=load('private-contacts.json');sep=[(float(c['separation_m']),e.get('actor0'),e.get('actor1')) for e in contacts['events'] for c in e.get('contacts',[]) if c.get('separation_m') is not None]
    summary['robot_contacts']={'events':len(contacts['events']),'minimum_separation_m':min((s[0] for s in sep),default=None),'worst_pair':min(sep) if sep else None,'errors':contacts['errors'],'scope':contacts['scope']}
    scene=load('scene-contact-snapshots.json') if (run/'scene-contact-snapshots.json').exists() else []
    scene_sep=[c['separation_m'] for e in scene for c in e['contacts'] if isinstance(c.get('separation_m'),(int,float))]
    summary['scene_contacts']={'events':len(scene),'minimum_separation_m':min(scene_sep,default=None),'penetration_or_gap_certified':False,'empty_view_does_not_prove_absence':True}
    # Project object reference origins into current calibrated cameras. This
    # is host truth frustum coverage, never a visual identity/occlusion test.
    coverage=[]
    for frame in load('media-frames.json'):
        d=load('screenshots/'+frame['label']+'/diagnostics.json')
        import numpy as np
        for camera,c in d['cameras'].items():
            w2c=np.linalg.inv(c['cam2world_cv']);k=np.array(c['intrinsic_cv']);height,width=c['resolution'][:2]
            for label in ('target0','target1'):
                p=(w2c@np.r_[d['state']['objects'][label]['position_m'],1])[:3];uv=k@p
                uv=uv[:2]/uv[2] if p[2]>0 else np.array([-1.,-1.])
                coverage.append({'frame':frame['label'],'camera':camera,'target':label,'simulation_seconds':frame['simulation_seconds'],'reference_in_frustum':bool(p[2]>0 and 0<=uv[0]<width and 0<=uv[1]<height),'origin_pixel_xy':uv.tolist(),'camera_z_m':float(p[2]),'occlusion':'not established by origin projection'})
    path=run/'camera-coverage.json';temp=path.with_suffix('.json.tmp');temp.write_text(json.dumps(coverage,indent=2));temp.replace(path)
    summary['camera_frustum_reference_counts']={camera:{label:sum(r['reference_in_frustum'] for r in coverage if r['camera']==camera and r['target']==label) for label in ('target0','target1')} for camera in ('head','left_wrist','right_wrist')}
path=run/'evidence-summary.json';temp=path.with_suffix('.json.tmp');temp.write_text(json.dumps(summary,indent=2));temp.replace(path)
print(json.dumps(summary,indent=2))
