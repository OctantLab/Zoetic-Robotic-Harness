"""Fresh host-only robot integration checks; no learned task targets or LLM input."""
import sys,json,uuid,os,traceback,argparse,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'ORA'))
from session import B601Session

def main():
 p=argparse.ArgumentParser();p.add_argument('--move',action='store_true');p.add_argument('--perception',action='store_true');args=p.parse_args()
 r=ROOT/'work/ora-b601-pickup'/('qualification-'+uuid.uuid4().hex[:8]);r.mkdir()
 (r.parent/'latest-qualification.txt').write_text(str(r))
 c={'task':'general_pickup','action_codec':'motion_action_v3','runtime_directory':str(r/'runtime'),'output_root':str(r),'robodojo_root':str(ROOT/'ora-runtime/robodojo-runtime/source/RoboDojo'),'asset_root':str(ROOT/'ora-runtime/robodojo-runtime/assets/Assets'),'physics_device':'cuda:0','renderer_gpu':0,'accept_eula':True,'required_revision':'ee67a1468510da7624a089164402359f2afc72c8','required_asset_revision':'a14409d7fae673c00499e01fd88b4457df6351b1','required_isaaclab_revision':'afca7b09d60d8beb9c1cb28b43066499940b969b','required_curobo_revision':'d17b54ce32cba095c0b000c4c58777075d11de0e','required_xpolicylab_revision':'432f82b1758c5b1202e42a3dfe014546dbc50871','headless':True,'workspace_bounds_m':{'x':[-1.5,1.5],'y':[-1.5,1.5],'z':[-.5,1.5]},'contact_approach_route':'global_precontact_then_local'}
 (r/'runtime').mkdir();(r/'runtime/graphics-compat').symlink_to(ROOT/'ora-runtime/robodojo-runtime/graphics-compat',target_is_directory=True)
 (r/'config.json').write_text(json.dumps(c,indent=2));s=None;code=1
 (r/'implementation-hashes.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in r.parent.glob('*.py')},indent=2))
 try:
  s=B601Session(c,r);s.start()
  import numpy as np
  from robot_adapter import arm_drive_gains,arm_effort_limits
  from ora.environment.backends.robodojo.reachability import fk_link6
  from ora.environment.backends.robodojo.common import pose_error
  stiffness,damping=arm_drive_gains();device_checks=[];fk_checks=[]
  for arm,row in s.drive_diagnostics.config.items():
   assert not row['gravity_disabled_config'] and all(v is False for v in row['gravity_disabled_by_body'].values())
   for i,name in enumerate(row['joint_names']):
    if name in stiffness:
     assert abs(row['effort_limit'][i]-arm_effort_limits()[name])<1e-5
     assert abs(row['stiffness'][i]-stiffness[name])<1e-4
     assert abs(row['damping'][i]-damping[name])<1e-4
   masses=np.asarray(row['body_mass_kg']);inertia=np.asarray(row['body_inertia_kg_m2']).reshape(-1,3,3)
   assert np.all(np.isfinite(masses)) and np.all(masses>0)
   assert np.all(np.isfinite(inertia)) and np.all(np.linalg.eigvalsh(inertia)>0)
   device_checks.append({'arm':arm,'caps_gains_gravity_verified':True,'mass_inertia_finite_positive':True,
      'mass_inertia_scope':'PhysX readback plausibility, not independent manufacturer measurement'})
  (r/'device-readback-checks.json').write_text(json.dumps(device_checks,indent=2))
  def check_fk():
   for arm,state in s._proprioception()['end_effectors'].items():
    pos,rot=pose_error(state['pose_xyz_xyzw'],fk_link6(s,arm,state['arm_joint_qpos']))
    fk_checks.append({'arm':arm,'position_error_m':pos,'orientation_error_rad':rot})
    assert pos<.001 and rot<.01,'robot FK disagrees with measured TCP'
   (r/'fk-actual-checks.json').write_text(json.dumps(fk_checks,indent=2))
  check_fk()
  from camera_adapter import check_observation
  camera_checks=[]
  def check_cameras():
   # Host-only diagnostics remain available even when an unusable depth stream
   # correctly prevents publishing an observation.
   from ora.environment.backends.robodojo.session import CAMERAS
   from PIL import Image
   import numpy as np
   diagnostic=r/f'camera-diagnostic-{len(camera_checks):02d}';diagnostic.mkdir()
   raw=s.environment.get_obs();camera_stats={}
   for public,source_name in CAMERAS.items():
    data=raw['vision'][source_name]
    Image.fromarray(np.asarray(data['color'])).save(diagnostic/(public+'.png'))
    depth=np.asarray(data['depth']);intrinsic,transform=s._calibration(source_name)
    camera_stats[public]={'finite_depth_fraction':float(np.mean(np.isfinite(depth)&(depth>0))),
                         'cam2world_cv':np.asarray(transform).tolist()}
   (diagnostic/'diagnostics.json').write_text(json.dumps({'cameras':camera_stats,'proprioception':s._proprioception()},indent=2))
   obs,_=s.observe(r/'observations')
   rows=check_observation(obs,r/'observations'/obs['observation_id'])
   camera_checks.append({'observation_id':obs['observation_id'],'checks':rows})
   (r/'camera-mount-checks.json').write_text(json.dumps(camera_checks,indent=2))
   assert all(v['passed'] for v in rows),'wrist camera mount mismatch'
   print('CAMERA',obs['observation_id'],'passed',flush=True)
  check_cameras()
  from ora.environment.backends.robodojo.ik import solve_ik
  checks=[]
  for arm,measured in s._proprioception()['end_effectors'].items():
   for axis,delta in [(2,0.),(0,.02),(0,-.02),(1,.02),(1,-.02),(2,.02),(2,-.02)]:
    target=list(measured['pose_xyz_xyzw']);target[axis]+=delta
    result=solve_ik(s,arm,target);checks.append({'arm':arm,'axis':axis,'delta_m':delta,'result':result})
    (r/'ik-checks.json').write_text(json.dumps(checks,indent=2));print('IK',arm,axis,delta,result['ik_status'],result['ik_selection']['outcome'],flush=True)
  assert all(x['result']['ik_status']=='Success' for x in checks),'basic IK qualification failed'
  if args.move:
   from ora.orchestrator.action_executor import execute_runtime_action
   import numpy as np
   moves=[]
   def execute(kind,arguments):
    obs,_=s.observe(r/'observations');f=r/'observations'/obs['observation_id']/'observation.json'
    action={'schema':'ora-motion-action.v3','action_id':'qualification-'+uuid.uuid4().hex,'action':kind,'arguments':arguments,'observation_id':obs['observation_id'],'bound_observation_sha256':hashlib.sha256(f.read_bytes()).hexdigest()}
    out=execute_runtime_action(s,action);moves.append(out);(r/'motion-checks.json').write_text(json.dumps(moves,indent=2,default=str));print('MOTION',kind,json.dumps(out,default=str)[:700],flush=True)
    return out
   for arm in ('left','right'):
    before=s._proprioception()['end_effectors'][arm];target=list(before['pose_xyz_xyzw']);target[2]+=.03
    execute('move_pose',{'targets':{arm:{'position_m':target[:3],'orientation_xyzw':target[3:]}},'interactions':{arm:'precision'}})
    after=s._proprioception()['end_effectors'][arm]
    assert np.linalg.norm(np.array(after['pose_xyz_xyzw'][:3])-target[:3])<.01,'physical pose arrival failed'
    assert after['pose_xyz_xyzw'][2]-before['pose_xyz_xyzw'][2]>.02,'did not physically move'
    execute('set_gripper',{'targets':{arm:'close'}})
    closed=s._proprioception()['end_effectors'][arm]['gripper']
    assert closed<.1,'gripper did not close'
    execute('set_gripper',{'targets':{arm:'open'}})
    assert s._proprioception()['end_effectors'][arm]['gripper']>.9,'gripper did not open'
    check_fk()
    check_cameras()
  if args.perception:
   from b601_tools import B601Tools,DESCRIPTOR_ID
   obs,_=s.observe(r/'observations');source=r/'observations'/obs['observation_id']
   control=r/'control';control.mkdir()
   pointer={'open':True,'source_root':str(source),'observation_manifest':str(source/'observation.json'),'observation_id':obs['observation_id'],'observation_sha256':hashlib.sha256((source/'observation.json').read_bytes()).hexdigest(),'generation':uuid.uuid4().hex}
   (control/'current-observation.json').write_text(json.dumps(pointer))
   tools=B601Tools(control_root=control,manual_path=ROOT/'work/ora-b601-pickup/MANUAL.txt',event_path=r/'tool-events.jsonl',workspace_bounds_m=c['workspace_bounds_m'],state_root=None,tool_surface_profile='robodojo_placement_closed_skills_v2',motion_probe_callback=s.probe_motion,align_plan_callback=s.align_plan)
   ground=tools.invoke('vision_ground',{'camera':'head','text':'mint green scissors','max_candidates':1})
   assert ground['success'] and ground['candidates'],'live grounding returned no target'
   reports=[]
   for arm in ('left','right'):
    result=tools.invoke('grasp_plan',{'target_ref':ground['candidates'][0]['target_ref'],'arm':arm,'max_candidates':2})
    assert result['success'] and result['compiler']['embodiment_descriptor_id']==DESCRIPTOR_ID
    reports.append({'arm':arm,'compiler':result['compiler'],'candidate_count':len(result['candidates']),'diagnostics':result.get('diagnostics')})
    (r/'live-perception-checks.json').write_text(json.dumps(reports,indent=2,default=str))
    assert result['candidates'],'live grasp compilation returned no candidates'
    assert not result.get('diagnostics',{}).get('compiler_rejected'), 'live compiler rejection'
    print('PERCEPTION',arm,len(result['candidates']),'passed',flush=True)
  (r/'result.json').write_text(json.dumps({'passed':True,'ik_checks':len(checks),'camera_observations_checked':len(camera_checks),'motion_checked':args.move,'live_perception_checked':args.perception,'task_success_not_tested':True},indent=2));code=0
 except BaseException:
  (r/'error.txt').write_text(traceback.format_exc());traceback.print_exc()
  if s and getattr(s,'environment',None):
   try:
    from ora.environment.backends.robodojo.camera_capture import physical_camera_pose,renderer_camera_pose
    import numpy as np
    frames=[]
    for cam,view in zip(s.environment.camera_manager.cameras[0],s.environment.capture_manager.tiled_cameras):
     frames.append({'path':cam.prim_path,'physical':physical_camera_pose(cam,use_fabric=s.environment.use_fabric).tolist(),
                    'rendered':renderer_camera_pose(view._harness_camera_params.get_data(),np.zeros(3)).tolist()})
    (r/'failure-camera-frames.json').write_text(json.dumps(frames,indent=2))
   except Exception:pass
 finally:
  if s and getattr(s,'drive_diagnostics',None):s.drive_diagnostics.close()
  if s and getattr(s,'_execution_recorder',None):s._execution_recorder.close()
  print('QUALIFICATION',code,r,flush=True);sys.stdout.flush();sys.stderr.flush();os._exit(code)
if __name__=='__main__':main()
