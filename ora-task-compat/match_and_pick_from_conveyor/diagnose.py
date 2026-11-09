"""Private host engineering probe, never mount this source/evidence into CLI.

Retains original conveyor/layout/evaluator. Uses deterministic small diagnostic
moves and numerical IK only. Does not run LLM, recognition or grasp networks.
"""
from pathlib import Path
import hashlib, importlib.abc, io, json, math, os, subprocess, sys, time, traceback, zipfile
HERE=Path(os.environ.get('CONVEYOR_SOURCE_DIR',Path(__file__).resolve().parent));ROOT=HERE.parents[2]
RUN=Path(os.environ['CONVEYOR_COMPAT_RUN'])
LAYOUT_ID=int(os.environ.get('CONVEYOR_LAYOUT_ID','0'))
SINGLE_SEED_DIAGNOSTIC=os.environ.get('CONVEYOR_SINGLE_SEED_DIAGNOSTIC')=='1'
sys.path[:0]=[str(ROOT/'work'),str(ROOT/'ORA'),str(ROOT/'work/ora-b601-pickup')]
from isaac_storage import require_data_path
require_data_path(RUN)
assert os.environ.get('CONVEYOR_GPU_LOCK_HELD')=='1'
# Guard accidental neural-model imports. CuRobo numerical robot IK is allowed.
BLOCKED=('sam3','contact_graspnet','contact_graspnet_pytorch','transformers','ora.agent.model_services')
class NoTaskModels(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if any(fullname==p or fullname.startswith(p+'.') for p in BLOCKED):
            raise RuntimeError('No-model diagnostic forbids import: '+fullname)
sys.meta_path.insert(0,NoTaskModels())

def default(v):
    if hasattr(v,'detach'):return v.detach().cpu().numpy().tolist()
    if hasattr(v,'tolist'):return v.tolist()
    return str(v)

def save(name,data):
    path=RUN/name;path.parent.mkdir(parents=True,exist_ok=True)
    def clean(v):
        if isinstance(v,float) and not math.isfinite(v):return str(v)
        if isinstance(v,dict):return {k:clean(x) for k,x in v.items()}
        if isinstance(v,(list,tuple)):return [clean(x) for x in v]
        if hasattr(v,'tolist') or hasattr(v,'detach'):return clean(default(v))
        return v
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(clean(data),indent=2,default=default,allow_nan=False)+'\n');tmp.replace(path)

# Make inherited diagnostic JSON writes atomic too, only inside this new run.
original_write_text=Path.write_text
def atomic_write_text(self,data,*args,**kwargs):
    if self.suffix=='.json' and self.is_relative_to(RUN):
        temp=self.with_name(self.name+'.tmp');n=original_write_text(temp,data,*args,**kwargs);temp.replace(self);return n
    return original_write_text(self,data,*args,**kwargs)
Path.write_text=atomic_write_text

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def log(*v):print(*v,flush=True)
results={'host_only':True,'llm_calls':0,'grasp_or_recognition_model_calls':0,'formal_evaluation_started':False,'checks':{},'limitations':[]}

def audit():
    assets=ROOT/'ora-runtime/robodojo-runtime/assets/Assets'
    source=ROOT/'ora-runtime/robodojo-runtime/source/RoboDojo'
    layout=assets/f'Eval_Layout/RoboDojo/arx_x5/0/match_and_pick_from_conveyor_{LAYOUT_ID}.json'
    data=json.loads(layout.read_text());files=[layout,source/'task/RoboDojo/tasks/match_and_pick_from_conveyor.py',source/'task/RoboDojo/config/match_and_pick_from_conveyor.yml']
    inventory=[]
    for kind,cats in data.items():
        if kind not in ('Rigid','Dynamic','Geometry'):continue
        for cat,rows in cats.items():
            for r in rows:
                folder=assets/f'Object/RoboDojo/{kind}/{cat}/{r["category_idx"]:05d}'
                p=folder/('object.usd' if kind=='Geometry' else 'object.usdz')
                if not p.exists():
                    candidates=list(folder.glob('*'))
                    raise RuntimeError(f'Asset missing: {p}; candidates {candidates}')
                assert p.stat().st_size>200 and not p.read_bytes()[:50].startswith(b'version https://git-lfs')
                files.append(p);inventory.append({'label':r['label'],'kind':kind,'category':cat,'category_idx':r['category_idx'],'asset':str(p),'reset_pose':r['default_pos']+r['default_ori']})
    import xml.etree.ElementTree as ET
    robot=ROOT/'work/ora-b601-pickup/robot'
    for p in (robot/'robot.urdf',robot/'curobo.yml',robot/'b601-flat-v1.usdc'):assert p.is_file();files.append(p)
    urdf=ET.parse(robot/'robot.urdf').getroot()
    limits={j.attrib['name']:dict(j.find('limit').attrib) for j in urdf.findall('joint') if j.find('limit') is not None}
    assert [float(limits[f'joint{i}']['effort']) for i in range(1,7)]==[36,36,36,14,14,14]
    layout_files=list(layout.parent.parent.glob('*/match_and_pick_from_conveyor_*.json'))
    pointer=[str(p) for p in layout_files if p.read_bytes().startswith(b'version https://git-lfs')]
    record={'layout':str(layout),'inventory':inventory,'files':[{'path':str(p),'bytes':p.stat().st_size,'sha256':digest(p)} for p in dict.fromkeys(files)],'joint_limits_urdf':limits,'available_layout_files':len(layout_files),'layout_lfs_pointers':pointer,'runtime_layout_tested':[{'eval_seed':0,'layout_id':0}],'source_modules':{p.name:digest(p) for p in (ROOT/'work/ora-b601-pickup').glob('*.py')},'task_diagnostic_modules':{p.name:digest(p) for p in HERE.glob('*.py')}}
    record['runtime_layout_tested']=[{'eval_seed':0,'layout_id':LAYOUT_ID,'environment_reset_seed':LAYOUT_ID}]
    record['executed_source']={'path':str(Path(__file__).resolve()),'sha256':digest(__file__)}
    record['non_finite_readback_encoding']='JSON strings inf/-inf/nan preserve readback sentinels; numeric depth arrays remain unchanged'
    save('cpu-asset-audit.json',record);return record

session=None
try:
    audit_record=audit();log('CPU_ASSET_AUDIT_OK')
    from session import B601Session
    # Reuse frozen repaired assets; do not regenerate shared robot/vial outputs.
    import prepare_visual_physics_assets as repair
    repaired_robot=repair.ROBOT;repaired_vial=repair.VIAL
    assert digest(repaired_robot)==json.loads(repaired_robot.with_suffix('.json').read_text())['sha256']
    repair.prepare=lambda:(repaired_robot,repaired_vial)
    # Task-local contact instrumentation, before scene objects are initialized.
    # Reporting only: no collider, mass, friction, drive or gravity changes.
    import robot_adapter
    original_install=robot_adapter.install
    def install_with_object_reports(composed):
        original_install(composed)
        from env.scene_manager.objects.rigid import RigidObject
        from pxr import PhysxSchema
        original_setup=RigidObject._setup_physics
        def setup(obj):
            value=original_setup(obj)
            PhysxSchema.PhysxContactReportAPI.Apply(obj.stage.GetPrimAtPath(obj.prim_path)).CreateThresholdAttr().Set(0.)
            return value
        RigidObject._setup_physics=setup
    robot_adapter.install=install_with_object_reports
    cfg={'task':'match_and_pick_from_conveyor','action_codec':'motion_action_v3','runtime_directory':str(RUN/'runtime'),'output_root':str(RUN),'robodojo_root':str(ROOT/'ora-runtime/robodojo-runtime/source/RoboDojo'),'asset_root':str(ROOT/'ora-runtime/robodojo-runtime/assets/Assets'),'physics_device':'cuda:0','renderer_gpu':0,'accept_eula':True,'required_revision':'ee67a1468510da7624a089164402359f2afc72c8','required_asset_revision':'a14409d7fae673c00499e01fd88b4457df6351b1','required_isaaclab_revision':'afca7b09d60d8beb9c1cb28b43066499940b969b','required_curobo_revision':'d17b54ce32cba095c0b000c4c58777075d11de0e','required_xpolicylab_revision':'432f82b1758c5b1202e42a3dfe014546dbc50871','headless':True,'workspace_bounds_m':{'x':[-1.5,1.5],'y':[-1.5,1.5],'z':[-.5,1.5]},'contact_approach_route':'global_precontact_then_local','execution_capture':{'enabled':False},'b601_motion_profile':'adaptive'}
    from ora.environment.benchmarks.robodojo_physics import physics_device_for
    cfg['physics_device']=physics_device_for('match_and_pick_from_conveyor')
    cfg['layout_id']=LAYOUT_ID
    cfg['no_model_diagnostic']=True
    assert cfg['physics_device']=='cpu','Original ORA conveyor physics lane changed'
    cfg['execution_capture']={'enabled':True,'fps':10,'queue_capacity':32}
    save('config.json',cfg)
    if os.environ.get('CONVEYOR_REPAIR_CHECK')=='1':
        sys.path.insert(0,str(HERE))
        from adapter import make_session
        session=make_session(cfg,RUN)
    else:session=B601Session(cfg,RUN)
    session.start();env=session.environment
    import numpy as np
    import omni.usd, usdrt
    from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema
    from scipy.spatial.transform import Rotation
    from PIL import Image
    from ora.environment.backends.robodojo.reachability import fk_link6
    from ora.environment.backends.robodojo.common import pose_error
    from ora.environment.backends.robodojo.ik import solve_ik
    from ora.environment.backends.robodojo.session import CAMERAS
    stage=omni.usd.get_context().get_stage()
    lm=env.scene_manager.layout_manager
    save('actual-seed-readback.json',{'requested_layout_id':LAYOUT_ID,'session_layout_id':session.layout_id,'loaded_layout_id':env.harness_loaded_layout_id,'environment_seeds':env.env_seeds,'source_layout':session.source.get('layout_file'),'inherited_robot_swap_layout_metadata':session.source.get('robot_swap',{}).get('layout'),'note':'Inherited robot_swap.layout is legacy metadata; authoritative loaded layout and environment seeds are recorded separately.'})
    assert session.layout_id==LAYOUT_ID and env.harness_loaded_layout_id==LAYOUT_ID
    save('planner-scene-readback.json',{'planners':{name:solver.scene_model for name,solver in env.robot_manager.ik_solver.items()},'scope':'Host-only diagnostic of the actual planner proxy; no scene correction applied.'})
    started=time.monotonic();zero=session._clock();frames=[];states=[]
    def arr(v):return v.detach().cpu().numpy() if hasattr(v,'detach') else np.asarray(v)
    def objects():
        rows={}
        for r in audit_record['inventory']:
            label=r['label'];name=lm.get_instance_name(0,label);obj=lm.get_scene_object(0,name)
            if r['kind']=='Dynamic':pos,q=obj.get_world_pose()
            else:
                from ora.environment.backends.robodojo.bridge import EvaluatorLayoutInput
                pos,q=EvaluatorLayoutInput(lm).get_instance_pose(0,label=label)
            rows[label]={'instance':name,'path':str(obj.prim_path),'position_m':arr(pos).tolist(),'quaternion_wxyz':arr(q).tolist()}
        return rows
    scene_contact_view=None;scene_contact_rows=[];scene_contact_health=[]
    try:
        sensor_paths=[str(lm.get_scene_object(0,lm.get_instance_name(0,r['label'])).prim_path) for r in audit_record['inventory'] if r['kind']=='Rigid']
        contact_filters=session.drive_diagnostics.contact_paths['left'][1]
        art=env.robot_manager.robot_key[0]
        scene_contact_view=art._physics_sim_view.create_rigid_contact_view(sensor_paths,filter_patterns=[contact_filters]*len(sensor_paths),max_contact_data_count=16384)
        assert scene_contact_view.sensor_count==len(sensor_paths) and scene_contact_view.filter_count==len(contact_filters)
        save('scene-contact-capabilities.json',{'available':True,'sensor_paths':sensor_paths,'filters':contact_filters,'sampling':'initial and saved state snapshots; not continuous all-pair coverage'})
    except Exception as exc:
        save('scene-contact-capabilities.json',{'available':False,'error':repr(exc)})
    def sample_scene_contacts(label):
        if scene_contact_view is None:return
        forces,points,normals,seps,counts,starts=map(arr,scene_contact_view.get_contact_data(dt=.004))
        net=arr(scene_contact_view.get_net_contact_forces(dt=.004))
        scene_contact_health.append({'label':label,'physics_step':session._clock(),'point_count':int(counts.sum()),'net_contact_forces_N':net.tolist(),'max_net_force_N':float(np.linalg.norm(net,axis=-1).max())})
        save('scene-contact-health.json',scene_contact_health)
        for i,j in np.argwhere(counts>0):
            begin=int(starts[i,j]);end=begin+int(counts[i,j])
            scene_contact_rows.append({'label':label,'physics_step':session._clock(),'actor0':sensor_paths[i],'actor1':contact_filters[j],'contacts':[{'normal_force_N':float(forces[k].item()),'separation_m':float(seps[k].item()),'point_m':points[k].tolist()} for k in range(begin,end)]})
        save('scene-contact-snapshots.json',scene_contact_rows)
    def state(label):
        sample_scene_contacts(label)
        row={'label':label,'physics_step':session._clock(),'simulation_seconds':(session._clock()-zero)*.004,'project_seconds':time.monotonic()-started,'objects':objects(),'robot':session._proprioception()}
        row['arm_joint_velocity_rad_s']={arm:arr(env.robot_manager.robot_key[env.robot_manager.robot_list.index(robot)].data.joint_vel)[0][[env.robot_manager.robot_key[env.robot_manager.robot_list.index(robot)].joint_names.index(name) for name in robot.arm_joints_name]].tolist() for arm,robot in session.robots.items()}
        states.append(row);save('state-timeline.json',states);return row
    def raw_snapshot(label,publish=True):
        before=session._clock();row=state(label);root=RUN/'screenshots'/label;root.mkdir(parents=True)
        raw=env.get_obs();camera_stats={}
        for public,src in CAMERAS.items():
            d=raw['vision'][src];rgb=np.asarray(d['color'])[...,:3].astype(np.uint8);depth=np.asarray(d['depth'],dtype=np.float32)
            Image.fromarray(rgb).save(root/(public+'.png'))
            buffer=io.BytesIO();np.save(buffer,depth,allow_pickle=False)
            with zipfile.ZipFile(root/(public+'-depth-m.npz'),'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
                archive.writestr('depth.npy',buffer.getvalue())
            k,c2w=session._calibration(src)
            good=np.isfinite(depth)&(depth>0)
            camera_stats[public]={'resolution':list(rgb.shape),'rgb_std':float(rgb.std()),'depth_dtype':str(depth.dtype),'depth_shape':list(depth.shape),'valid_depth_fraction':float(good.mean()),'valid_depth_range_m':[float(depth[good].min()),float(depth[good].max())] if good.any() else None,'intrinsic_cv':arr(k).tolist(),'cam2world_cv':arr(c2w).tolist(),'calibration_source':'current simulated sensor/render product; not independently measured'}
        assert session._clock()==before,'observation advanced physics'
        render_gate=env.capture_manager._robot_geometry_gate()
        save('screenshots/'+label+'/diagnostics.json',{'state':row,'cameras':camera_stats,'render_geometry':render_gate})
        frames.append({'label':label,'simulation_seconds':row['simulation_seconds'],'project_seconds':row['project_seconds'],'root':str(root)})
        save('media-frames.json',frames)
        if publish:
            payload,_=session.observe(RUN/'observations')
            save('screenshots/'+label+'/published-observation.json',{'observation_id':payload['observation_id']})
        log('SNAPSHOT',label,row['simulation_seconds'],{k:round(v['valid_depth_fraction'],3) for k,v in camera_stats.items()})
        return row,camera_stats,render_gate
    results['checks']['start_and_reset']={'passed':True,'scene_registration':env.scene_registration,'step_limit':env.step_lim,'dt_s':env.dt,'instruction':session._task_instruction()}
    initial,cameras,gate=raw_snapshot('initial')
    stage.GetRootLayer().Export(str(RUN/'loaded-scene.usda'))
    results['checks']['rgbd']={'passed':all(c['valid_depth_fraction']>.5 and c['rgb_std']>1 for c in cameras.values()),'cameras':cameras}
    results['checks']['drive']={'passed':True,'readback':session.drive_diagnostics.config,'source_limits_nm':[36,36,36,14,14,14]}
    # Static physical/collision configuration, without claiming AABB == penetration.
    colliders=[];surfaces=[]
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            api=PhysxSchema.PhysxCollisionAPI(prim)
            mesh=UsdPhysics.MeshCollisionAPI(prim)
            colliders.append({'path':str(prim.GetPath()),'enabled':UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get(),'approximation':mesh.GetApproximationAttr().Get() if mesh else None,'contact_offset_m':api.GetContactOffsetAttr().Get() if api else None,'rest_offset_m':api.GetRestOffsetAttr().Get() if api else None})
        attrs={a.GetName():a.Get() for a in prim.GetAttributes() if 'surfaceVelocity' in a.GetName()}
        if attrs:surfaces.append({'path':str(prim.GetPath()),'attributes':attrs})
    save('scene-physics-config.json',{'colliders':colliders,'surface_velocity':surfaces,'gravity':env.sim.sim.cfg.gravity if hasattr(env.sim.sim,'cfg') else None,'initial_penetration_status':'unknown until available contact separations; AABB not a certificate'})
    # Live PhysX versus Fabric transforms, including off-camera links.
    def geometry(label):
        hierarchy=env.camera_manager.cameras[0][0]._prim_view._get_fabric_hierarchy();hierarchy.update_world_xforms();rows=[]
        finger_fk=[];joint_state=[]
        import xml.etree.ElementTree as ET
        tree=ET.parse(ROOT/'work/ora-b601-pickup/robot/robot.urdf').getroot()
        for arm,robot in session.robots.items():
            art=env.robot_manager.robot_key[env.robot_manager.robot_list.index(robot)]
            poses=arr(art.root_physx_view.get_link_transforms())[0]
            physical={name:pose for name,pose in zip(art.body_names,poses)}
            q=arr(art.data.joint_pos)[0];joint_positions=dict(zip(art.joint_names,q))
            joint_state.append({'arm':arm,'joint_names':list(art.joint_names),'positions':q.tolist(),'limits':arr(art.data.joint_pos_limits)[0].tolist(),'fixed_base':art.is_fixed_base})
            transforms={'base_link':np.eye(4)}
            for j in tree.findall('joint'):
                parent=j.find('parent').get('link');child=j.find('child').get('link')
                origin=j.find('origin');m=np.eye(4)
                if origin is not None:
                    m[:3,:3]=Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).as_matrix()
                    m[:3,3]=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
                axis=j.find('axis');a=np.fromstring(axis.get('xyz'),sep=' ') if axis is not None else np.array([1,0,0])
                change=np.eye(4);v=joint_positions.get(j.get('name'),0)
                if j.get('type') in ('revolute','continuous'):change[:3,:3]=Rotation.from_rotvec(a*v).as_matrix()
                elif j.get('type')=='prismatic':change[:3,3]=a*v
                transforms[child]=transforms[parent]@m@change
            p=physical['base_link'];base=np.eye(4);base[:3,:3]=Rotation.from_quat(p[3:]).as_matrix();base[:3,3]=p[:3]
            for link in ('gripper_end','gripper_left','gripper_right'):
                predicted=base@transforms[link];p=physical[link]
                finger_fk.append({'arm':arm,'link':link,'position_m':float(np.linalg.norm(predicted[:3,3]-p[:3])),'rotation_rad':float(Rotation.from_matrix(predicted[:3,:3].T@Rotation.from_quat(p[3:]).as_matrix()).magnitude())})
            for path,pose in zip(art.root_physx_view.link_paths[0],arr(art.root_physx_view.get_link_transforms())[0]):
                actual=np.eye(4);actual[:3,:3]=Rotation.from_quat(pose[3:]).as_matrix();actual[:3,3]=pose[:3]
                fabric=np.asarray(hierarchy.get_world_xform(usdrt.Sdf.Path(path))).T
                rows.append({'arm':arm,'link':path,'position_m':float(np.linalg.norm(fabric[:3,3]-actual[:3,3])),'rotation_rad':float(Rotation.from_matrix(actual[:3,:3].T@fabric[:3,:3]).magnitude())})
        fk=[]
        for arm,value in session._proprioception()['end_effectors'].items():
            pe,re=pose_error(value['pose_xyz_xyzw'],fk_link6(session,arm,value['arm_joint_qpos']));fk.append({'arm':arm,'position_m':pe,'rotation_rad':re})
        result={'label':label,'fabric_physx':rows,'urdf_fk_tcp':fk,'urdf_finger_fk_vs_physx':finger_fk,'joint_state':joint_state,'rtx_render_gate':env.capture_manager._robot_geometry_gate()};save('geometry-'+label+'.json',result);return result
    results['checks']['geometry_initial']=geometry('initial')
    session.drive_diagnostics.context={'action_id':'host-initial-contact-sample','segment':'initial-settled-state'}
    session.drive_diagnostics.sample()
    session.drive_diagnostics.context=None
    # Wall time and extra render calls must not advance the conveyor/physical clock.
    before=state('pause-before');time.sleep(2)
    for _ in range(8):env.render()
    after=state('pause-after')
    drift={k:float(np.linalg.norm(np.array(v['position_m'])-before['objects'][k]['position_m'])) for k,v in after['objects'].items()}
    results['checks']['pause']={'passed':before['physics_step']==after['physics_step'] and max(drift.values())<1e-8,'wall_wait_s':2,'extra_renders':8,'before_step':before['physics_step'],'after_step':after['physics_step'],'object_drift_m':drift,'semantics':'physics advances only through explicit host/native ticks; wall wait/render alone freezes belt'}
    # Numerical endpoint IK maps a task-relevant belt strip. Not a path certificate.
    reach=[]
    down=Rotation.from_euler('y',90,degrees=True).as_quat().tolist()
    for arm,current in session._proprioception()['end_effectors'].items():
        for x in (-.4,-.2,0,.2,.4):
            target=[x,-.05,.88]+down
            result=solve_ik(session,arm,target)
            reach.append({'arm':arm,'target_xyz_xyzw':target,'ik_status':result['ik_status'],'selection':result['ik_selection']})
    save('conveyor-reachability.json',{'scope':'host-only numerical endpoint IK; original table/self/other-arm screens; conveyor scene path collision not certified','checks':reach})
    results['checks']['reachability']={'successes':sum(v['ik_status']=='Success' for v in reach),'total':len(reach)}
    # A fixed yaw/downward approach is not an embodiment workspace test.
    # Sweep generic robot-only orientations and safe heights, without grasping.
    expanded=[]
    for arm in ('left','right'):
        x=-.3 if arm=='left' else .3
        for z in (1.08,.98,.88):
            for pitch in (45,70,90):
                for yaw in (-90,0,90,180):
                    quat=(Rotation.from_euler('z',yaw,degrees=True)*Rotation.from_euler('y',pitch,degrees=True)).as_quat().tolist()
                    target=[x,-.05,z]+quat
                    answer=solve_ik(session,arm,target)
                    expanded.append({'arm':arm,'position_m':target[:3],'orientation_xyzw':quat,'pitch_deg':pitch,'yaw_deg':yaw,'ik_status':answer['ik_status'],'selection':answer['ik_selection']})
        log('REACH_SWEEP',arm,sum(r['ik_status']=='Success' for r in expanded if r['arm']==arm),'/ 36')
    save('expanded-reachability.json',{'scope':'generic host-only pitch/yaw endpoint sweep; not task history or scene path clearance','checks':expanded})
    results['checks']['expanded_reachability']={'successes':sum(r['ik_status']=='Success' for r in expanded),'total':len(expanded)}
    # Small Cartesian motions and empty gripper cycles through original receipts.
    from ora.orchestrator.action_executor import execute_runtime_action
    actions=[]
    def execute(kind,args):
        payload,_=session.observe(RUN/'observations');oid=payload['observation_id'];obs=RUN/'observations'/oid/'observation.json'
        action={'schema':'ora-motion-action.v3','action_id':'host-compat-'+str(len(actions)),'action':kind,'arguments':args,'observation_id':oid,'bound_observation_sha256':digest(obs)}
        log('ACTION_BEGIN',kind,args)
        receipt=execute_runtime_action(session,action)
        actions.append({'request':action,'result':receipt,'state':state('after-'+str(len(actions)))})
        save('action-checks.json',actions);log('ACTION_END',kind,receipt.get('receipt',{}).get('execution_status'))
        raw_snapshot('action-'+str(len(actions)),publish=False)
        return receipt
    before_arm=session._proprioception()
    for arm in ('left','right'):
        pose=list(session._proprioception()['end_effectors'][arm]['pose_xyz_xyzw']);pose[2]+=.02
        execute('move_pose',{'targets':{arm:{'position_m':pose[:3],'orientation_xyzw':pose[3:]}},'interactions':{arm:'precision'}})
        execute('set_gripper',{'targets':{arm:'close'}})
        execute('set_gripper',{'targets':{arm:'open'}})
    if os.environ.get('CONVEYOR_REACH_SWEEP_ONLY')=='1':
        for arm in ('left','right'):
            viable=[r for r in expanded if r['arm']==arm and r['ik_status']=='Success' and r['position_m'][2]>=.98]
            if viable:
                chosen=viable[0]
                try:
                    execute('move_pose',{'targets':{arm:{'position_m':chosen['position_m'],'orientation_xyzw':chosen['orientation_xyzw']}},'interactions':{arm:'free_space'}})
                except Exception as exc:
                    results['checks'].setdefault('belt_approach_refusals',[]).append({'arm':arm,'target':chosen,'error':repr(exc)})
                    log('BELT_APPROACH_REFUSED',arm,repr(exc))
                    if session.fault_reason:break
        raw_snapshot('belt-overhead-empty-approach')
        results['checks']['empty_belt_approach_actions']=actions[6:]
    results['checks']['motion_actions']={'count':len(actions),'receipts':[a['result'] for a in actions]}
    results['checks']['geometry_after_motion']=geometry('after-motion')
    # Conveyor/hold probe: 24 simulated seconds, no object repositioning.
    belt_start=state('belt-start');belt_samples=[]
    session.drive_diagnostics.context={'action_id':'host-conveyor-hold','segment':'belt-and-gravity-hold'}
    hold_steps=4 if os.environ.get('CONVEYOR_REACH_SWEEP_ONLY')=='1' and not SINGLE_SEED_DIAGNOSTIC else 48
    for n in range(hold_steps):
        for _ in range(125):env.sim_step(render=False)
        row=state('belt-'+str(n+1));belt_samples.append(row)
        if n%2==1:raw_snapshot('belt-%02d'%(n+1),publish=False)
    session.drive_diagnostics.context=None
    belt_end=raw_snapshot('belt-end')[0]
    speeds={k:(np.array(belt_end['objects'][k]['position_m'])-belt_start['objects'][k]['position_m']).tolist() for k in belt_start['objects']}
    hold={}
    for arm,v in belt_start['robot']['end_effectors'].items():
        q0=np.array(v['arm_joint_qpos']);q1=np.array(belt_end['robot']['end_effectors'][arm]['arm_joint_qpos'])
        hold[arm]={'max_joint_drift_rad':float(abs(q1-q0).max()),'tcp_drift_m':float(np.linalg.norm(np.array(v['pose_xyz_xyzw'][:3])-np.array(belt_end['robot']['end_effectors'][arm]['pose_xyz_xyzw'][:3])))}
    results['checks']['conveyor']={'simulated_duration_s':hold_steps*.5,'object_displacement_m':speeds,'surface_velocity':surfaces,'sample_count':len(belt_samples),'measured_velocity_requires_supported_intervals':True}
    results['checks']['gravity_hold']={'duration_sim_s':hold_steps*.5,'arms':hold}
    # Evaluate unchanged official predicate at actual states, no fake lift.
    rm=env.reward_manager;rm.step(env_idx_list=[0])
    results['checks']['official_evaluator']={'registered':env.reward_registered,'check_list':rm.check_list,'reward':rm.get_reward(final_check=False),'task_success_claimed':False}
    results['checks']['geometry_end']=geometry('end')
    save('private-contacts.json',{'capabilities':json.loads((RUN/'private-drive-diagnostics/contact-capabilities.json').read_text()),'events':session.drive_diagnostics.contacts,'errors':session.drive_diagnostics.errors,'scope':'robot contact views only; object-belt contact separation not captured by this view'})
    results['limitations']=['Only original layout 0 dynamically tested; other layouts asset audit only.','Numerical endpoint IK and small empty-arm motions do not certify a full scene collision-free trajectory.','Finger aperture, tactile force and camera extrinsics are simulation/design references, not independent physical calibration.','No task grasp performed; success rate and complete conveyor pick remain untested.','Contact absence does not prove no penetration/tunnelling. Object-belt initial separation requires additional instrumentation.','Pre-existing SAM3/Contact-GraspNet services may remain resident; this run never starts, loads or calls them.']
    results['limitations'][0]=f'Only evaluation partition 0, layout/reset seed {LAYOUT_ID} dynamically tested in this run.'
    results['completed']=True
except BaseException:
    results.update(completed=False,error=traceback.format_exc());log(results['error']);save('error.json',{'error':results['error']})
finally:
    results['loaded_forbidden_modules']=[m for m in sys.modules if any(m==p or m.startswith(p+'.') for p in BLOCKED)]
    results['process_pid']=os.getpid()
    try:
        results['gpu_during'] = subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],capture_output=True,text=True,timeout=60).stdout
        save('loaded-modules.json',{'modules':sorted(sys.modules),'forbidden':results['loaded_forbidden_modules'],'blocked_prefixes':BLOCKED})
        if session and getattr(session,'drive_diagnostics',None):session.drive_diagnostics.close()
        if session and getattr(session,'_execution_recorder',None):
            session._capture_execution_boundary('terminal')
            session._execution_recorder.close()
        if session and hasattr(session,'encoder_history'):
            from controller import velocity_feedback
            save('velocity-feedback-final.json',{a:velocity_feedback(session,a) for a in session.robots})
        save('result.json',results)
    except BaseException:log(traceback.format_exc())
    log('FINAL',results.get('completed'),RUN);sys.stdout.flush();sys.stderr.flush()
    # Established host Kit teardown can hang. Closed evidence precedes exit;
    # parent keeps the shared lock until this process has actually exited.
    os._exit(0 if results.get('completed') else 1)
