"""Private engineering diagnostic. Never mount this code/data into experiment CLI."""
import argparse,hashlib,importlib.abc,json,os,subprocess,sys,time,traceback,uuid
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path[:0]=[str(ROOT/'work'),str(ROOT/'ORA'),str(ROOT/'work/ora-b601-pickup')]
class NoModels(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if any(x in fullname.lower() for x in ('sam3','contact_graspnet','contact_grasp','grounding_grasp','transformers','openai','anthropic')):
            raise ImportError('Compatibility diagnostic forbids model/LLM module: '+fullname)
sys.meta_path.insert(0,NoModels())
from isaac_storage import require_data_path
from compat_session import StackB601Session,config

def save(p,v):
    q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(v,indent=2,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x))+'\n');q.replace(p)
def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);run=require_data_path(p.parse_args().run)
    started=time.monotonic();s=None;result={'llm_called':False,'grasp_models_loaded':False,'host_only':True,'official_benchmark':False,'checks':{}}
    cfg=config(run);save(run/'config.json',cfg)
    files=list((ROOT/'work/ora-b601-pickup').glob('*.py'))+list(HERE.glob('*.py'))
    save(run/'source-hashes-before.json',{str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in files})
    code=1
    try:
        import numpy as np,torch
        from scipy.spatial.transform import Rotation
        from ora.orchestrator.action_executor import execute_runtime_action
        from ora.environment.backends.robodojo.ik import solve_ik
        from ora.environment.backends.robodojo.common import pose_error
        from ora.environment.backends.robodojo.reachability import fk_link6
        from camera_adapter import check_observation
        from robot_adapter import arm_effort_limits,arm_drive_gains
        s=StackB601Session(cfg,run);print('STARTING',flush=True);s.start();env=s.environment
        result['checks']['scene_load_reset']='passed'
        # Acquisition-completion + 0.1 seconds wall clock during motion.
        recorder=s._execution_recorder;original_capture=recorder.capture;last_capture=[time.monotonic()]
        recorder.due=lambda **kwargs:time.monotonic()-last_capture[0]>=.1
        def wall_capture(*a,**kw):
            r=original_capture(*a,**kw)
            if r:last_capture[0]=time.monotonic()
            return r
        recorder.capture=wall_capture
        import omni.usd,usdrt
        from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema
        stage=omni.usd.get_context().get_stage()
        arts={a:env.robot_manager.robot_key[env.robot_manager.robot_list.index(robot)] for a,robot in s.robots.items()}
        def array(v):return v.detach().cpu().numpy() if hasattr(v,'detach') else np.asarray(v)
        def objects():
            out={}
            for label in ('block_0','block_1','block_2'):
                lm=env.reward_manager.func_parser.layout_manager;name=lm.get_instance_name(label=label,env_idx=0);pos,q=lm.get_instance_pose(inst_name=name,env_idx=0)
                out[label]={'instance':name,'position':array(pos).tolist(),'quaternion_wxyz':array(q).tolist()}
            return out
        def evaluator():
            rm=env.reward_manager;fp=rm.func_parser
            vals={}
            for key,spec in [('stacked',rm.is_stacked(['block_0','block_1','block_2'],xy_threshold=.0175,in_order=True)),('both_home',rm.all_robot_back_to_origin())]:
                name,args=spec;vals[key]=getattr(fp,name)({**args,'env_idx':0})
            env.run_reward();return vals
        from host_checks import evaluator_contract,support_geometry
        contract=evaluator_contract(env);save(run/'evaluator-contract-checks.json',contract);assert contract['passed']
        cats=env.reward_manager.func_parser.get_label_cat_index(['block_0','block_1','block_2'])
        instruction=s._task_instruction();assert [int(x[0]) for x in cats]==[1,7,8]
        result['checks']['language_order']={'categories':cats,'bottom_to_top':['blue','yellow','orange'],'instruction':instruction,'passed':True}
        save(run/'task-contract.json',{'instruction':instruction,'initial_evaluator':evaluator(),'private_objects':objects(),'original_evaluator_unmodified':True})
        read=s.drive_diagnostics.config;stiff,damp=arm_drive_gains()
        for arm,row in read.items():
            assert not row['gravity_disabled_config'] and all(v is False for v in row['gravity_disabled_by_body'].values())
            for name,val in arm_effort_limits().items():
                i=row['joint_names'].index(name);assert abs(row['effort_limit'][i]-val)<1e-5
                assert abs(row['stiffness'][i]-stiff[name])<1e-4
            assert np.all(np.asarray(row['body_mass_kg'])>0)
        result['checks']['gravity_drive_readback']={'passed':True,'effort_Nm':arm_effort_limits(),'gains':stiff}
        save(run/'joint-layout.json',{a:{'base_pose':array(art.data.root_state_w[0,:7]),'fixed_base':art.is_fixed_base,'joint_names':art.joint_names,'joint_limits':array(art.data.joint_pos_limits),'joint_pos':array(art.data.joint_pos)} for a,art in arts.items()})
        collisions=[]
        for prim in Usd.PrimRange.Stage(stage):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                api=PhysxSchema.PhysxCollisionAPI(prim)
                collisions.append({'path':str(prim.GetPath()),'enabled':UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get(),
                    'approximation':UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() if prim.HasAPI(UsdPhysics.MeshCollisionAPI) else 'primitive',
                    'contact_offset':api.GetContactOffsetAttr().Get() if api else None,'rest_offset':api.GetRestOffsetAttr().Get() if api else None})
        save(run/'collision-inventory.json',collisions)
        camera_records=[];geometry_records=[]
        def snapshot(label):
            obs,_=s.observe(run/'observations');folder=run/'observations'/obs['observation_id']
            cameras={}
            from sensor_diagnostics import depth_stats
            for name in ('head','left_wrist','right_wrist'):
                depth=np.load(folder/name/'depth-m.npy')
                cameras[name]=depth_stats(depth)
                from PIL import Image
                Image.open(folder/name/'rgb.png').save(run/(label+'-'+name+'.png'))
            checks=check_observation(obs,folder)
            camera_records.append({'label':label,'observation_id':obs['observation_id'],'cameras':cameras,'mount_checks':checks})
            assert all(v['valid_fraction']>0 for v in cameras.values()) and all(x['passed'] for x in checks)
            save(run/'camera-checks.json',camera_records)
            cam=env.camera_manager.cameras[0][0];hier=cam._prim_view._get_fabric_hierarchy();hier.update_world_xforms();rows=[]
            for arm,art in arts.items():
                for path,pose in zip(art.root_physx_view.link_paths[0],array(art.root_physx_view.get_link_transforms())[0]):
                    fab=np.asarray(hier.get_world_xform(usdrt.Sdf.Path(path))).T
                    pos=float(np.linalg.norm(fab[:3,3]-pose[:3]));rot=float(Rotation.from_matrix(Rotation.from_quat(pose[3:]).as_matrix().T@fab[:3,:3]).magnitude())
                    rows.append({'arm':arm,'link':path,'fabric_position_error_m':pos,'fabric_rotation_error_rad':rot,'passed':pos<.0005 and rot<.002})
                state=obs['proprioception']['end_effectors'][arm];pos,rot=pose_error(state['pose_xyz_xyzw'],fk_link6(s,arm,state['arm_joint_qpos']))
                rows.append({'arm':arm,'controlled_link':'gripper_end','fk_position_error_m':pos,'fk_rotation_error_rad':rot,'passed':pos<.002 and rot<.02})
            geometry_records.append({'label':label,'checks':rows});save(run/'visual-physics-checks.json',geometry_records)
            assert all(x['passed'] for x in rows)
            save(run/(label+'-state.json'),{'step':s._clock(),'proprioception':s._proprioception(),'objects':objects(),'evaluator':evaluator()})
            print('SNAPSHOT',label,flush=True)
            return obs
        snapshot('initial')
        # Snapshot the generated scene privately without changing the source USD.
        stage.GetRootLayer().Export(str(run/'scene-root.usda'))
        hold_before=s._proprioception();obj_before=objects()
        diag=s.drive_diagnostics;diag.context={'action_id':'gravity-hold','segment':'gravity-hold'}
        for _ in range(250):env.sim_step(render=False)
        diag.context=None
        hold_after=s._proprioception();obj_after=objects()
        save(run/'block-support-check.json',support_geometry(obj_before,obj_after))
        drift={a:float(np.max(np.abs(np.array(hold_after['end_effectors'][a]['arm_joint_qpos'])-hold_before['end_effectors'][a]['arm_joint_qpos']))) for a in arts}
        save(run/'gravity-hold.json',{'simulation_seconds':1.,'joint_drift_rad':drift,'before':hold_before,'after':hold_after,'objects_before':obj_before,'objects_after':obj_after,'contacts':diag.contacts,'errors':diag.errors})
        result['checks']['gravity_hold']={'max_joint_drift_rad':drift,'passed':max(drift.values())<.02}
        diag.samples=[];diag.contacts=[]
        motions=[]
        def execute(kind,arguments):
            obs,_=s.observe(run/'observations');f=run/'observations'/obs['observation_id']/'observation.json'
            action={'schema':'ora-motion-action.v3','action_id':'compat-'+uuid.uuid4().hex,'action':kind,'arguments':arguments,'observation_id':obs['observation_id'],'bound_observation_sha256':hashlib.sha256(f.read_bytes()).hexdigest()}
            out=execute_runtime_action(s,action);motions.append(out);save(run/'motion-receipts.json',motions)
            print('ACTION',kind,out.get('receipt',{}).get('execution_status'),flush=True)
            return out
        for arm in ('left','right'):
            before=s._proprioception()['end_effectors'][arm];target=list(before['pose_xyz_xyzw']);target[2]+=.025
            execute('move_pose',{'targets':{arm:{'position_m':target[:3],'orientation_xyzw':target[3:]}},'interactions':{arm:'precision'}})
            after=s._proprioception()['end_effectors'][arm]
            assert np.linalg.norm(np.array(after['pose_xyz_xyzw'][:3])-target[:3])<.01
            execute('set_gripper',{'targets':{arm:'close'}})
            assert s._proprioception()['end_effectors'][arm]['gripper']<.1
            execute('set_gripper',{'targets':{arm:'open'}})
            assert s._proprioception()['end_effectors'][arm]['gripper']>.9
            snapshot(arm+'-moved')
        execute('recover_motion',{'targets':{'left':'home','right':'home'}})
        snapshot('returned')
        result['checks']['native_motion_gripper_recovery']={'passed':True,'evaluator':evaluator(),'receipt_count':len(motions)}
        # IK queries alone do not certify paths or physical grasp/contact.
        work=[];quat=Rotation.from_euler('y',90,degrees=True).as_quat().tolist()
        points=[('stack_center',[0.,-.12,1.0]),('stack_high',[0.,-.12,1.08])]
        for label,obj in obj_before.items():points.append((label+'-precontact',obj['position'][:2]+[.90]))
        for arm in ('left','right'):
            for label,xyz in points:
                solved=solve_ik(s,arm,xyz+quat)
                work.append({'arm':arm,'point':label,'pose':xyz+quat,'ik_status':solved['ik_status'],'selection':solved['ik_selection']})
                save(run/'workspace-ik.json',work)
        result['checks']['workspace_ik']={'successes':sum(x['ik_status']=='Success' for x in work),'total':len(work),'path_execution':'not tested for workspace samples'}
        snapshot('final')
        s._capture_execution_boundary('terminal');s._execution_recorder.close()
        result['checks']['camera_rgbd_render_fk']={'passed':True,'observations':len(camera_records)}
        result['models_modules_loaded']=[x for x in sys.modules if any(k in x.lower() for k in ('sam3','contact_graspnet','grounding_grasp','openai','anthropic'))]
        assert not result['models_modules_loaded']
        result['gpu_during']=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,name,used_memory','--format=csv'],text=True)
        result['task_success_tested']=False
        result['limitations']=['No LLM or grasp model; diagnostic motion is not task success','No object grasp, release stability or full stack trajectory/contact test','No all-volume/tunnelling collision guarantee','Renderer calibration is simulation-derived; physical finger force/aperture uncalibrated']
        result['completed']=True;code=0
    except BaseException:
        result['completed']=False;result['error']=traceback.format_exc();traceback.print_exc()
    finally:
        if s and getattr(s,'drive_diagnostics',None):s.drive_diagnostics.close()
        if s and getattr(s,'_execution_recorder',None):s._execution_recorder.close()
        result['elapsed_wall_seconds']=time.monotonic()-started
        save(run/'result.json',result)
        save(run/'source-hashes-after.json',{str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in files})
        print('DIAGNOSTIC_DONE',code,run,flush=True)
        sys.stdout.flush();sys.stderr.flush();os._exit(code)
if __name__=='__main__':main()
