"""Only remaining checks after compat-1ba225c8; no repetition of empty-jaw tests."""
import argparse,hashlib,json,os,subprocess,sys,time,traceback,uuid
from pathlib import Path
from diagnose import NoModels,save,ROOT,HERE
from isaac_storage import require_data_path
from compat_session import StackB601Session,config

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);run=require_data_path(parser.parse_args().run)
    result={'host_only':True,'llm_called':False,'grasp_models_loaded_by_this_run':False,'prior_evidence_run':'compat-1ba225c8','checks':{},'task_success_tested':False}
    s=None;code=1;started=time.monotonic();cfg=config(run);save(run/'config.json',cfg)
    save(run/'source-hashes.json',{str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in list(HERE.glob('*.py'))+list((ROOT/'work/ora-b601-pickup').glob('*.py'))})
    try:
        import numpy as np
        from scipy.spatial.transform import Rotation
        from ora.orchestrator.action_executor import execute_runtime_action
        from ora.environment.backends.robodojo.ik import solve_ik
        from camera_adapter import check_observation,restore_declared_mounts
        from render_geometry_gate import install as install_render_gate
        s=StackB601Session(cfg,run);s.start();env=s.environment
        recorder=s._execution_recorder;capture=recorder.capture;last=[time.monotonic()]
        recorder.due=lambda **kwargs:time.monotonic()-last[0]>=.1
        def captured(*a,**kw):
            r=capture(*a,**kw)
            if r:last[0]=time.monotonic()
            return r
        recorder.capture=captured
        camera_rows=[]
        def observe(label):
            obs,_=s.observe(run/'observations');folder=run/'observations'/obs['observation_id'];row={'label':label,'id':obs['observation_id'],'cameras':{},'mount_checks':check_observation(obs,folder)}
            from PIL import Image
            from sensor_diagnostics import depth_stats
            for name in ('head','left_wrist','right_wrist'):
                Image.open(folder/name/'rgb.png').save(run/(label+'-'+name+'.png'))
                row['cameras'][name]=depth_stats(np.load(folder/name/'depth-m.npy'))
            assert all(x['passed'] for x in row['mount_checks']) and all(x['valid_fraction']>0 for x in row['cameras'].values())
            camera_rows.append(row);save(run/'camera-checks.json',camera_rows)
            save(run/(label+'-state.json'),{'proprioception':s._proprioception(),'clock':s._clock()})
            print('SNAPSHOT',label,flush=True);return obs,folder
        receipts=[]
        def execute(kind,args):
            obs,folder=observe('before-'+str(len(receipts)))
            action={'schema':'ora-motion-action.v3','action_id':'remaining-'+uuid.uuid4().hex,'action':kind,'arguments':args,
                'observation_id':obs['observation_id'],'bound_observation_sha256':hashlib.sha256((folder/'observation.json').read_bytes()).hexdigest()}
            out=execute_runtime_action(s,action);receipts.append(out);save(run/'motion-receipts.json',receipts);print('ACTION',kind,out['receipt']['execution_status'],flush=True);return out['receipt']
        # A simultaneous displacement is the prerequisite for testing simultaneous
        # recovery, not a replay of the previous individual empty-jaw checks.
        current=s._proprioception()['end_effectors'];targets={}
        for arm,value in current.items():
            pose=list(value['pose_xyz_xyzw']);pose[2]+=.020
            targets[arm]={'position_m':pose[:3],'orientation_xyzw':pose[3:]}
        receipt=execute('move_pose',{'targets':targets,'interactions':{a:'precision' for a in targets}})
        assert receipt['execution_status']=='reached'
        receipt=execute('recover_motion',{'targets':{'left':'home','right':'home'}})
        errors={a:float(np.linalg.norm(np.array(s._proprioception()['end_effectors'][a]['pose_xyz_xyzw'][:3])-s.home_poses[a][:3])) for a in targets}
        rm=env.reward_manager;fp=rm.func_parser;name,args=rm.all_robot_back_to_origin();home=fp.all_robot_back_to_origin({**args,'env_idx':0})
        result['checks']['simultaneous_recovery']={'execution_status':receipt['execution_status'],'position_error_m':errors,'original_both_home_predicate':home,'passed':receipt['execution_status']=='reached' and home==1. and max(errors.values())<.01}
        assert result['checks']['simultaneous_recovery']['passed']
        observe('returned')
        quat=Rotation.from_euler('y',90,degrees=True).as_quat().tolist();workspace=[]
        points=[('stack_center',[0.,-.12,1.0]),('stack_high',[0.,-.12,1.08])]
        lm=env.reward_manager.func_parser.layout_manager
        for label in ('block_0','block_1','block_2'):
            pos,_=lm.get_instance_pose(label=label,env_idx=0);points.append((label+'-hover',[float(pos[0]),float(pos[1]),.95]))
        for arm in ('left','right'):
            for label,xyz in points:
                solved=solve_ik(s,arm,xyz+quat)
                workspace.append({'arm':arm,'point':label,'pose':xyz+quat,'ik_status':solved['ik_status'],'ik_selection':solved['ik_selection'],'joint_target':solved['joint_target']})
                save(run/'workspace-ik.json',workspace);print('IK',arm,label,solved['ik_status'],flush=True)
        result['checks']['workspace_ik']={'successful':sum(x['ik_status']=='Success' for x in workspace),'total':len(workspace),'samples':workspace}
        # Execute only a safe, high central hover accepted by the normal path
        # screens. No finger closure or object manipulation in the workspace.
        candidate=next((x for x in workspace if x['point']=='stack_center' and x['ik_status']=='Success'),None)
        if candidate:
            arm=candidate['arm'];pose=candidate['pose']
            receipt=execute('move_free_space',{'targets':{arm:{'position_m':pose[:3],'orientation_xyzw':pose[3:]}},'interactions':{arm:'free_space'}})
            result['checks']['central_hover']={'arm':arm,'status':receipt['execution_status'],'failure_code':receipt.get('failure_code')}
            observe('workspace-hover')
            # Physical path refusal remains a result, not a request to bypass screens.
            if receipt['execution_status']=='reached':
                receipt=execute('recover_motion',{'targets':{arm:'home'}})
                result['checks']['hover_recovery']={'status':receipt['execution_status'],'failure_code':receipt.get('failure_code')}
        else:result['checks']['central_hover']={'status':'not_executed','reason':'no center IK admitted'}
        s._capture_execution_boundary('terminal');recorder.close();env.execution_capture_callback=None
        s.drive_diagnostics.close()
        # Repeated reset: upstream readiness log is exclusive-create. Archive
        # only this run's first readiness record; source/historical data unchanged.
        registration_before=env._verify_scene_identities()
        readiness=run/'render-readiness.jsonl'
        if readiness.exists():readiness.replace(run/'initial-render-readiness.jsonl')
        env.reset(seed=[0]);restore_declared_mounts(env,run);install_render_gate(s);s._bind_reset_state()
        registration_after=env._verify_scene_identities();observe('reset-again')
        result['checks']['repeated_reset']={'passed':registration_before==registration_after,'registration_before':registration_before,'registration_after':registration_after}
        assert result['checks']['repeated_reset']['passed']
        import omni.usd
        omni.usd.get_context().get_stage().Flatten().Export(str(run/'private-scene.usdc'))
        result['models_modules_loaded']=[x for x in sys.modules if any(k in x.lower() for k in ('sam3','contact_graspnet','grounding_grasp','openai','anthropic'))];assert not result['models_modules_loaded']
        result['gpu_during']=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,name,used_memory','--format=csv'],text=True)
        result['completed']=True;code=0
    except BaseException:
        result['completed']=False;result['error']=traceback.format_exc();traceback.print_exc()
    finally:
        if s and getattr(s,'drive_diagnostics',None):s.drive_diagnostics.close()
        if s and getattr(s,'_execution_recorder',None):s._execution_recorder.close()
        result['elapsed_wall_seconds']=time.monotonic()-started;save(run/'result.json',result)
        print('REMAINING_DONE',code,run,flush=True);sys.stdout.flush();sys.stderr.flush();os._exit(code)
if __name__=='__main__':main()
