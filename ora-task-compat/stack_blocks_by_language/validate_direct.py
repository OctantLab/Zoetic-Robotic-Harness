"""Targeted direct move_pose/free_space test through an existing native API route."""
import argparse,hashlib,json,os,sys,time,traceback,uuid,subprocess
from pathlib import Path
from diagnose import NoModels,save,ROOT,HERE
from isaac_storage import require_data_path
from compat_session import StackB601Session,config

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);run=require_data_path(p.parse_args().run);s=None;started=time.monotonic();code=1
    result={'host_only':True,'llm_called':False,'grasp_models_loaded_by_this_run':False,'task_success_tested':False,'base_pose_unchanged':True,'route':'native move_pose with free_space interaction; one screened joint segment','checks':{}}
    cfg=config(run);save(run/'config.json',cfg)
    source=run/'free-orientation-cpu.json'
    save(run/'source-hashes.json',{str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in list(HERE.glob('*.py'))+list((ROOT/'work/ora-b601-pickup').glob('*.py'))})
    try:
        subprocess.run([sys.executable,'-B',str(HERE/'probe_free_orientation.py'),str(run)],check=True)
        candidates=json.loads(source.read_text());save(run/'private-cpu-candidates.json',candidates)
        import numpy as np
        from PIL import Image
        from ora.environment.backends.robodojo.ik import solve_ik
        from ora.orchestrator.action_executor import execute_runtime_action
        from camera_adapter import check_observation
        from sensor_diagnostics import depth_stats
        s=StackB601Session(cfg,run);s.start()
        planner=s.environment.robot_manager.ik_solver['b601_rs'];table=planner.scene_model['cuboid']['table'];relative_top=table['pose'][2]+table['dims'][2]/2
        tops={a:float(robot.entity_origin_pose[2]+relative_top) for a,robot in s.robots.items()}
        table_check={'scene_model':planner.scene_model,'planner_top_world_m':tops,'original_layout_tabletop_world_m':.765,'difference_m':{a:float(v-.765) for a,v in tops.items()},'passed':all(abs(v-.765)<.001 for v in tops.values())}
        save(run/'planning-table-readback.json',table_check);result['checks']['planning_table']=table_check
        recorder=s._execution_recorder;capture=recorder.capture;last=[time.monotonic()]
        recorder.due=lambda **kwargs:time.monotonic()-last[0]>=.1
        def captured(*a,**kw):
            r=capture(*a,**kw)
            if r:last[0]=time.monotonic()
            return r
        recorder.capture=captured;cameras=[];receipts=[]
        def observe(label):
            obs,_=s.observe(run/'observations');folder=run/'observations'/obs['observation_id'];row={'label':label,'observation_id':obs['observation_id'],'cameras':{},'mount_checks':check_observation(obs,folder)}
            for name in ('head','left_wrist','right_wrist'):
                Image.open(folder/name/'rgb.png').save(run/(label+'-'+name+'.png'));row['cameras'][name]=depth_stats(np.load(folder/name/'depth-m.npy'))
            cameras.append(row);save(run/'camera-checks.json',cameras);assert all(x['passed'] for x in row['mount_checks'])
            save(run/(label+'-state.json'),s._proprioception());print('SNAPSHOT',label,flush=True);return obs,folder
        def execute(kind,args):
            obs,folder=observe('before-'+str(len(receipts)));action={'schema':'ora-motion-action.v3','action_id':'workspace-'+uuid.uuid4().hex,'action':kind,'arguments':args,'observation_id':obs['observation_id'],'bound_observation_sha256':hashlib.sha256((folder/'observation.json').read_bytes()).hexdigest()}
            out=execute_runtime_action(s,action);receipts.append(out);save(run/'motion-receipts.json',receipts);print('ACTION',kind,out['receipt']['execution_status'],flush=True);return out['receipt']
        observe('initial');checks=[]
        for group in candidates:
            if group['point']!='center':continue
            for index,entry in enumerate(group['candidates']):
                solved=solve_ik(s,group['arm'],entry['pose']);row={'arm':group['arm'],'point':group['point'],'candidate_index':index,'pose':entry['pose'],'result':solved};checks.append(row);save(run/'workspace-ik.json',checks)
                print('IK',row['arm'],row['point'],solved['ik_status'],solved['ik_selection']['outcome'],flush=True)
                if solved['ik_status']=='Success':break
        result['checks']['workspace_ik']={'successful_points':len(set((x['arm'],x['point']) for x in checks if x['result']['ik_status']=='Success')),'total_points':2}
        physical=[]
        for arm in ('left','right'):
            selected=next((x for x in checks if x['arm']==arm and x['point']=='center' and x['result']['ik_status']=='Success'),None)
            if selected is None:physical.append({'arm':arm,'status':'not_executed','reason':'no center pose admitted'});continue
            pose=selected['pose'];receipt=execute('move_pose',{'targets':{arm:{'position_m':pose[:3],'orientation_xyzw':pose[3:]}},'interactions':{arm:'free_space'}})
            physical.append({'arm':arm,'status':receipt['execution_status'],'failure_code':receipt.get('failure_code'),'arms':receipt['arms']})
            observe(arm+'-workspace')
            if receipt['state_changed']:
                restored=execute('recover_motion',{'targets':{arm:'home'}});physical[-1]['recovery_status']=restored['execution_status']
        result['checks']['physical_workspace']=physical
        observe('returned');s._capture_execution_boundary('terminal');recorder.close()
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
        result['elapsed_wall_seconds']=time.monotonic()-started;save(run/'result.json',result);print('DIRECT_DONE',code,run,flush=True);sys.stdout.flush();sys.stderr.flush();os._exit(code)
if __name__=='__main__':main()
