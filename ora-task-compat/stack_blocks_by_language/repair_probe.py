"""Task-local repaired-controller qualification; no LLM or grasp models.

All measurements and scripted trajectories are private qualification evidence.
They must never be published as policy context in a later experiment.
"""
import argparse, hashlib, io, json, os, subprocess, sys, time, traceback, uuid, zipfile
from pathlib import Path
from diagnose import ROOT, HERE, save
from compat_session import StackB601Session, config
from isaac_storage import require_data_path


def storage_only_graphics(runtime):
    """Redirect the unchanged graphics readback's cache into this run."""
    from ora.environment.backends.robodojo import graphics_compat as g, start_gate
    cache=runtime/'cache/start-gate';cache.mkdir(parents=True,exist_ok=True)
    start_gate.root=lambda:cache
    def activate(directory):
        _,paths=g.installation(directory)
        code="""import json,sys
from pathlib import Path
from ora.environment.backends.robodojo import graphics_compat as g
p=Path(sys.argv[1]); root=p/'cache/graphics-readback';root.mkdir(parents=True,exist_ok=True)
g._start_gate().root=lambda:root
v,provenance=g.cached_readback(p);v['readback_cache']={'directory':str(root),'provenance':provenance}
print(json.dumps(v))
"""
        child=subprocess.run([sys.executable,'-B','-c',code,str(directory)],capture_output=True,text=True,timeout=g.READBACK_TIMEOUT_S)
        if child.returncode:raise g.GraphicsCompatibilityError(child.stderr[-4000:])
        value=json.loads(child.stdout.strip().splitlines()[-1]);g._configure(paths);return value
    g.activate=activate


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True)
    run=require_data_path(p.parse_args().run);request=json.loads((run/'diagnostic-request.json').read_text())
    cfg=config(run);cfg['layout_id']=request['layout_id'];save(run/'config.json',cfg)
    denied_model_connections=[]
    def model_audit(event,values):
        if event=='socket.connect' and isinstance(values[1],tuple) and len(values[1])>1 and values[1][1] in (8114,8115):
            denied_model_connections.append({'event':event,'port':values[1][1]});raise RuntimeError('model services forbidden in this diagnostic')
    sys.addaudithook(model_audit)
    started=time.monotonic();session=None;private=None;code=1
    result={'host_only':True,'llm_called':False,'task_success_tested':False,'formal_ready':False,
            'layout_id':request['layout_id'],'checks':{},'completed':False,
            'scope':'one layout; repaired tracking/table/reset; unchanged gravity/gains/force limits; no models'}
    files=list(HERE.glob('*.py'))+list((ROOT/'work/ora-b601-pickup').glob('*.py'))
    save(run/'source-hashes-before.json',{str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    def stage(name):
        save(run/'probe-progress.json',{'stage':name,'elapsed_s':time.monotonic()-started});print('PROBE',name,flush=True)
        save(run/'result.json',result)
    try:
        storage_only_graphics(run/'runtime')
        stage('cpu_candidates_current_layout')
        subprocess.run([sys.executable,'-B',str(HERE/'probe_free_orientation.py'),str(run)],check=True)
        import numpy as np
        from PIL import Image
        from scipy.spatial.transform import Rotation
        from ora.orchestrator.action_executor import execute_runtime_action
        from ora.environment.backends.robodojo.ik import solve_ik
        from ora.environment.backends.robodojo.common import pose_error
        from camera_adapter import check_observation
        from sensor_diagnostics import depth_stats
        from robot_adapter import arm_effort_limits
        stage('isaac_start_and_initial_reset')
        session=StackB601Session(cfg,run);session.start();s=session;env=s.environment
        result['checks']['scene_load_initial_reset']={'passed':True,'loaded_layout_id':s.layout_id}
        # The common source manifest hardcodes layout 0; record the mismatch,
        # without repairing it or treating it as evidence of a different load.
        result['checks']['source_manifest_layout']={'passed':s.source['robot_swap']['layout']==s.layout_id,
            'declared':s.source['robot_swap']['layout'],'actual_session':s.layout_id}
        original=json.loads((ROOT/f'ora-runtime/robodojo-runtime/assets/Assets/Eval_Layout/RoboDojo/arx_x5/0/stack_blocks_by_language_{s.layout_id}.json').read_text())
        expected=[x['category_idx'] for x in original['Rigid']['cube']]
        actual=[int(x[0]) for x in env.reward_manager.func_parser.get_label_cat_index(['block_0','block_1','block_2'])]
        result['checks']['language_layout']={'passed':expected==actual,'expected_categories':expected,'actual_categories':actual,'instruction':s._task_instruction()}
        save(run/'task-contract.json',result['checks']['language_layout'])
        from host_checks import evaluator_contract
        save(run/'evaluator-contract-checks.json',evaluator_contract(env))
        diagnostics=s.drive_diagnostics
        read=diagnostics.config
        result['checks']['gravity_torque_readback']={'passed':all(not r['gravity_disabled_config'] and all(v is False for v in r['gravity_disabled_by_body'].values()) and all(abs(r['effort_limit'][r['joint_names'].index(n)]-v)<1e-5 for n,v in arm_effort_limits().items()) for r in read.values()),'effort_Nm':arm_effort_limits()}
        save(run/'drive-readback.json',read)
        planner=env.robot_manager.ik_solver['b601_rs'];table=planner.scene_model['cuboid']['table']
        tops={a:float(robot.entity_origin_pose[2]+table['pose'][2]+table['dims'][2]/2) for a,robot in s.robots.items()}
        result['checks']['planning_table']={'passed':all(abs(t-.765)<.001 for t in tops.values()),'planner_top_world_m':tops,'original_table_top_world_m':.765,'difference_m':{a:t-.765 for a,t in tops.items()},'scene_model':planner.scene_model}
        from pxr import Usd,UsdGeom,UsdPhysics
        import omni.usd
        table_prim=omni.usd.get_context().get_stage().GetPrimAtPath(env.scene_manager._tables[0].prim_path)
        physical_bounds=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_]).ComputeWorldBound(table_prim).ComputeAlignedRange()
        measured_top=float(physical_bounds.GetMax()[2]);collision_enabled=bool(UsdPhysics.CollisionAPI(table_prim).GetCollisionEnabledAttr().Get())
        result['checks']['planning_table'].update(static_collider_top_world_m=measured_top,static_collider_collision_enabled=collision_enabled,
            readback_method='loaded static collider USD mesh world bound; no dynamic-object truth used by controller',
            passed=collision_enabled and all(abs(t-measured_top)<.001 for t in tops.values()))
        save(run/'planning-table-readback.json',result['checks']['planning_table'])
        assert result['checks']['planning_table']['passed']
        recorder=s._execution_recorder;capture=recorder.capture;last=[time.monotonic()]
        recorder.due=lambda **kwargs:time.monotonic()-last[0]>=.1
        def capture_complete(*a,**kw):
            out=capture(*a,**kw)
            if out:last[0]=time.monotonic()
            return out
        recorder.capture=capture_complete
        cameras=[];receipts=[]
        def observe(label):
            obs,_=s.observe(run/'observations');folder=run/'observations'/obs['observation_id'];row={'label':label,'observation_id':obs['observation_id'],'mount_checks':check_observation(obs,folder),'cameras':{}}
            for name in ('head','left_wrist','right_wrist'):
                Image.open(folder/name/'rgb.png').save(run/f'{label}-{name}.png')
                depth=np.load(folder/name/'depth-m.npy',allow_pickle=False)
                row['cameras'][name]=depth_stats(depth)
                # Keep the native original and provide exact lossless NPZ evidence.
                buffer=io.BytesIO();np.save(buffer,depth,allow_pickle=False)
                with zipfile.ZipFile(folder/name/'depth.npz','w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:archive.writestr('depth.npy',buffer.getvalue())
                check=np.load(folder/name/'depth.npz',allow_pickle=False)['depth']
                row['cameras'][name]['npz_bit_exact']=depth.dtype==check.dtype and depth.shape==check.shape and depth.tobytes()==check.tobytes()
            cameras.append(row);save(run/'camera-checks.json',cameras)
            save(run/f'{label}-state.json',s._proprioception());print('SNAPSHOT',label,flush=True)
            return obs,folder
        def execute(name,arguments):
            obs,folder=observe(f'before-{len(receipts)}')
            action={'schema':'ora-motion-action.v3','action_id':'readiness-'+uuid.uuid4().hex,'action':name,'arguments':arguments,'observation_id':obs['observation_id'],'bound_observation_sha256':hashlib.sha256((folder/'observation.json').read_bytes()).hexdigest()}
            out=execute_runtime_action(s,action);receipts.append(out);save(run/'motion-receipts.json',receipts)
            print('ACTION',name,out['receipt']['execution_status'],flush=True);return out['receipt']
        stage('sensor_and_decision_pause')
        observe('initial');clock_before=s._clock();t=time.monotonic();time.sleep(3)
        result['checks']['decision_pause']={'passed':clock_before==s._clock(),'wall_s':time.monotonic()-t,'clock_before':clock_before,'clock_after':s._clock(),'scope':'three second idle only; no LLM wait or 90-second gate tested'}
        stage('small_motion_gripper_and_home')
        motions=[]
        for arm in ('left','right'):
            target=list(s._proprioception()['end_effectors'][arm]['pose_xyz_xyzw']);target[2]+=.025
            receipt=execute('move_pose',{'targets':{arm:{'position_m':target[:3],'orientation_xyzw':target[3:]}},'interactions':{arm:'precision'}})
            measured=s._proprioception()['end_effectors'][arm];pos,rot=pose_error(target,measured['pose_xyz_xyzw'])
            row={'arm':arm,'native_status':receipt['execution_status'],'position_error_m':pos,'orientation_error_rad':rot,'position_3mm_passed':pos<=.003,'orientation_passed':rot<=.015}
            assert receipt['execution_status']=='reached' and row['position_3mm_passed'] and row['orientation_passed'], 'small motion strict gate failed; stop before routes'
            closed=execute('set_gripper',{'targets':{arm:'close'}});closed_value=s._proprioception()['end_effectors'][arm]['gripper']
            opened=execute('set_gripper',{'targets':{arm:'open'}});opened_value=s._proprioception()['end_effectors'][arm]['gripper']
            row['empty_gripper']={'close_status':closed['execution_status'],'open_status':opened['execution_status'],'closed':closed_value,'opened':opened_value,'passed':closed_value<.1 and opened_value>.9}
            motions.append(row);observe(arm+'-moved')
        home=execute('recover_motion',{'targets':{'left':'home','right':'home'}})
        result['checks']['small_motion']=motions;result['checks']['home']={'native_status':home['execution_status'],'arms':home.get('arms')}
        stage('workspace_ik_and_native_routes')
        candidates=json.loads((run/'free-orientation-cpu.json').read_text());solved_rows=[]
        for group in candidates:
            for index,item in enumerate(group['candidates']):
                solved=solve_ik(s,group['arm'],item['pose']);solved_rows.append({'arm':group['arm'],'point':group['point'],'pose':item['pose'],'candidate':index,'result':solved})
                save(run/'workspace-ik.json',solved_rows)
                if solved['ik_status']=='Success':break
        result['checks']['workspace_ik']={'admitted':len({(r['arm'],r['point']) for r in solved_rows if r['result']['ik_status']=='Success'}),'points':len(candidates),'scope':'high endpoint IK, not low grasp or continuous collision qualification'}
        routes=[]
        for arm in ('right','left'):
            selected=next((r for r in solved_rows if r['arm']==arm and r['point']=='center' and r['result']['ik_status']=='Success'),None)
            if not selected:routes.append({'arm':arm,'status':'no_admitted_center'});continue
            for route in ('move_pose','move_free_space'):
                stage('reset_before_'+arm+'_'+route)
                reset=s.restart_round(s.round_index+1)
                save(run/f'reset-{s.round_index}.json',reset)
                assert reset['round_isolation']['passed']
                observe(f'reset-{s.round_index}')
                pose=selected['pose'];receipt=execute(route,{'targets':{arm:{'position_m':pose[:3],'orientation_xyzw':pose[3:]}},'interactions':{arm:'free_space'}})
                measured=s._proprioception()['end_effectors'][arm]['pose_xyz_xyzw'];pos,rot=pose_error(pose,measured)
                row={'arm':arm,'route':route,'native_status':receipt['execution_status'],'failure_code':receipt.get('failure_code'),'position_error_m':pos,'orientation_error_rad':rot,'position_3mm_passed':pos<=.003,'orientation_passed':rot<=.015}
                observe(arm+'-'+route)
                if receipt['execution_status']!='reached':
                    routes.append(row);save(run/'physical-routes.json',routes);result['checks']['physical_routes']=routes
                    raise RuntimeError('strict route acceptance failed: '+arm+' '+route)
                recovery=execute('recover_motion',{'targets':{arm:'home'}});row['recovery_status']=recovery['execution_status']
                state=s._proprioception()['end_effectors'][arm]
                hp,hr=pose_error(s.home_poses[arm],state['pose_xyz_xyzw'])
                row['home']={'position_error_m':hp,'rotation_error_rad':hr,'joint_max_error_rad':float(np.max(np.abs(np.asarray(s.home_joints[arm])-state['arm_joint_qpos'])))}
                routes.append(row)
                save(run/'physical-routes.json',routes)
                if recovery['execution_status']!='reached':raise RuntimeError('strict recovery acceptance failed: '+arm+' '+route)
        result['checks']['physical_routes']=routes
        observe('returned');s._capture_execution_boundary('terminal')
        try:s.restart_round(s.round_index+1)
        except RuntimeError as exc:result['checks']['reset_interface']={'supported':False,'observed_error':str(exc),'physical_repeat_reset_tested':False}
        else:result['checks']['reset_interface']={'supported':True,'physical_repeat_reset_tested':True}
        result['checks']['camera_rgbd']={'observations':len(cameras),'mounts_passed':all(x['passed'] for row in cameras for x in row['mount_checks']),'depth_npz_bit_exact':all(c['npz_bit_exact'] for row in cameras for c in row['cameras'].values()),'native_resolution':[640,480]}
        stage('real_tools_and_90_second_idle')
        from private_evaluation import PrivateEvaluation
        private=PrivateEvaluation(run,s);s.private_evaluation=private
        from tool_probe import run_checks
        result['checks']['public_tools']=run_checks(run,s)
        stage('low_workspace_rgbd')
        from low_workspace_probe import run_checks as low_workspace_checks
        result['checks']['low_workspace']=low_workspace_checks(run,s)
        result['checks']['offline_evaluation_channel']={'passed':private.blocked==0,'result':private.finish()}
        result['models_modules_loaded']=[x for x in sys.modules if any(k in x.lower() for k in ('sam3','contact_graspnet','grounding_grasp','openai','anthropic'))]
        assert not result['models_modules_loaded']
        result['checks']['no_online_evaluator']={'passed':all(not x['receipt']['official_evaluator_queried'] for x in receipts)}
        result['completed']=True;code=0;stage('diagnostic_complete')
    except BaseException:
        result['error']=traceback.format_exc();traceback.print_exc()
    finally:
        if private:private.close()
        compute_module=sys.modules.get('ora.agent.tools.compute')
        if compute_module and getattr(compute_module,'_SHARED',None):compute_module._SHARED.close()
        if session and getattr(session,'drive_diagnostics',None):session.drive_diagnostics.close()
        if session and getattr(session,'started',False):session._capture_execution_boundary('terminal')
        if session and getattr(session,'_execution_recorder',None):session._execution_recorder.close()
        result['denied_model_service_attempts']=denied_model_connections
        result['elapsed_wall_seconds']=time.monotonic()-started
        save(run/'result.json',result)
        save(run/'source-hashes-after.json',{str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
        print('READINESS_DONE',code,run,flush=True);sys.stdout.flush();sys.stderr.flush();os._exit(code)

if __name__=='__main__':main()
