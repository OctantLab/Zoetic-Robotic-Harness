"""Host-only integration qualification, using public ORA RGB-D tools for actions.

Two fixture modes: cleared table (device/gripper isolation) and original clutter.
Private object/contact state is logged for AFTER-run assessment, never selects
the target or a trajectory. This is not an LLM or an official benchmark score.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import sys
import traceback
import uuid
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'work'))
from isaac_storage import new_run
sys.path.insert(0,str(ROOT/'ORA'))
from session import B601Session

def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,default=str)+'\n')

def main():
    p=argparse.ArgumentParser();p.add_argument('--fixture',choices=['bench','clutter'],required=True)
    p.add_argument('--seed',type=int)
    p.add_argument('--render-audit',action='store_true',help='Host-only frozen-state material/transform diagnostic after all actions')
    a=p.parse_args()
    r=new_run('ora-b601-pickup','grasp-qualification-'+a.fixture)
    (r.parent/f'latest-{a.fixture}-qualification.txt').write_text(str(r))
    c=json.loads((r.parent/'qualification-32f6bf12/config.json').read_text())
    c.update(output_root=str(r),runtime_directory=str(r/'runtime'),headless=True,
        production_vial_seed=a.seed if a.seed is not None else secrets.randbelow(1000000),
        task_goal='vial_lift_any_10cm',b601_motion_profile='adaptive')
    (r/'runtime').mkdir(exist_ok=True);(r/'runtime/graphics-compat').symlink_to(ROOT/'ora-runtime/robodojo-runtime/graphics-compat',target_is_directory=True)
    save(r/'config.json',c);save(r/'qualification-protocol.json',dict(fixture=a.fixture,
        llm_called=False,seed_history_used=False,host_only=True,gravity_enabled=True,
        private_state_for_actions=False,official_benchmark=False,
        native_tick_limit=2000,action_limit_note='host diagnostic only, production limit unchanged'))
    save(r/'implementation-hashes.json',{
        str(f.relative_to(HERE)):hashlib.sha256(f.read_bytes()).hexdigest()
        for f in HERE.glob('*.py')})
    s=None;code=1;records=[]
    try:
        s=B601Session(c,r);s.start()
        s.environment.step_lim=2000;s.native_action_limit=2000;s.max_sim_steps=20000
        if a.fixture=='bench':
            import numpy as np,torch
            parked=[]
            for i,body in enumerate(s.environment.scene_manager._rigid_and_dynamic_objects[0].values()):
                body.set_world_pose(position=np.array([20.+i,20.,1.]))
                body._rigid_prim_view.set_velocities(torch.zeros((1,6),device=body._device))
                parked.append(body.prim_path)
            save(r/'private-fixture.json',dict(parked_clutter=parked,table_and_vials_retained=True))
            # Parking occurs after the original initialization. Flush temporal
            # lighting history again, without advancing physics or editing RGB.
            from production_vials import warm_up_rendering
            warm_up_rendering(s.environment,r/'fixture-render-warmup')
        from b601_tools import B601Tools
        from ora.agent.evidence.policy_state import PolicyStateStore
        from ora.orchestrator.skill_sequence_job import run_skill_sequence
        from ora.orchestrator.action_executor import execute_runtime_action
        from ora.agent.tools.reach_check import check_queries
        from ora.agent.tools.tool_errors import ToolError
        store=PolicyStateStore(r,r.name,hashlib.sha256((r/'config.json').read_bytes()).hexdigest())
        control=r/'control';control.mkdir()
        tools=B601Tools(control_root=control,manual_path=HERE/'MANUAL.txt',event_path=r/'tool-events.jsonl',
            workspace_bounds_m=c['workspace_bounds_m'],state_root=store.root,
            tool_surface_profile='robodojo_placement_closed_skills_v2',motion_probe_callback=s.probe_motion,align_plan_callback=s.align_plan)
        def event(v):
            with (r/'events.jsonl').open('a') as f:f.write(json.dumps(v,default=str)+'\n')
        def publish():
            obs,_=s.observe(r/'observations');source=r/'observations'/obs['observation_id']
            snap=store.publish(observation=obs,observation_root=source,cause='qualification',
                task_instruction=s._task_instruction(),previous_public_action=None,
                remaining_budget={'robot_decisions':40,'model_calls':0,'wall_time_s':3600})
            pointer=dict(open=True,source_root=str(source),observation_manifest=str(source/'observation.json'),
                observation_id=obs['observation_id'],observation_sha256=hashlib.sha256((source/'observation.json').read_bytes()).hexdigest(),
                generation=uuid.uuid4().hex,policy_state={'step':snap['step'],'state_sha256':snap['state_sha256']})
            save(control/'current-observation.json',pointer)
            return pointer,obs
        def invoke(name,args):
            try:
                result=tools.invoke(name,args)
            except ToolError as error:
                # Exactly the public refusal envelope a real CLI receives;
                # a refused candidate is evidence, not a simulator crash.
                result={'success':False,'error':error.as_dict()}
            save(r/f'tool-results/{len(records):03d}-{name}.json',result)
            records.append(dict(tool=name,arguments=args,result_path=f'tool-results/{len(records):03d}-{name}.json'))
            print('TOOL',name,result.get('success'),flush=True)
            return result
        for arm in ('left','right'):
            pointer,obs=publish()
            ground=invoke('vision_ground',{'camera':'head','text':'blue capped glass vial','max_candidates':2})
            if not ground.get('success') or not ground.get('candidates'):continue
            candidates=[]
            for target in ground['candidates']:
                plan=invoke('grasp_plan',{'target_ref':target['target_ref'],'arm':arm,'max_candidates':3})
                for candidate in plan.get('candidates',[]):
                    if candidate.get('ik_reachability',{}).get('reachable') is True:candidates.append(candidate)
            if not candidates:continue
            submitted=control/'submitted-action.json'
            for chosen in candidates:
                proposed=invoke('grasp_execute',dict(candidate_id=chosen['candidate_id'],
                    rationale='Host qualification: publicly grounded reachable candidate; a precommit refusal selects a different proposal, never private scene truth.'))
                if submitted.exists():break
                if proposed.get('error',{}).get('infrastructure'):break
            if not submitted.exists():continue
            action=json.loads(submitted.read_text());s.environment.vial_action_id=action.get('action_id')
            receipt,_=run_skill_sequence(s,action,tools=tools,current=pointer,observation_root=r/'observations',main_camera='head',record=event)
            save(r/f'{arm}-grasp-receipt.json',receipt);submitted.unlink()
            print('GRASP',arm,receipt.get('status'),receipt.get('stop_reason'),flush=True)
            pointer,obs=publish()
            # Only the PUBLIC sequence result can authorize the extra test lift.
            if receipt.get('status') != 'completed':continue
            pose=obs['proprioception']['end_effectors'][arm]['pose_xyz_xyzw'];pose=list(pose);pose[2]+=.10
            lift_proposal=invoke('move_pose',{'targets':{arm:dict(position_mode='absolute',position_m=pose[:3],
                orientation_mode='absolute_quaternion',orientation_xyzw=pose[3:],interaction='precision')}})
            if submitted.exists():
                action=json.loads(submitted.read_text());s.environment.vial_action_id=action.get('action_id')
                result=execute_runtime_action(s,action);save(r/f'{arm}-lift-receipt.json',result);submitted.unlink()
                pointer,obs=publish()
                # Replan only from the public read-only reach reference. This
                # changes a task-level orientation request; it never widens
                # limits or reaches into private scene/contact assessment.
                near=lift_proposal.get('compiled_pose',{}).get('targets',{}).get(arm,{}).get('reach_along_request',{}).get('nearest_reachable_orientation',{})
                if result.get('receipt',{}).get('execution_status')=='planner_failed' and near.get('status')=='found':
                    pose2=near['pose']
                    invoke('move_pose',{'targets':{arm:dict(position_mode='absolute',position_m=pose2['position_m'],
                        orientation_mode='absolute_quaternion',orientation_xyzw=pose2['orientation_xyzw'],interaction='precision')}})
                    if submitted.exists():
                        action=json.loads(submitted.read_text());s.environment.vial_action_id=action.get('action_id')
                        result=execute_runtime_action(s,action);save(r/f'{arm}-lift-replanned-receipt.json',result);submitted.unlink()
                        pointer,obs=publish()
                if result.get('receipt',{}).get('execution_status')=='planner_failed':
                    # The task asks for height, not constant world X/Y. Probe
                    # a bounded inward shift using only this arm's installed
                    # base frame and measured TCP, through the public robot
                    # reach-query contract. This is qualification logic, not
                    # a successful trajectory or scene model given to a CLI.
                    import numpy as np
                    base=np.asarray(s.robots[arm].entity_origin_pose[:3])
                    inward=base[:2]-np.asarray(pose[:2]);length=np.linalg.norm(inward)
                    choices=[]
                    if length>1e-6:
                        for distance in (.04,.08,.12):
                            candidate=list(pose)
                            candidate[:2]=(np.asarray(pose[:2])+inward/length*distance).tolist()
                            choices.append(candidate)
                    if choices:
                        query=check_queries(arm,[{'pose_xyzw':v,'interaction':'precision','from_index':None} for v in choices],
                            bridge=s.align_plan,workspace_bounds_m=c['workspace_bounds_m'])
                        save(r/f'{arm}-inward-lift-public-queries.json',query)
                        for index in query['reachable_indices']:
                            candidate=choices[index]
                            invoke('move_pose',{'targets':{arm:dict(position_mode='absolute',position_m=candidate[:3],
                                orientation_mode='absolute_quaternion',orientation_xyzw=candidate[3:],interaction='precision')}})
                            if submitted.exists():
                                action=json.loads(submitted.read_text());s.environment.vial_action_id=action.get('action_id')
                                result=execute_runtime_action(s,action);save(r/f'{arm}-inward-lift-receipt.json',result);submitted.unlink()
                                pointer,obs=publish()
                            break
            # Hold under normal physics, preserving current drive targets.
            for i in range(125):s.environment.sim_step(render=i%10==0)
            publish()
        if a.render_audit:
            from audit_vial_render import audit
            audit(s,r/'private-render-audit')
        code=0
    except BaseException:
        (r/'error.txt').write_text(traceback.format_exc());traceback.print_exc()
    finally:
        if s and getattr(s,'drive_diagnostics',None):s.drive_diagnostics.close()
        if s and getattr(s,'_execution_recorder',None):s._execution_recorder.close()
        if s and getattr(s,'environment',None) and getattr(s.environment,'_vial_trace',None):s.environment._vial_trace.close()
        from vial_lift_task import analyze
        assessment=analyze(r);save(r/'private-vial-assessment.json',assessment)
        save(r/'qualification-result.json',dict(harness_completed=code==0,fixture=a.fixture,tools=records,
            height_evidence=assessment,verified_stable_grasp=None,requires_visual_review=True))
        print('QUALIFICATION',code,r,flush=True);sys.stdout.flush();sys.stderr.flush();os._exit(code)

if __name__=='__main__':main()
