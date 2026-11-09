"""Host-only deterministic validation; no LLM, no task-success claim or feedback."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback
import uuid
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'ORA'))
from session import B601Session


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source-run',type=Path)
    p.add_argument('--count',type=int,default=3)
    p.add_argument('--profile',choices=['original','adaptive'],default='original')
    args=p.parse_args()
    r=Path(__file__).parent/('drive-validation-'+uuid.uuid4().hex[:8]);r.mkdir()
    (r.parent/'latest-drive-validation.txt').write_text(str(r.resolve()))
    template=args.source_run or Path(__file__).parent/'qualification-32f6bf12'
    c=json.loads((template/'config.json').read_text())
    c.update(output_root=str(r.resolve()),runtime_directory=str((r/'runtime').resolve()),headless=True)
    c['b601_motion_profile']=args.profile
    (r/'runtime').mkdir();(r/'runtime/graphics-compat').symlink_to(ROOT/'ora-runtime/robodojo-runtime/graphics-compat',target_is_directory=True)
    (r/'config.json').write_text(json.dumps(c,indent=2))
    (r/'provenance.json').write_text(json.dumps({'host_only':True,'llm_called':False,
        'source_run':str(args.source_run) if args.source_run else None,
        'mode':'archived_command_diagnostic' if args.source_run else 'robot_generic_motion_validation',
        'gravity_enabled':True,'motion_profile':args.profile,
        'official_task_success_claim':False,'diagnostic_episode_limit_native_ticks':2000},indent=2))
    s=None;results=[];code=1
    try:
        s=B601Session(c,r.resolve());s.start()
        # Dedicated host diagnostic only. Production episode limits unchanged.
        s.environment.step_lim=2000;s.native_action_limit=2000;s.max_sim_steps=20000
        from ora.orchestrator.action_executor import execute_runtime_action
        from ora.environment.backends.robodojo.reachability import fk_link6
        from robot_adapter import arm_effort_limits
        print('READBACK',json.dumps(s.drive_diagnostics.config),flush=True)
        if args.source_run:
            proposals=[json.loads(f.read_text()) for f in sorted((args.source_run/'actions').glob('*.json'))[:args.count]]
        else:
            home=s._proprioception()['end_effectors']
            proposals=[]
            for arm in ('left','right'):
                pose=list(home[arm]['pose_xyz_xyzw']);pose[2]+=.03
                for target in (pose,home[arm]['pose_xyz_xyzw']):
                    proposals.append({'action':'move_pose','arguments':{'targets':{arm:{'position_m':target[:3],'orientation_xyzw':target[3:]}},'interactions':{arm:'precision'}}})
                for command in ('close','open'):
                    proposals.append({'action':'set_gripper','arguments':{'targets':{arm:command}}})
        for index,a in enumerate(proposals):
            obs,_=s.observe(r/'observations');f=r/'observations'/obs['observation_id']/'observation.json'
            a.update(schema='ora-motion-action.v3',action_id='diagnostic-'+uuid.uuid4().hex,
                     observation_id=obs['observation_id'],bound_observation_sha256=hashlib.sha256(f.read_bytes()).hexdigest())
            envelope=execute_runtime_action(s,a)
            result=envelope.get('receipt',envelope)
            results.append(result)
            (r/'results.json').write_text(json.dumps(results,indent=2,default=str))
            print('ACTION',index,a['action'],result.get('execution_status'),result.get('failure_code'),flush=True)
        s.observe(r/'observations')
        code=0
    except BaseException:
        (r/'error.txt').write_text(traceback.format_exc());traceback.print_exc()
    finally:
        if s and getattr(s,'drive_diagnostics',None):s.drive_diagnostics.close()
        if s and getattr(s,'_execution_recorder',None):s._execution_recorder.close()
        env=getattr(s,'environment',None)
        if env and getattr(env,'_vial_trace',None):env._vial_trace.close()
        (r/'completion.json').write_text(json.dumps({'harness_completed':code==0,'actions':len(results),
             'all_actions_reached':bool(results) and all(x.get('execution_status')=='reached' for x in results),
             'task_success_not_tested':True},indent=2))
        print('VALIDATION',code,r.resolve(),flush=True)
        sys.stdout.flush();sys.stderr.flush();os._exit(code)

if __name__=='__main__':main()
