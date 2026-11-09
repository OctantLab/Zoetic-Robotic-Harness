"""Host acceptance probe: paused wait, real queue moves/cancel, private recording."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from broker import Broker,QueueActuator,atomic_json
from audit import AuditLog
from observations import SensorStore

def main(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    source=Path(__file__).resolve().parent;sim=output/'simulator';result={'passed':False}
    with (output/'simulator.log').open('wb') as log:
        child=subprocess.Popen([sys.executable,str(source/'sensor_service.py'),'--out',str(sim),
            '--frames','3','--serve-until-stop','--no-video','--time-mode','decision_step'],stdout=log,stderr=log)
        broker=None
        try:
            deadline=time.monotonic()+180
            while not (sim/'sensor_smoke_report.json').exists():
                if child.poll() is not None:raise RuntimeError('sensor_startup_failed')
                if time.monotonic()>deadline:raise TimeoutError('startup')
                time.sleep(.2)
            store=SensorStore(sim/'sensor_packets',AuditLog(output/'audit'))
            broker=Broker(store,store.audit,json.loads((source/'robot.json').read_text()),actuator=QueueActuator(sim/'command_queue'))
            before=broker.call('observe',{})['packet'];start=time.monotonic()
            print('WAIT_TEST_START',flush=True)
            # Real wall-clock delay. Physics must stay paused; no polling images.
            time.sleep(90)
            after=broker.call('observe',{})['packet']
            assert before['robot']['joint_positions']==after['robot']['joint_positions']
            result.update(wait_wall_s=time.monotonic()-start,before_observation=before['observation_id'],after_observation=after['observation_id'],joint_state_unchanged=True)
            broker.begin(120)
            q=after['robot']['joint_positions'][:6];target=list(q);target[0]+=.01
            result['forward']=broker.call('move_joints',{'positions':target,'duration_s':1.,'request_id':'forward'})
            assert result['forward']['terminal'] and result['forward']['executed']
            result['return']=broker.call('move_joints',{'positions':q,'duration_s':1.})
            result['gripper_open']=broker.call('gripper',{'opening_m':.05,'duration_s':1.,'mode':'open','effort_limit_n':5.})
            result['gripper_close']=broker.call('gripper',{'opening_m':.04,'duration_s':1.,'mode':'close','effort_limit_n':5.})
            pending=broker.call('move_joints',{'positions':target,'duration_s':5.,'wait':False,'request_id':'cancel-me'})
            result['cancel_request']=broker.call('cancel_command',{'request_id':pending['request_id']})
            deadline=time.monotonic()+10
            while time.monotonic()<deadline:
                s=broker.call('command_status',{'request_id':pending['request_id']})
                if s['terminal']:break
                time.sleep(.1)
            assert s['status']=='cancelled';result['cancel_terminal']=s
            result['passed']=True
        finally:
            if broker:result['stop']=broker.stop()
            atomic_json(sim/'stop_requested.json',{})
            try:child.wait(timeout=40)
            except subprocess.TimeoutExpired:child.terminate();child.wait(timeout=10)
            result['returncode']=child.returncode
            if (sim/'private_truth/offline-report.json').exists():
                private=json.loads((sim/'private_truth/offline-report.json').read_text())
                result['private_recording']={k:private[k] for k in ('complete','hash_chain_valid','recorded_steps')}
                links={x['observation_id']:x for x in private['observation_links']}
                if 'before_observation' in result:
                    result['wait_simulated_s']=links[result['after_observation']]['simulation_s']-links[result['before_observation']]['simulation_s']
                    result['passed'] &= result['wait_simulated_s']==0
                result['passed'] &= private['complete'] and private['hash_chain_valid']
                import gzip
                forward_samples=[]
                with gzip.open(sim/'private_truth/states-and-contacts.jsonl.gz','rt') as f:
                    for line in f:
                        event=json.loads(line)['payload']
                        if event.get('action_id')=='forward':forward_samples.append(event)
                if forward_samples:
                    actual=sum(e['physics_dt_s'] for e in forward_samples)
                    reported=result['forward']['elapsed_sim_s']
                    result['motion_clock_check']={'measured_physics_s':actual,'reported_action_s':reported,
                        'absolute_error_s':abs(actual-reported),'passed':abs(actual-reported)<=2/120}
                    result['passed'] &= result['motion_clock_check']['passed']
                else:result['passed']=False
            else:result['passed']=False
            atomic_json(output/'validation.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)
    return 0 if result['passed'] else 1

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();raise SystemExit(main(a.output))
