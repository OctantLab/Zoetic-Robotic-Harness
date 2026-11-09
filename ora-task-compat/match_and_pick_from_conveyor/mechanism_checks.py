"""Fresh-seed engineering admission. This module is never mounted into CLI."""
from copy import deepcopy
import json,time,uuid
import numpy as np
from scipy.spatial.transform import Rotation
from formal_io import save,sha


def run_checks(run,session,publisher,tools,channel,recorder,contact):
    from controller import velocity_feedback
    from ora.environment.backends.robodojo.ik import solve_ik
    from observed_clearance import capture_cloud,screen
    checks={}
    def record(name,value):
        checks[name]=value;save(run/'mechanism-progress.json',checks);print('CHECK',name,json.dumps(value)[:900],flush=True)
    def action(kind,args):
        publisher.publish();tools.refresh_pointer();raw,source=publisher.raw
        cmd={'schema':'ora-motion-action.v3','action_id':'test-'+uuid.uuid4().hex,'action':kind,'arguments':args,
             'observation_id':raw['observation_id'],'bound_observation_sha256':sha(source/'observation.json')}
        result=channel.execute(cmd);publisher.publish(result);tools.refresh_pointer();return cmd,result
    def move(arm,pose):return action('move_pose',{'targets':{arm:{'position_m':list(pose[:3]),'orientation_xyzw':list(pose[3:])}},'interactions':{arm:'precision'}})[1]
    def reached(result):return result.get('result',{}).get('execution_status')=='reached'
    def measured(arm):return session._proprioception()['end_effectors'][arm]
    try:
        contract=session.public_feedback_contract()
        record('public_arrival_contract',{'passed':contract['position_tolerance_m']==.003 and
            contract['orientation_tolerance_rad']==.015 and contract['conveyor_arrival']['joint_rad']==.004})
        before=session._clock();oid=publisher.current['observation_id']
        observed=tools.invoke('observe',{'views':['head','left_wrist','right_wrist']})
        record('fresh_observe',{'passed':oid!=publisher.current['observation_id'] and before==session._clock()})
        computed=tools.invoke('compute',{'expressions':'result = 3**2 + 4**2'})
        geometry=tools.invoke('geometry_query',{'camera':'head','points':[[320,240]]})
        record('public_numeric_tools',{'passed':computed.get('success') is not False and geometry.get('success') is not False,
                                     'compute':computed,'geometry':geometry})
        try:tools.invoke('check_task',{});denied=False
        except ValueError:denied=True
        record('private_evaluator_disabled',{'passed':denied})
        start=time.monotonic();before=session._clock();captures=recorder.count
        while time.monotonic()-start<10:session.environment.render();time.sleep(.05)
        record('decision_step',{'passed':session._clock()==before and captures==recorder.count,'wall_seconds':time.monotonic()-start,
                               'physics_delta':session._clock()-before,'extra_captures':recorder.count-captures})
        channel.cancel_after_ticks=1
        cmd,cancelled=action('set_gripper',{'targets':{'left':'close'}})
        channel.cancel_after_ticks=None
        fingers=measured('left')['gripper_finger_qpos']
        pose=list(measured('left')['pose_xyz_xyzw']);pose[2]+=.02
        movement=move('left',pose);after=measured('left')['gripper_finger_qpos']
        repeated=channel.execute(cmd);different=deepcopy(cmd);different['arguments']={'targets':{'left':'open'}}
        try:channel.execute(different);different_denied=False
        except ValueError:different_denied=True
        record('cancelled_close_and_idempotency',{'passed':cancelled['state']=='cancelled' and cancelled['executed_physics_steps']>0
            and np.max(np.abs(np.asarray(fingers)-after))<.003 and repeated==cancelled and different_denied,
            'cancelled':cancelled,'finger_positions_at_cancel':fingers,'finger_positions_after_move':after})
        record('strict_convergence',{'passed':reached(movement),'result':movement,'velocity':velocity_feedback(session,'left')})
        action('set_gripper',{'targets':{'left':'open'}})
        stale=deepcopy(cmd);stale['action_id']='stale-'+uuid.uuid4().hex
        rejected=channel.execute(stale)
        record('stale_action',{'passed':rejected['state']=='failed' and rejected['executed_physics_steps']==0})
        probes=[];chosen=None;cloud,_=capture_cloud(session)
        for arm in ('left','right'):
            for x in (-.3,-.2,.2,.3):
                for pitch in (45,70,90):
                    for yaw in (90,0,-90,180):
                        q=(Rotation.from_euler('z',yaw,degrees=True)*Rotation.from_euler('y',pitch,degrees=True)).as_quat()
                        pose=[x,-.05,.88,*q]
                        ik=solve_ik(session,arm,pose)
                        proof=None
                        if ik['ik_status']=='Success':
                            proof=screen(session,{arm:ik['joint_target']},cloud)
                        probes.append({'arm':arm,'pose':pose,'ik':ik['ik_status'],'screen':proof})
                        if proof and proof['passed']:chosen=(arm,pose);break
                    if chosen:break
                if chosen:break
            if chosen:break
        save(run/'low-path-candidates.json',probes)
        result=move(*chosen) if chosen else None
        record('low_path',{'passed':result is not None and reached(result),'chosen':chosen,'result':result,
                           'scope':'empty arm to z=0.88 m through current observed-depth screen'})
        action('wait',{'ticks':10})
        record('positive_contacts',contact.summary())
        from service_checks import check_services
        record('isolated_services',check_services(run,publisher,tools))
        record('action_terminal_audit',{'passed':all(v['public']['terminal'] for v in channel.states.values()),
            'states':{k:v['public']['state'] for k,v in channel.states.items()}})
    finally:pass
    return checks
