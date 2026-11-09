"""Exercise actual task tools in a fresh current-run simulator, without LLM."""
from copy import deepcopy
import os,time,uuid
import numpy as np
from formal_io import Publisher,save,sha,ROOT
from formal_execution import ActionChannel
from formal_tools import TaskTools


def run_checks(run,session):
    os.chdir(ROOT/'ORA')
    publisher=Publisher(run,session);publisher.publish()
    channel=ActionChannel(run,session);channel.capture=getattr(session,'private_evaluation',None)
    tools=TaskTools(run,publisher,session,channel)
    checks={}
    def record(name,value):
        checks[name]=value;save(run/'tool-qualification.json',checks);print('TOOL_CHECK',name,flush=True)
    denied=[]
    for name in ('vision_ground','vision_segment','grasp_plan','grasp_execute','check_task','place_plan'):
        try:tools.invoke(name,{});value=False
        except ValueError as exc:value=str(exc)=='tool_disabled'
        denied.append({'tool':name,'denied':value})
    record('disabled_models',{'passed':all(v['denied'] for v in denied),'results':denied})
    before=session._clock();previous=publisher.current['observation_id']
    tools.invoke('observe',{'views':['head','left_wrist','right_wrist']})
    record('fresh_observe',{'passed':before==session._clock() and previous!=publisher.current['observation_id']})
    results={
        'compute':tools.invoke('compute',{'expressions':'result = 3**2 + 4**2'}),
        'geometry':tools.invoke('geometry_query',{'camera':'head','points':[[320,240]]}),
        'mark':tools.invoke('mark_point',{'view':'head','points_uv':[[320,240]],'point_ids':['probe_pixel']}),
        'align':tools.invoke('align_plan',{'camera':'head','pixel_uv':[320,240],'arm':'left','standoff_m':.1})}
    record('numeric_and_geometry',{'passed':all(v.get('success') is not False for v in results.values()) and len(results['align']['candidates'])==4,'results':results})
    record('mission_from_current_run',{'passed':publisher.current is not None,'task_instruction':session._task_instruction()})
    before=session._clock();started=time.monotonic();recorder=session._execution_recorder
    # No sensor read or scheduled capture while waiting for a decision.
    while time.monotonic()-started<90:
        time.sleep(1)
        if round(time.monotonic()-started)%15==0:print('IDLE_CHECK_SECONDS',round(time.monotonic()-started),flush=True)
    record('idle_90_seconds',{'passed':before==session._clock(),'wall_seconds':time.monotonic()-started,'physics_steps':session._clock()-before})
    def command(kind,args):
        publisher.publish();tools.refresh_pointer();raw,source=publisher.raw
        return {'schema':'ora-motion-action.v3','action_id':'toolprobe-'+uuid.uuid4().hex,'action':kind,
            'arguments':args,'observation_id':raw['observation_id'],'bound_observation_sha256':sha(source/'observation.json')}
    close=command('set_gripper',{'targets':{'left':'close'}})
    channel.cancel_after_ticks=1;cancelled=channel.execute(close);channel.cancel_after_ticks=None
    first=session._proprioception()['end_effectors']['left'];fingers=first['gripper_finger_qpos']
    publisher.publish(cancelled);tools.refresh_pointer()
    pose=list(first['pose_xyz_xyzw']);pose[2]+=.025
    moved=tools.invoke('move_pose',{'targets':{'left':{'position_mode':'absolute','position_m':pose[:3],
        'orientation_mode':'absolute_quaternion','orientation_xyzw':pose[3:],'interaction':'precision'}}})
    after=session._proprioception()['end_effectors']['left']['gripper_finger_qpos']
    changed=deepcopy(close);changed['arguments']={'targets':{'left':'open'}}
    try:channel.execute(changed);changed_denied=False
    except ValueError:changed_denied=True
    record('cancel_partial_close_hold',{'passed':cancelled['state']=='cancelled' and cancelled['executed_physics_steps']>0
        and np.max(np.abs(np.asarray(fingers)-after))<.003 and channel.execute(close)==cancelled and changed_denied,
        'cancelled':cancelled,'fingers_at_cancel':fingers,'fingers_after_arm_move':after,'changed_id_denied':changed_denied})
    record('real_public_motion',{'passed':moved.get('action_result',{}).get('result',{}).get('execution_status')=='reached','result':moved})
    stale=deepcopy(close);stale['action_id']='stale-'+uuid.uuid4().hex
    refused=channel.execute(stale)
    record('stale_binding',{'passed':refused['state']=='failed' and refused['executed_physics_steps']==0,'result':refused})
    channel.execute(command('set_gripper',{'targets':{'left':'open'}}))
    returned=channel.execute(command('recover_motion',{'targets':{'left':'home'}}))
    record('home_after_tools',{'passed':returned.get('result',{}).get('execution_status')=='reached','result':returned})
    record('declaration_no_evaluation',{'passed':tools.invoke('finish_episode',{'declaration':'diagnostic_complete','reason':'host tool test'})['evaluation_performed'] is False})
    return {'passed':all(v['passed'] for v in checks.values()),'checks':checks,'llm_called':False}
