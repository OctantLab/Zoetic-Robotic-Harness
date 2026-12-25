"""Host-only physical acceptance. No targets/results are given to task policy."""
from copy import deepcopy
import json
import time
import uuid
import numpy as np
from scipy.spatial.transform import Rotation
from formal_io import save,sha


def run_checks(run,session,publisher,tools,channel,recorder):
    checks={};events=[]
    def record(name,value):
        checks[name]=value;save(run/'mechanism-progress.json',checks);print('CHECK',name,json.dumps(value)[:700],flush=True)
    def action(kind,args):
        publisher.publish();tools.refresh_pointer()
        raw,source=publisher.raw
        cmd={'schema':'ora-motion-action.v3','action_id':'act-'+uuid.uuid4().hex,'action':kind,'arguments':args,
             'observation_id':raw['observation_id'],'bound_observation_sha256':sha(source/'observation.json')}
        result=channel.execute(cmd);publisher.publish(result);tools.refresh_pointer()
        events.append({'action':cmd,'result':result,'blocks':recorder.blocks()});save(run/'private-mechanism-actions.json',events)
        return cmd,result
    def move(arm,pose,interaction='precision'):
        return action('move_pose',{'targets':{arm:{'position_m':list(pose[:3]),'orientation_xyzw':list(pose[3:])}},
                                  'interactions':{arm:interaction}})[1]
    def wait(ticks=10):return action('wait',{'ticks':ticks})[1]
    def position(label):return np.array(next(b['position_m'] for b in recorder.blocks() if b['label']==label))
    def measured(arm):return session._proprioception()['end_effectors'][arm]
    home={a:list(measured(a)['pose_xyz_xyzw']) for a in ('left','right')}

    rejected=[]
    disabled=('check_task','place_plan') if tools.models_enabled else ('vision_ground','vision_segment','grasp_plan','grasp_execute','check_task','place_plan')
    for name in disabled:
        try:tools.invoke(name,{});ok=False
        except ValueError as exc:ok=str(exc)=='tool_disabled'
        rejected.append({'name':name,'denied':ok})
    record('disabled_tools',{'passed':all(x['denied'] for x in rejected),'rows':rejected})
    if tools.models_enabled:
        record('model_tool_surface',{'passed':all(n in {d['name'] for d in tools.definitions()} for n in ('vision_ground','vision_segment','grasp_plan','grasp_execute'))})
    before=session._clock();oid=publisher.current['observation_id']
    observed=tools.invoke('observe',{'views':['head','left_wrist','right_wrist']})
    record('fresh_observe',{'passed':oid!=publisher.current['observation_id'] and before==session._clock(),
                           'fresh_id':publisher.current['observation_id'],'physics_step_unchanged':before==session._clock()})
    computed=tools.invoke('compute',{'expressions':'result = 3**2 + 4**2'})
    geometry=tools.invoke('geometry_query',{'camera':'head','points':[[320,240]]})
    mark=tools.invoke('mark_point',{'view':'head','points_uv':[[320,240]],'point_ids':['current_pixel_probe']})
    aligned=tools.invoke('align_plan',{'camera':'head','pixel_uv':[320,240],'arm':'left','standoff_m':.1})
    record('public_numeric_tools',{'passed':computed.get('success') is not False and geometry.get('success') is not False
        and mark.get('success') is not False and len(aligned['candidates'])==4,
        'compute':computed,'geometry':geometry,'mark_point':mark,'alignment':aligned})
    hidden_marker=run/'private-canary';hidden_marker.write_text(uuid.uuid4().hex)
    negative=[]
    for path in (str(hidden_marker),'/observations/../../private-canary','/work/../private-canary'):
        try:tools.invoke('artifact_read',{'path':path});ok=False
        except (ValueError,OSError):ok=True
        negative.append(ok)
    record('artifact_boundaries',{'passed':all(negative)})

    # A full 90-second wait checks the *actual worker*, with rendering only.
    start=time.monotonic();before=session._clock();captures=recorder.count
    while time.monotonic()-start<90:
        session.environment.render();time.sleep(.05)
    record('decision_step_90s',{'passed':session._clock()==before and recorder.count==captures,
        'wall_seconds':time.monotonic()-start,'physics_steps':session._clock()-before,'new_periodic_frames':recorder.count-captures})
    channel.cancel_after_ticks=1
    cmd,cancelled=action('set_gripper',{'targets':{'left':'close'}})
    channel.cancel_after_ticks=None
    fingers=measured('left')['gripper_finger_qpos']
    pose=list(measured('left')['pose_xyz_xyzw'])
    z_min,z_max=session.config['workspace_bounds_m']['z']
    # B601 can start less than 25 mm below the upper workspace bound.
    probe_z=pose[2]+.025 if pose[2]+.025<=z_max else pose[2]-.025
    if not z_min<=probe_z<=z_max:
        raise ValueError('25 mm mechanism probe does not fit the configured vertical workspace')
    pose[2]=probe_z
    moved=tools.invoke('move_pose',{'targets':{'left':{'position_mode':'absolute','position_m':pose[:3],
        'orientation_mode':'absolute_quaternion','orientation_xyzw':pose[3:],'interaction':'precision'}}})
    after=measured('left')['gripper_finger_qpos']
    record('public_motion_tool',{'passed':moved.get('action_result',{}).get('result',{}).get('execution_status')=='reached','result':moved})
    repeated=channel.execute(cmd)
    changed=deepcopy(cmd);changed['arguments']={'targets':{'left':'open'}}
    try:channel.execute(changed);different_denied=False
    except ValueError:different_denied=True
    record('cancelled_close_and_idempotency',{'passed':cancelled['state']=='cancelled' and cancelled['executed_physics_steps']>0
        and np.max(np.abs(np.array(fingers)-after))<.003 and repeated==cancelled and different_denied,
        'cancelled':cancelled,'finger_positions_at_cancel':fingers,'finger_positions_after_arm_move':after,
        'query_matches':channel.query(cmd['action_id'])==cancelled,'different_payload_denied':different_denied})
    action('set_gripper',{'targets':{'left':'open'}});move('left',home['left'])
    stale=deepcopy(cmd);stale['action_id']='stale-'+uuid.uuid4().hex
    rejected=channel.execute(stale)
    record('stale_action',{'passed':rejected['state']=='failed' and rejected['executed_physics_steps']==0,'result':rejected})

    # Bounded manufacturer-frame IK search on this fresh scene, only on host.
    # No previous-run target, seed lesson or grasp model is consulted.
    from ora.environment.backends.robodojo.ik import solve_ik
    # The host also reports fixed scene objects such as the camera stand.
    blocks=[body for body in recorder.blocks() if body['label'].startswith('block_')
            and body['label'][6:].isdigit()]
    if not blocks:
        record('physical_probe_admission',{'passed':False,'reason':'no labelled stack_blocks workpiece'})
        return checks
    block=min(blocks,key=lambda b:abs(b['position_m'][0]))
    label=block['label'];initial=position(label);chosen=None
    frame=np.array([[0.,1.,0.],[0.,0.,-1.],[-1.,0.,0.]])
    probes=[]
    for arm in ('left','right'):
        for tilt in (0,20,-20,35,-35):
            for yaw in (0,90,180,270):
                rotation=Rotation.from_euler('z',yaw,degrees=True).as_matrix()@Rotation.from_euler('x',tilt,degrees=True).as_matrix()@frame
                q=Rotation.from_matrix(rotation).as_quat().tolist()
                # Manufacturer nominal pad centre is local X=-7.5 mm.
                centre_contact=[*(initial+.0075*rotation[:,0]),*q]
                hover=list(centre_contact);hover[2]+=.08
                above=solve_ik(session,arm,hover)
                for height in (0.,.005,.01):
                    contact=list(centre_contact);contact[2]+=height
                    lower=solve_ik(session,arm,contact,current=above['joint_target']) if above['ik_status']=='Success' else None
                    probes.append({'arm':arm,'yaw':yaw,'tilt':tilt,'contact_height_m':height,'hover':above,'contact':lower})
                    save(run/'private-grasp-admission-probes.json',probes)
                    if lower and lower['ik_status']=='Success':chosen=(arm,contact,hover);break
                if chosen:break
            if chosen:break
        if chosen:break
    record('physical_probe_admission',{'passed':chosen is not None,'label':label,'initial':initial.tolist()})
    if chosen is None:return checks
    arm,contact,hover=chosen
    hover_result=move(arm,hover,'free_space')
    # Approach in bounded steps, using actual controlled-frame position each time.
    approach=[]
    for _ in range(8):
        actual=np.array(measured(arm)['pose_xyz_xyzw'][:3]);delta=np.array(contact[:3])-actual
        if np.linalg.norm(delta)<.008:break
        fraction=min(1.,.025/max(np.linalg.norm(delta),1e-12));target=actual+delta*fraction
        out=move(arm,[*target,*contact[3:]]);approach.append(out)
        if out.get('result',{}).get('failure_stage')=='planning':break
    at_contact=measured(arm)['pose_xyz_xyzw']
    record('physical_approach',{'passed':bool(np.linalg.norm(np.array(at_contact[:3])-contact[:3])<.012),
        'hover_result':hover_result,'steps':len(approach),'target':contact,'actual':at_contact})
    if not checks['physical_approach']['passed']:return checks
    # Save the current near-field public camera frames for independent review.
    save(run/'near-field-camera-packet.json',publisher.current)
    _,closed=action('set_gripper',{'targets':{arm:'close'}})
    lift=list(measured(arm)['pose_xyz_xyzw']);lift[2]+=.06
    lifted=move(arm,lift);lift_transient=position(label)
    # Execute an explicit 0.4 s holding phase, then apply the unchanged
    # two-sample stability threshold. Preserve immediate transients as evidence.
    wait(10);p1=position(label);tcp1=np.array(measured(arm)['pose_xyz_xyzw'][:3])
    wait(10);p2=position(label)
    shift=list(measured(arm)['pose_xyz_xyzw']);shift[0]+=.03
    carried=move(arm,shift);carry_transient=position(label)
    wait(10);p3=position(label);tcp3=np.array(measured(arm)['pose_xyz_xyzw'][:3])
    wait(10);p4=position(label)
    lift_ok=min(lift_transient[2],carry_transient[2],p1[2],p2[2],p3[2],p4[2])-initial[2]>.025
    following=float(np.linalg.norm((p3-p2)-(tcp3-tcp1)))<.012
    stable=float(np.linalg.norm(p2-p1))<.008 and float(np.linalg.norm(p4-p3))<.008
    record('physical_grasp_carry',{'passed':bool(lift_ok and following and stable),'lift_off':bool(lift_ok),
        'follows_gripper':following,'stable':stable,'block_samples':[p.tolist() for p in (initial,p1,p2,p3,p4)],
        'immediate_transients':[lift_transient.tolist(),carry_transient.tolist()],
        'explicit_holding_before_stability_seconds':.4,'stability_window_seconds':.4,'stability_threshold_m':.008,
        'close':closed,'lift':lifted,'carry':carried,'not_model_task_success':True})
    place=list(measured(arm)['pose_xyz_xyzw']);place[2]-=max(0.,p4[2]-initial[2])
    move(arm,place);action('set_gripper',{'targets':{arm:'open'}})
    retreat=list(measured(arm)['pose_xyz_xyzw']);retreat[2]+=.08
    retreat_result=move(arm,retreat)
    retreat_route='vertical'
    if retreat_result.get('result',{}).get('execution_status')!='reached':
        # Use the current run's own robot home if the vertical route is refused.
        # Both paths pass the unchanged execution/IK/collision admission.
        retreat_result=move(arm,home[arm],'free_space');retreat_route='current_run_home'
    wait(10);placed1=position(label);wait(10);placed2=position(label)
    separation=float(np.linalg.norm(np.array(measured(arm)['pose_xyz_xyzw'][:3])-placed2))
    record('physical_release_retreat',{'passed':bool(checks['physical_grasp_carry']['passed']
        and abs(placed2[2]-initial[2])<.006 and np.linalg.norm(placed2-placed1)<.004 and separation>.05),
        'released_samples':[placed1.tolist(),placed2.tolist()],'tool_object_separation_m':separation,
        'retreat_route':retreat_route,'retreat_result':retreat_result})
    move(arm,home[arm],'free_space');action('set_gripper',{'targets':{arm:'open'}})
    record('home_after_mechanism',{'passed':bool(np.linalg.norm(np.array(measured(arm)['pose_xyz_xyzw'][:3])-home[arm][:3])<.01)})
    return checks
