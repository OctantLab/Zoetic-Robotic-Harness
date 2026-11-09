"""Private empty-arm low-workspace test from this run's RGB-D; no models.

Test targets and resulting trajectories never enter a later policy run.
"""
import argparse,hashlib,json,os,sys,time,traceback,uuid
from pathlib import Path
import numpy as np
from diagnose import ROOT,HERE,save
from compat_session import StackB601Session,config
from isaac_storage import require_data_path


def cpu_fk():
    import xml.etree.ElementTree as ET
    from scipy.spatial.transform import Rotation
    tree=ET.parse(ROOT/'work/ora-b601-pickup/robot/robot.urdf').getroot()
    joints={j.find('child').get('link'):j for j in tree.findall('joint')}
    chain=[];link='gripper_end'
    while link in joints:
        j=joints[link];chain.append(j);link=j.find('parent').get('link')
    chain.reverse();active=[f'joint{i}' for i in range(1,7)];lo=[];hi=[]
    for name in active:
        lim=tree.find(f"joint[@name='{name}']/limit");lo.append(float(lim.get('lower')));hi.append(float(lim.get('upper')))
    constants=[]
    for j in chain:
        origin=j.find('origin');tf=np.eye(4)
        if origin is not None:
            tf[:3,3]=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
            tf[:3,:3]=Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).as_matrix()
        axis=np.fromstring(j.find('axis').get('xyz'),sep=' ') if j.find('axis') is not None else None
        constants.append((j,tf,axis))
    def forward(q):
        values=dict(zip(active,q));m=np.eye(4)
        for j,tf,axis in constants:
            motion=np.eye(4)
            if j.get('type') in ('revolute','continuous'):
                motion[:3,:3]=Rotation.from_rotvec(axis*values.get(j.get('name'),0.)).as_matrix()
            m=m@tf@motion
        return m
    return forward,np.asarray(lo),np.asarray(hi)


def depth_targets(session,run):
    obs,_=session.observe(run/'observations');folder=run/'observations'/obs['observation_id']
    camera=obs['cameras']['head']['files'];d=np.load(folder/camera['depth_numpy_m_f32']['path'],allow_pickle=False)
    cal=json.loads((folder/camera['calibration']['path']).read_text())
    v,u=np.mgrid[0:d.shape[0]:2,0:d.shape[1]:2];z=d[::2,::2].ravel()
    rays=np.linalg.solve(np.asarray(cal['intrinsic_cv']),np.stack([u.ravel(),v.ravel(),np.ones(u.size)]))*z
    points=(np.asarray(cal['cam2world_cv'])@np.vstack([rays,np.ones(u.size)]))[:3].T
    points=points[np.isfinite(points).all(axis=1)]
    roi=points[(abs(points[:,0])<.5)&(points[:,1]>-.3)&(points[:,1]<.3)&(points[:,2]>.5)&(points[:,2]<1.)]
    if len(roi)<200:raise RuntimeError('insufficient RGB-D support-plane points')
    bins=np.arange(.5,1.005,.005);counts,edges=np.histogram(roi[:,2],bins)
    index=int(counts.argmax());plane=float(np.median(roi[(roi[:,2]>=edges[index])&(roi[:,2]<edges[index+1]),2]))
    upper=points[(points[:,2]>plane+.012)&(points[:,2]<plane+.3)]
    candidates={}
    for arm,sign in (('left',-1),('right',1)):
        options=[]
        for x in sign*np.array([.15,.2,.25,.1]):
            for y in (-.12,-.18,-.06,.0):
                nearby=np.linalg.norm(roi[:,:2]-[x,y],axis=1)<.04
                obstacle=float(np.min(np.linalg.norm(upper[:,:2]-[x,y],axis=1))) if len(upper) else 1.
                support=roi[nearby & (abs(roi[:,2]-plane)<.004)]
                if len(support)>=20 and obstacle>.08:
                    options.append({'xy':[float(x),y],'support_points':len(support),'observed_obstacle_distance_m':obstacle})
        candidates[arm]=options
    evidence={'source':'current head full-depth backprojection, horizontal histogram plane estimate',
        'observation_id':obs['observation_id'],'support_height_estimate_m':plane,
        'uncertainty':'single-view occlusion remains; observed empty patch is not a complete scene certificate',
        'candidates':candidates}
    save(run/'depth-derived-targets.json',evidence)
    return plane,candidates


def run_checks(run,s):
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    from ora.environment.backends.robodojo.ik import solve_ik
    from ora.environment.backends.robodojo.common import pose_error
    from ora.orchestrator.action_executor import execute_runtime_action
    from tracked_control import guard
    forward,lo,hi=cpu_fk();plane,patches=depth_targets(s,run);rng=np.random.default_rng(851630)
    rows=[];attempts=[];receipts=[]
    def execute(kind,args):
        obs,_=s.observe(run/'observations');source=run/'observations'/obs['observation_id']/'observation.json'
        action={'schema':'ora-motion-action.v3','action_id':'low-'+uuid.uuid4().hex,'action':kind,'arguments':args,
            'observation_id':obs['observation_id'],'bound_observation_sha256':hashlib.sha256(source.read_bytes()).hexdigest()}
        private=getattr(s,'private_evaluation',None)
        if private:private.active=action['action_id'];private.take(True)
        try:value=execute_runtime_action(s,action)
        finally:
            if private:private.take(True);private.active=None
        receipts.append(value);save(run/'low-motion-receipts.json',receipts)
        print('LOW_ACTION',kind,value['receipt']['execution_status'],flush=True)
        return value['receipt']
    for arm in ('left','right'):
        robot=s.robots[arm];origin=np.asarray(robot.entity_origin_pose)
        base=np.eye(4);base[:3,3]=origin[:3];base[:3,:3]=Rotation.from_quat(origin[[4,5,6,3]]).as_matrix()
        current=s._proprioception()['end_effectors'];initial=np.asarray(current[arm]['arm_joint_qpos'])
        selected=None
        for patch in patches[arm]:
            # 75 mm above the observed plane is lower than the previous 195 mm
            # qualification. Both actual moving-link/table clearance and IK
            # are checked; TCP height alone never establishes clearance.
            target=np.array([*patch['xy'],plane+.075])
            for seed in [initial,*rng.uniform(lo,hi,(12,6))]:
                sol=least_squares(lambda q:(base@forward(q))[:3,3]-target,
                    np.clip(seed,lo+1e-6,hi-1e-6),bounds=(lo,hi),max_nfev=100)
                m=base@forward(sol.x);gap,pair=s._self_collision_models[arm].clearance(sol.x)
                if np.linalg.norm(m[:3,3]-target)>.001 or gap<.003:continue
                states={a:np.asarray(v['arm_joint_qpos']) for a,v in current.items()};states[arm]=sol.x
                geometry=guard(s,states)
                if not geometry['clear'] or geometry[arm]['support_gap_m']<.008:continue
                pose=np.r_[m[:3,3],Rotation.from_matrix(m[:3,:3]).as_quat()].tolist()
                approach=pose.copy();approach[2]+=.065
                low=solve_ik(s,arm,pose);high=solve_ik(s,arm,approach)
                attempts.append({'arm':arm,'pose':pose,'low_status':low['ik_status'],'approach_status':high['ik_status']})
                save(run/'low-ik-attempts.json',attempts)
                if low['ik_status']=='Success' and high['ik_status']=='Success':selected=(pose,approach,patch);break
            if selected:break
        if selected is None:raise RuntimeError('no admitted RGB-D low-workspace candidate for '+arm)
        pose,approach,patch=selected;segments=[]
        for label,target in [('approach',approach),('descend',pose),('retreat',approach)]:
            receipt=execute('move_pose',{'targets':{arm:{'position_m':target[:3],'orientation_xyzw':target[3:]}},'interactions':{arm:'free_space'}})
            position,rotation=pose_error(target,s._proprioception()['end_effectors'][arm]['pose_xyz_xyzw'])
            segments.append({'segment':label,'status':receipt['execution_status'],'position_error_m':position,'rotation_error_rad':rotation,
                'passed':receipt['execution_status']=='reached' and position<=.003 and rotation<=.015})
            save(run/'low-progress.json',{'arm':arm,'segments':segments})
            if not segments[-1]['passed']:raise RuntimeError('low-workspace segment failed: '+arm+' '+label)
        home=execute('recover_motion',{'targets':{arm:'home'}})
        hp,hr=pose_error(s.home_poses[arm],s._proprioception()['end_effectors'][arm]['pose_xyz_xyzw'])
        row={'arm':arm,'surface_estimate_m':plane,'tcp_height_above_estimated_surface_m':pose[2]-plane,
            'selected_patch':patch,'segments':segments,'home_status':home['execution_status'],'home_position_error_m':hp,
            'home_rotation_error_rad':hr,'passed':home['execution_status']=='reached' and hp<=.003 and hr<=.015}
        rows.append(row);save(run/'low-workspace-checks.json',rows)
        if not row['passed']:raise RuntimeError('home failed after low workspace')
    return {'passed':all(r['passed'] for r in rows),'arms':rows,'loaded_grasp_tested':False}


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);run=require_data_path(p.parse_args().run)
    request=json.loads((run/'diagnostic-request.json').read_text());cfg=config(run);cfg['layout_id']=request['layout_id']
    save(run/'config.json',cfg);s=None;code=1;result={'llm_called':False,'host_only':True,'passed':False}
    files=list(HERE.glob('*.py'))+list((ROOT/'work/ora-b601-pickup').glob('*.py'))
    before={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files};save(run/'source-hashes-before.json',before)
    try:
        s=StackB601Session(cfg,run);s.start()
        recorder=s._execution_recorder;capture=recorder.capture;last=[time.monotonic()]
        recorder.due=lambda **kw:time.monotonic()-last[0]>=.1
        def completed_capture(*a,**kw):
            value=capture(*a,**kw)
            if value:last[0]=time.monotonic()
            return value
        recorder.capture=completed_capture
        result.update(run_checks(run,s));code=0 if result['passed'] else 2
    except BaseException:result['error']=traceback.format_exc();print(result['error'],flush=True)
    finally:
        if s and getattr(s,'drive_diagnostics',None):s.drive_diagnostics.close()
        if s and getattr(s,'started',False):s._capture_execution_boundary('terminal')
        if s and getattr(s,'_execution_recorder',None):s._execution_recorder.close()
        result['source_unchanged']=before=={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
        save(run/'low-workspace-report.json',result);print('LOW_DONE',code,flush=True)
        sys.stdout.flush();sys.stderr.flush();os._exit(code)


if __name__=='__main__':main()
