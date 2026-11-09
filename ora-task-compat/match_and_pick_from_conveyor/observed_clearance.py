"""Discrete robot-sphere screen against only current RGB-D-derived surfaces."""
import uuid
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from formal_io import save


def world_spheres(session,arm,joints):
    c,r,links=session._self_collision_models[arm].link_spheres(joints)
    base=np.asarray(session.robots[arm].entity_origin_pose)
    rotation=Rotation.from_quat(base[[4,5,6,3]]).as_matrix()
    return c@rotation.T+base[:3],r,links


def capture_cloud(session):
    from ora.environment.backends.robodojo.session import CAMERAS
    raw=session.environment.get_obs();points=[]
    for public,camera in CAMERAS.items():
        depth=np.asarray(raw['vision'][camera]['depth'])
        K,T=session._calibration(camera);K=np.asarray(K);T=np.asarray(T)
        v,u=np.indices(depth.shape);good=np.isfinite(depth)&(depth>0)&(depth<3.)
        rays=np.stack((u[good],v[good],np.ones(np.count_nonzero(good))))
        cloud=(np.linalg.solve(K,rays)*depth[good]).T
        points.append(cloud@T[:3,:3].T+T[:3,3])
    points=np.concatenate(points)
    # Voxel representative error <= sqrt(3)*5mm, included in 15mm margin.
    _,indices=np.unique(np.floor(points/.005).astype(np.int32),axis=0,return_index=True)
    points=points[indices]
    robot_points=np.zeros(len(points),bool)
    state=session._proprioception()['end_effectors']
    for arm in state:
        c,r,_=world_spheres(session,arm,state[arm]['arm_joint_qpos'])
        tree=cKDTree(points)
        for center,radius in zip(c,r):
            robot_points[tree.query_ball_point(center,float(radius)+.005)]=True
    return points[~robot_points],{'physics_step':session._clock(),'cameras':list(CAMERAS),
        'source':'current RGB-D and manufacturer robot geometry only',
        'robot_surface_exclusion':'current robot spheres +5mm; overlapping surfaces remain ambiguous',
        'voxel_m':.005,'margin_m':.015,'points':int((~robot_points).sum()),
        'hidden_geometry_certified':False,'carried_object_certified':False}


#: Contact-approach segments may bring the fingers onto the grasp target itself.
CONTACT_SEGMENTS=('precontact','local')
#: Around the commanded finger endpoint, observed points are the target being
#: grasped; only finger spheres are exempted there. Other links, other surfaces
#: and every free-space move keep the full margin.
TARGET_EXEMPT_RADIUS_M=.06


def screen(session,joint_targets,cloud,contact_segment=False):
    tree=cKDTree(cloud);state=session._proprioception()['end_effectors'];rows=[]
    for arm,end in joint_targets.items():
        start=np.asarray(state[arm]['arm_joint_qpos']);end=np.asarray(end)
        exempt_centre=None
        if contact_segment:
            c,_,links=world_spheres(session,arm,end)
            fingers=np.array([name.startswith('gripper') for name in links])
            if fingers.any():exempt_centre=c[fingers].mean(axis=0)
        count=max(2,int(np.ceil(np.max(np.abs(end-start))/.01))+1)
        initial=None;minimum=float('inf');bad=None
        for i,fraction in enumerate(np.linspace(0,1,count)):
            c,r,links=world_spheres(session,arm,start+fraction*(end-start))
            chosen=np.array([name!='base_link' for name in links])
            if exempt_centre is None:
                gaps=tree.query(c[chosen])[0]-r[chosen]-.015
            else:
                finger=np.array([name.startswith('gripper') for name in links])[chosen]
                gaps=tree.query(c[chosen])[0]-r[chosen]-.015
                far=cloud[np.linalg.norm(cloud-exempt_centre,axis=1)>TARGET_EXEMPT_RADIUS_M]
                if finger.any():
                    gaps[finger]=(cKDTree(far).query(c[chosen][finger])[0]-r[chosen][finger]-.015) if len(far) else np.inf
            if initial is None:initial=gaps.copy()
            minimum=min(minimum,float(gaps.min()))
            # Existing ambiguous robot-surface overlap is not clearance. Permit
            # movement out of it, never deeper by >2mm. Persist that limitation.
            limit=np.minimum(initial,-.002)
            if np.any(gaps<limit-.002):bad=i;break
        rows.append({'arm':arm,'samples':count,'minimum_margin_m':minimum,
            'first_refused_sample':bad,'passed':bad is None,
            'initial_ambiguous_spheres':int(np.count_nonzero(initial<0)),
            'finger_target_exemption':None if exempt_centre is None else {'centre_m':exempt_centre.tolist(),'radius_m':TARGET_EXEMPT_RADIUS_M}})
    return {'passed':all(r['passed'] for r in rows),'arms':rows,
            'scope':'sampled empty-robot swept geometry; observed surfaces only; no continuous or payload guarantee'}


def install(session,run):
    from ora.environment.backends.robodojo import motion_stall
    original=motion_stall.drive_until_settled
    def drive(execution,**kwargs):
        if execution.session is session:
            cloud,source=capture_cloud(session)
            if not len(cloud):raise RuntimeError('observed scene cloud empty')
            result=screen(session,kwargs['joint_targets'],cloud,contact_segment=kwargs['segment'] in CONTACT_SEGMENTS)
            result['source']=source
            name=f'{session.action_sequence:04d}-{kwargs["segment"]}'
            if not result['passed']:
                # The executor opened controller/action-NNNN.jsonl before this
                # hook and only advances the sequence when a receipt persists.
                # Keep the journal under a refused name so the next action can
                # open its own; a refusal must not block every later command.
                journal=session.output_root/'controller'/f'action-{session.action_sequence:04d}.jsonl'
                if journal.exists():
                    kept=journal.with_name(f'{journal.stem}.refused-{uuid.uuid4().hex[:12]}.jsonl')
                    journal.rename(kept)
                    result['refused_journal']={'path':kept.relative_to(session.output_root).as_posix(),
                        'physics_samples':sum(1 for line in kept.open() if line.strip())}
                name+=f'-refused-{uuid.uuid4().hex[:8]}'
            save(run/'path-screen'/f'{name}.json',result)
            if not result['passed']:raise ValueError('current observed scene blocks sampled arm path')
        return original(execution,**kwargs)
    motion_stall.drive_until_settled=drive
