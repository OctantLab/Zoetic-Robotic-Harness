"""B601 grasp admission against a locally observed horizontal support plane.

Only current public RGB-D/calibration and manufacturer jaw geometry are read.
This is a conservative endpoint/straight-approach screen, not a full-arm planner.
"""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from ora.agent.tools import observed_clearance as oc, observed_clearance_runtime as runtime
from ora.agent.tools.skill_candidates import _grasp_candidate
from ora.agent.tools.robot import ToolError
from camera_adapter import mount_transform_usd, SENSOR_ENVELOPE_M

MARGIN_M=.005


def support_plane(views, xy):
    clouds=[]
    for view in views:
        d=np.asarray(view.depth_m)[::2,::2]
        v,u=np.mgrid[:d.shape[0],:d.shape[1]];u=u*2;v=v*2
        K=np.asarray(view.intrinsic);T=np.asarray(view.camera_to_world)
        good=np.isfinite(d)&(d>.03)&(d<2.5)
        xyz=np.c_[(u[good]-K[0,2])*d[good]/K[0,0],(v[good]-K[1,2])*d[good]/K[1,1],d[good]]
        world=xyz@T[:3,:3].T+T[:3,3]
        radius=np.linalg.norm(world[:,:2]-np.asarray(xy),axis=1)
        clouds.append(world[(radius>.055)&(radius<.22)])
    if not clouds or sum(len(c) for c in clouds)<100:return None
    cloud=np.vstack(clouds);bins=np.floor(cloud[:,2]/.003).astype(int)
    labels,counts=np.unique(bins,return_counts=True)
    for label in labels[np.argsort(counts)[::-1][:8]]:
        selected=cloud[np.abs(cloud[:,2]-(label+.5)*.003)<.004]
        if len(selected)<100 or np.min(np.ptp(selected[:,:2],axis=0))<.08:continue
        # A robust horizontal-plane fit, not a simulator tabletop lookup.
        z=float(np.median(selected[:,2]));inliers=selected[np.abs(selected[:,2]-z)<.002]
        if len(inliers)>=100:
            return {'z_m':float(np.median(inliers[:,2])),'inliers':len(inliers),
                    'spread_m':float(np.quantile(inliers[:,2],.95)-np.quantile(inliers[:,2],.05)),
                    'source':'current metric depth; dominant local horizontal surface; not ground truth'}
    return None


def check_poses(poses, geometry, plane):
    rows=[]
    mount=mount_transform_usd();size=np.asarray(SENSOR_ENVELOPE_M)
    sensor=oc.box_corners([-size[0]/2,-size[1]/2,.005], [size[0]/2,size[1]/2,.005+size[2]])
    sensor=sensor@mount[:3,:3].T+mount[:3,3]
    for name,pose in poses.items():
        turn=Rotation.from_quat(pose[3:]).as_matrix()
        # Opening/closure changes the lowest point for tilted fingers. Check
        # both limits of the full linear jaw stroke, not only its current width.
        finger_min=min(float(oc.footprint_at(pose,finger_qpos=[q,q],fingers=geometry.fingers).points[:,2].min()) for q in (0.,.05))
        camera_min=float((sensor@turn.T+np.asarray(pose[:3]))[:,2].min())
        rows.append({'stage':name,'finger_clearance_m':finger_min-plane['z_m'],
                     'sensor_clearance_m':camera_min-plane['z_m']})
    return {'passed':all(min(r['finger_clearance_m'],r['sensor_clearance_m'])>=MARGIN_M for r in rows),
            'required_clearance_m':MARGIN_M,'support_plane':plane,'checks':rows,
            'scope':'pregrasp/contact and their fixed-orientation straight approach; not whole-arm swept clearance'}


def check_grasp(host, arguments):
    control,root,obs,_,_=host._current_grip_state()
    resolved=_grasp_candidate(host,str(arguments['candidate_id']),str(control['observation_id']))
    candidate=resolved['candidate'];arm=resolved['arm']
    def pose(value):return [*value['position_m'],*value['orientation_xyzw']]
    poses={key:pose(candidate[key]) for key in ('pregrasp_pose','contact_pose')}
    views,_=runtime._views(obs,root)
    plane=support_plane(views,poses['contact_pose'][:2])
    result={'passed':False,'reason':'support_plane_unobserved'} if plane is None else check_poses(poses,runtime._geometry(host)[arm],plane)
    event={'event':'b601_public_grasp_clearance','observation_id':obs['observation_id'],
           'candidate_id':arguments['candidate_id'],**result}
    with (host.control_root/'grasp-clearance.jsonl').open('a') as stream:stream.write(json.dumps(event)+'\n')
    if not result['passed']:
        raise ToolError('B601 grasp would put a finger or wrist camera too close to the observed support, or support is unobserved. Reobserve/replan a higher or differently oriented candidate.',
            code='b601_grasp_clearance',field='candidate_id',received=arguments['candidate_id'],
            retryable=True,retry_requires_changed_arguments=True,constraints=result)
    return result
