"""Frozen generic tools. Only robot design, approved feedback and this run's files.

Contains no task trajectory, camera/world truth, environment geometry or seed data.
Available to native CLI as /robot/tools and generated programs on PYTHONPATH.
"""
import json
from pathlib import Path
import numpy as np
from geometry import robot_pose, finite, rigid


def load_robot(path='/robot/kinematics.json'):
    return json.loads(Path(path).read_text())


def forward_kinematics(joints, link='gripper_end', *, robot=None):
    robot = load_robot() if robot is None else robot
    return robot_pose(robot, joints, link).tolist()


def inverse_kinematics(target_xyz_m, current_joints, *, target_rotation=None,
                       max_joint_delta_rad=.25, position_tolerance_m=.002,
                       rotation_tolerance_rad=.02, robot=None):
    """Bounded numerical IK in base_link; result is not a collision-free path."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    robot=load_robot() if robot is None else robot
    q=finite(current_joints,(8,),'joint feedback')
    xyz=finite(target_xyz_m,(3,),'target position')
    if not np.isfinite(max_joint_delta_rad) or not 0<max_joint_delta_rad<=1:
        raise ValueError('max_joint_delta_rad must be in (0,1]')
    if not (0<position_tolerance_m<=.01 and 0<rotation_tolerance_rad<=.1):
        raise ValueError('Invalid IK residual tolerance')
    initial=robot_pose(robot,q)
    orientation=initial[:3,:3] if target_rotation is None else finite(target_rotation,(3,3),'target rotation')
    transform=np.eye(4);transform[:3,:3]=orientation;rigid(transform)
    joints={j['name']:j for j in robot['joints']}
    lo=np.array([joints[n]['limits']['lower'] for n in robot['joint_order'][:6]])
    hi=np.array([joints[n]['limits']['upper'] for n in robot['joint_order'][:6]])
    lo=np.maximum(lo,q[:6]-max_joint_delta_rad);hi=np.minimum(hi,q[:6]+max_joint_delta_rad)
    def residual(x):
        pose=robot_pose(robot,np.r_[x,q[6:]])
        return np.r_[pose[:3,3]-xyz,.15*Rotation.from_matrix(orientation.T@pose[:3,:3]).as_rotvec()]
    sol=least_squares(residual,q[:6],bounds=(lo,hi),max_nfev=200,ftol=1e-10,xtol=1e-10,gtol=1e-10)
    pose=robot_pose(robot,np.r_[sol.x,q[6:]])
    pe=float(np.linalg.norm(pose[:3,3]-xyz))
    re=float(np.linalg.norm(Rotation.from_matrix(orientation.T@pose[:3,:3]).as_rotvec()))
    return {'status':'solution' if pe<=position_tolerance_m and re<=rotation_tolerance_rad else 'unreachable_within_bounds',
            'positions':sol.x.tolist(),'position_error_m':pe,'rotation_error_rad':re,
            'frame':'base_link','link':'gripper_end','source':'manufacturer_robot_kinematics',
            'collision_checked':False}


def read_history_index(path='/history/index.json'):
    value=json.loads(Path(path).read_text())
    if not isinstance(value,list):raise ValueError('History index must be a list')
    return value


def summarize_json(path, *, limit=12):
    """Inspect large indexes without printing meshes, repeated history or blobs."""
    value=json.loads(Path(path).read_text())
    if isinstance(value,dict):
        return {k:({'type':type(v).__name__,'count':len(v)} if isinstance(v,(list,dict)) else v)
                for k,v in list(value.items())[:limit]}
    if isinstance(value,list):return {'type':'list','count':len(value),'first_items':value[:min(limit,3)]}
    return {'type':type(value).__name__,'value':value}
