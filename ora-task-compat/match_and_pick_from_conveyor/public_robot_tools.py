"""Manufacturer-only kinematics in base_link; no scene or task knowledge."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation


def _robot(urdf):
    return ET.parse(urdf or Path(__file__).parents[1]/'design/robot.urdf').getroot()


def joint_order(urdf=None):
    return [j.get('name') for j in _robot(urdf).findall('joint') if j.get('type')!='fixed']


def forward_kinematics(joints, link='gripper_end', *, urdf=None):
    tree=_robot(urdf);order=joint_order(urdf);q=np.asarray(joints,dtype=float)
    if q.shape!=(len(order),) or not np.isfinite(q).all():raise ValueError('finite joints in joint_order required')
    positions=dict(zip(order,q));poses={'base_link':np.eye(4)};pending=list(tree.findall('joint'))
    while pending:
        count=len(pending)
        for joint in pending[:]:
            parent=joint.find('parent').get('link')
            if parent not in poses:continue
            origin=joint.find('origin');transform=np.eye(4);motion=np.eye(4)
            if origin is not None:
                transform[:3,3]=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
                transform[:3,:3]=Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).as_matrix()
            if joint.get('type')!='fixed':
                axis=np.fromstring(joint.find('axis').get('xyz'),sep=' ');axis/=np.linalg.norm(axis)
                value=positions[joint.get('name')]
                if joint.get('type')=='prismatic':motion[:3,3]=axis*value
                elif joint.get('type') in ('revolute','continuous'):motion[:3,:3]=Rotation.from_rotvec(axis*value).as_matrix()
                else:raise ValueError('unsupported manufacturer joint')
            poses[joint.find('child').get('link')]=poses[parent]@transform@motion;pending.remove(joint)
        if len(pending)==count:raise ValueError('disconnected robot')
    return poses[link].tolist()


def inverse_kinematics(target_transform, current_joints, *, max_joint_delta_rad=.25, urdf=None):
    """Bounded six-axis IK, preserving fingers. No collision/path certification."""
    from scipy.optimize import least_squares
    q=np.asarray(current_joints,dtype=float);forward_kinematics(q,urdf=urdf)
    target=np.asarray(target_transform,dtype=float)
    if target.shape!=(4,4) or not np.isfinite(target).all() or not np.allclose(target[3],[0,0,0,1]):raise ValueError('SE(3) target required')
    if not np.allclose(target[:3,:3].T@target[:3,:3],np.eye(3),atol=1e-6) or np.linalg.det(target[:3,:3])<.999999:raise ValueError('proper rotation required')
    if not 0<max_joint_delta_rad<=1:raise ValueError('joint delta must be in (0,1]')
    joints={j.get('name'):j for j in _robot(urdf).findall('joint')};order=joint_order(urdf)[:6]
    low=np.maximum([float(joints[n].find('limit').get('lower')) for n in order],q[:6]-max_joint_delta_rad)
    high=np.minimum([float(joints[n].find('limit').get('upper')) for n in order],q[:6]+max_joint_delta_rad)
    def errors(x):
        pose=np.asarray(forward_kinematics(np.r_[x,q[6:]],urdf=urdf))
        return np.r_[pose[:3,3]-target[:3,3],.15*Rotation.from_matrix(target[:3,:3].T@pose[:3,:3]).as_rotvec()]
    solution=least_squares(errors,q[:6],bounds=(low,high),max_nfev=200,ftol=1e-10,xtol=1e-10,gtol=1e-10)
    residual=errors(solution.x);pe=float(np.linalg.norm(residual[:3]));re=float(np.linalg.norm(residual[3:])/.15)
    return {'status':'solution' if pe<=.002 and re<=.015 else 'unreachable_within_bounds',
        'joints':np.r_[solution.x,q[6:]].tolist(),'position_error_m':pe,'rotation_error_rad':re,
        'frame':'base_link','link':'gripper_end','source':'manufacturer robot URDF','collision_checked':False}
