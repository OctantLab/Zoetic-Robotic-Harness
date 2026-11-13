"""Simulation adapter: read the harness's public observation packets as Frames.

Reads only what the model itself is given in sensor-only mode
(`<run>/public/observations/obs-*/` and `<run>/public/robot/`): JPEG colour,
float32 depth, per-camera calibration and the robot's own readings. It never
opens a `private-*` file, the scene, or simulator state, and it imports no
simulator or harness module.
"""
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from .. import geometry as g
from ..frames import Frame
from ..kinematics import Arm
from ..rig import ArmRig, Rig

CAMERA_ARM = {'left_wrist': 'left', 'right_wrist': 'right'}


def _public(run):
    run = Path(run)
    return run if (run / 'observations').is_dir() else run / 'public'


def list_observations(run):
    """Observation directories of a task run in capture order."""
    out = []
    for d in (_public(run) / 'observations').glob('obs-*'):
        try:
            packet = json.loads((d / 'packet.json').read_text())
        except (OSError, ValueError):
            continue
        out.append((packet.get('sequence', 0), d))
    return [d for _, d in sorted(out, key=lambda x: x[0])]


def read_depth(path):
    path = Path(path)
    if path.suffix == '.npy':
        return np.load(path, allow_pickle=False)
    with zipfile.ZipFile(path) as z:
        name = 'depth.npy' if 'depth.npy' in z.namelist() else z.namelist()[0]
        return np.load(io.BytesIO(z.read(name)), allow_pickle=False)


def read_rgb(path):
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB'))


def robot_design(run):
    """The robot's own URDF and controlled link, as published to the model."""
    public = _public(run)
    index = json.loads((public / 'robot/geometry-index.json').read_text())
    return public / 'robot/design/robot.urdf', index['controlled_link']


def estimate_rig(obs_dir, run=None):
    """Recover the rig from one observation of the same run.

    arm base   = measured tip pose x inverse(forward kinematics of the joint readings)
    wrist mount = inverse(measured tip pose) x published wrist camera pose
    On a real robot these come from calibration instead.
    """
    obs_dir = Path(obs_dir)
    run = run or obs_dir.parents[2]
    urdf, tip = robot_design(run)
    packet = json.loads((obs_dir / 'packet.json').read_text())
    arm = Arm(urdf, tip)
    finger_joints = [j.name for j in arm.joints.values() if j.kind == 'prismatic' and j.parent == tip]
    arms, fixed = {}, {}
    for name, ee in packet['proprioception']['end_effectors'].items():
        T_ref_tip = g.pose_to_matrix(ee['pose_xyz_xyzw'])
        camera = next((c for c, a in CAMERA_ARM.items() if a == name and (obs_dir / c / 'calibration.json').exists()), '')
        T_tip_cam = None
        if camera:
            cal = json.loads((obs_dir / camera / 'calibration.json').read_text())
            T_tip_cam = g.invert(T_ref_tip) @ np.array(cal['cam2world_cv'])
        arms[name] = ArmRig(name=name, urdf=str(urdf), tip_link=tip,
                            T_ref_base=T_ref_tip @ g.invert(arm.fk(ee['arm_joint_qpos'])),
                            camera=camera, T_tip_cam=T_tip_cam, finger_joints=finger_joints, _arm=arm)
    for cam_dir in sorted(obs_dir.iterdir()):
        if cam_dir.is_dir() and cam_dir.name not in CAMERA_ARM and (cam_dir / 'calibration.json').exists():
            fixed[cam_dir.name] = np.array(json.loads((cam_dir / 'calibration.json').read_text())['cam2world_cv'])
    return Rig(reference_frame='harness tool frame ("world", episode-local), metres', arms=arms, fixed_cameras=fixed,
               sources={'arm_base': 'tip pose reading x inverse FK of joint readings, observation ' + obs_dir.name,
                        'wrist_mount': 'inverse tip pose reading x published wrist camera pose, observation ' + obs_dir.name,
                        'fixed_cameras': 'published per-observation calibration',
                        'physical_independent_calibration': False})


def read_observation(obs_dir, cameras=None, rig=None, pose_source='published', robot_filter=True, box_margin=0.015):
    """One harness observation -> list of Frames.

    pose_source 'published' takes each camera pose from its calibration.json;
    'kinematic' recomputes wrist poses from joint readings and the rig (the path
    a real robot uses) and keeps fixed cameras from the rig.
    robot_filter attaches robot-body boxes (needs a rig) so the fusion can drop
    the robot's own arms and fingers.
    """
    obs_dir = Path(obs_dir)
    packet = json.loads((obs_dir / 'packet.json').read_text())
    if pose_source == 'kinematic' and rig is None:
        raise ValueError('kinematic poses need a rig')
    boxes = []
    if robot_filter and rig is not None:
        for name, ee in packet['proprioception']['end_effectors'].items():
            if name in rig.arms:
                boxes += rig.arms[name].body_boxes(ee['arm_joint_qpos'], ee.get('gripper_finger_qpos'), box_margin)
    frames = []
    for camera in cameras or sorted(packet['cameras']):
        d = obs_dir / camera
        if not (d / 'depth.npz').exists():
            continue
        cal = json.loads((d / 'calibration.json').read_text())
        if cal.get('depth_kind', 'distance_to_image_plane') != 'distance_to_image_plane':
            raise ValueError('unsupported depth kind: %s' % cal.get('depth_kind'))
        T, source = np.array(cal['cam2world_cv']), 'published per-observation calibration'
        if pose_source == 'kinematic':
            arm_rig = rig.arm_of_camera(camera)
            if arm_rig is not None:
                ee = packet['proprioception']['end_effectors'][arm_rig.name]
                T, source = arm_rig.camera_pose(q=ee['arm_joint_qpos']), 'joint readings x URDF forward kinematics x wrist mount'
            elif camera in rig.fixed_cameras:
                T, source = rig.fixed_cameras[camera], 'rig fixed-camera pose'
        frames.append(Frame(frame_id='%s/%s' % (obs_dir.name, camera), camera=camera, depth_m=read_depth(d / 'depth.npz'),
                            K=np.array(cal['intrinsic_cv']), T_base_cam=T, time_s=float(packet['simulation_seconds']),
                            rgb=read_rgb(d / 'rgb.jpg') if (d / 'rgb.jpg').exists() else None, pose_source=source,
                            robot_boxes=boxes,
                            meta={'observation_id': packet['observation_id'], 'sequence': packet.get('sequence'),
                                  'project_seconds': packet.get('project_seconds'),
                                  'rgb': str(d / 'rgb.jpg'), 'depth': str(d / 'depth.npz')}))
    return frames


def arm_state(obs_dir, arm):
    packet = json.loads((Path(obs_dir) / 'packet.json').read_text())
    ee = packet['proprioception']['end_effectors'][arm]
    return np.array(ee['arm_joint_qpos']), ee.get('gripper_finger_qpos'), g.pose_to_matrix(ee['pose_xyz_xyzw'])


def move_pose_arguments(view):
    """A planned view as arguments for the harness `move_pose` tool (absolute tip pose)."""
    pose = view['tip_pose_xyz_xyzw']
    return {'targets': {view['arm']: {'position_mode': 'absolute', 'position_m': [float(v) for v in pose[:3]],
                                      'orientation_mode': 'absolute_quaternion',
                                      'orientation_xyzw': [float(v) for v in pose[3:]], 'interaction': 'free_space'}}}
