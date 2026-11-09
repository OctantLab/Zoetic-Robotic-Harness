"""Offline robot-only numerical test of fixed-link camera transform hypothesis."""
from pathlib import Path
import json
import re
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
urdf=ET.parse(HERE/'robot/robot.urdf')
o=urdf.find("joint[@name='j_gripper_end']/origin")
J=np.eye(4)
J[:3,3]=np.fromstring(o.get('xyz'),sep=' ')
J[:3,:3]=Rotation.from_euler('xyz',np.fromstring(o.get('rpy'),sep=' ')).as_matrix()
text=(ROOT/'work/b601-rs-20261022/isaac-upstream/usd/RS-rebot-dev-arm/payloads/RS-rebot-dev-arm_base.usd').read_text()
start=text.index('def Xform "gripper_end"')
chunk=text[start:text.index('def Xform',start+10)]
assert '!resetXformStack!' in chunk
U=np.eye(4)
U[:3,3]=np.fromstring(re.search(r'xformOp:translate = \(([^)]+)',chunk)[1],sep=',')
q=np.fromstring(re.search(r'xformOp:orient = \(([^)]+)',chunk)[1],sep=',')
U[:3,:3]=Rotation.from_quat(q[[1,2,3,0]]).as_matrix()
M=np.eye(4)
M[:3,3]=[-.07,0,.05]
M[:3,:3]=Rotation.from_euler('XYZ',[0,-80,-90],degrees=True).as_matrix()@np.diag([1,-1,-1])
path=HERE/'qualification-7e53224e/camera-diagnostic-00/diagnostics.json'
diagnostic=json.loads(path.read_text())
rows=[]
for arm in ('left','right'):
 p=diagnostic['proprioception']['end_effectors'][arm]['pose_xyz_xyzw']
 T=np.eye(4);T[:3,3]=p[:3];T[:3,:3]=Rotation.from_quat(p[3:]).as_matrix()
 C=np.asarray(diagnostic['cameras'][arm+'_wrist']['cam2world_cv'])
 measured=np.linalg.inv(T)@C
 predicted=np.linalg.inv(J)@U@M
 error=float(np.max(np.abs(measured-predicted)))
 assert error<1e-5, (arm,error)
 rows.append({'arm':arm,'max_matrix_error':error,
              'actual_relative_translation_m':measured[:3,3].tolist(),
              'predicted_wrong_relative_translation_m':predicted[:3,3].tolist()})
# Proposed attachment directly to link6, with true URDF fixed transform.
rig=M@np.diag([1,-1,-1,1])
link6_mount=J@rig
result={'hypothesis':'actual camera = actual link6 * source-absolute gripper_end transform * configured mount',
        'rows':rows,'link6_mount_position_m':link6_mount[:3,3].tolist(),
        'link6_mount_quaternion_xyzw':Rotation.from_matrix(link6_mount[:3,:3]).as_quat().tolist(),
        'scope':'exact numerical fit of observed frames, robot URDF and USD source only; mechanism requires live USD/Fabric body comparison'}
print(json.dumps(result,indent=2))
