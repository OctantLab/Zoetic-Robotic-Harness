"""Host-only visual finger vertices from archived robot state; not PhysX contacts."""
import json
from pathlib import Path
import struct
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

HERE=Path(__file__).parent


def transform(origin):
    m=np.eye(4)
    if origin is not None:
        m[:3,3]=np.fromstring(origin.get('xyz','0 0 0'),sep=' ')
        m[:3,:3]=Rotation.from_euler('xyz',np.fromstring(origin.get('rpy','0 0 0'),sep=' ')).as_matrix()
    return m


def vertices(path):
    raw=Path(path).read_bytes();n=struct.unpack_from('<I',raw,80)[0]
    if len(raw)!=84+n*50:raise ValueError('Expected binary STL')
    dtype=np.dtype([('normal','<f4',(3,)),('vertices','<f4',(3,3)),('attr','<u2')])
    return np.frombuffer(raw,offset=84,count=n,dtype=dtype)['vertices'].reshape(-1,3).astype(float)


def analyze():
    robot=ET.parse(HERE/'robot/robot.urdf').getroot()
    records=[]
    for p in sorted((HERE/'camera-framing-061b51dd/frames').glob('*/selected/metadata.json')):
        data=json.loads(p.read_text())
        state=data['proprioception']['end_effectors']['right'];ee=np.eye(4)
        ee[:3,3]=state['pose_xyz_xyzw'][:3]
        ee[:3,:3]=Rotation.from_quat(state['pose_xyz_xyzw'][3:]).as_matrix()
        for name,q in zip(('left','right'),state['gripper_finger_qpos']):
            joint=robot.find(f"joint[@name='joint_{name}']")
            assert joint.find('parent').get('link')=='gripper_end'
            relative=transform(joint.find('origin'))
            motion=np.eye(4);motion[:3,3]=np.fromstring(joint.find('axis').get('xyz'),sep=' ')*q
            finger=ee@relative@motion
            link=robot.find(f"link[@name='gripper_{name}']")
            for kind in ('visual','collision'):
                world=[]
                for geom in link.findall(kind):
                    mesh=geom.find('geometry/mesh');v=vertices(mesh.get('filename'))
                    scale=np.fromstring(mesh.get('scale','1 1 1'),sep=' ');v=v*scale
                    t=finger@transform(geom.find('origin'))
                    world.append(v@t[:3,:3].T+t[:3,3])
                points=np.concatenate(world);i=np.argmin(points[:,2])
                records.append({'stage':p.parents[1].name,'finger':name,'geometry':kind,
                    'minimum_vertex_world_xyz_m':points[i].tolist(),
                    'tcp_z_m':state['pose_xyz_xyzw'][2],
                    'simulation_seconds':data['simulation_seconds']})
    return {'source':'archived measured robot EE and finger encoders + manufacturer STL/URDF',
            'claim_boundary':'robot geometry only; not a cooked PhysX collider/contact/penetration proof',
            'records':records}


if __name__=='__main__':
    destination=HERE/'reports/repair-20261028/scissors-finger-geometry.json'
    destination.parent.mkdir(parents=True,exist_ok=True)
    result=analyze();destination.write_text(json.dumps(result,indent=2))
    for row in result['records']:
        if row['geometry']=='visual':print(row['stage'],row['finger'],row['minimum_vertex_world_xyz_m'])
