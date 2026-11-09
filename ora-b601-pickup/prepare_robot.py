"""Build robot-only CuRobo configuration from manufacturer URDF/STL; no scene input."""
from pathlib import Path
import xml.etree.ElementTree as E
import numpy as np,yaml,json,hashlib
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent/'robot';OUT.mkdir(exist_ok=True)
SRC=ROOT/'work/b601-rs-20261022/isaac-upstream/urdf/00-arm-rs_asm-v3'
r=E.parse(SRC/'urdf/00-arm-rs_asm-v3.urdf')
for mesh in r.findall('.//mesh'):mesh.set('filename',str((SRC/'meshes'/Path(mesh.get('filename')).name).resolve()))
r.write(OUT/'robot.urdf')
spheres={};bounds={}
for link in r.findall('link'):
 pts=[]
 for c in link.findall('collision'):
  m=c.find('geometry/mesh')
  if m is None:continue
  b=Path(m.get('filename')).read_bytes();v=np.frombuffer(b,dtype=np.dtype([('n','<f4',3),('v','<f4',(3,3)),('a','<u2')]),offset=84)['v'].reshape(-1,3).astype(float)
  o=c.find('origin');v=Rotation.from_euler('xyz',list(map(float,o.get('rpy','0 0 0').split()))).apply(v)+np.array(list(map(float,o.get('xyz','0 0 0').split())))
  pts.append(v)
 if not pts:continue
 v=np.concatenate(pts);low,high=v.min(0),v.max(0);bounds[link.get('name')]={'min':low.tolist(),'max':high.tolist()}
 # Conservative occupied voxel cover: each source triangle is covered by sampling its bounding box into voxels.
 # Cover entire mesh AABB (conservative, never claim accurate surface distance).
 # Subdivide ALL dimensions. Long-axis-only spheres expand a 14cm-wide base
 # 44mm below its actual bottom, permanently colliding with the support table.
 # Each circumsphere covers its complete cell; this remains a conservative
 # AABB cover rather than an unverified claim of exact mesh collision.
 step=.03;counts=np.maximum(1,np.ceil((high-low)/step).astype(int));width=(high-low)/counts
 ss=[]
 for idx in np.ndindex(*counts):ss.append({'center':(low+(np.array(idx)+.5)*width).tolist(),'radius':float(np.linalg.norm(width)*.5+.001)})
 spheres[link.get('name')]=ss
# Fixed links belong to one rigid collision group. Counting the tool spacer
# as another movable joint incorrectly checks permanently adjoining hardware.
group={l:l for l in spheres}
def root(a):
 while group[a]!=a:a=group[a]
 return a
for j in r.findall('joint'):
 a,b=j.find('parent').get('link'),j.find('child').get('link')
 if j.get('type')=='fixed' and a in group and b in group:group[root(b)]=root(a)
group={l:root(l) for l in group}
adj={l:[] for l in set(group.values())}
for j in r.findall('joint'):
 a,b=j.find('parent').get('link'),j.find('child').get('link')
 if a in group and b in group and group[a]!=group[b]:
  a,b=group[a],group[b];adj[a].append(b);adj[b].append(a)
# Neighbour and fixed-chain overlapping design envelopes, documented robot-only approximation.
original_adj={k:list(v) for k,v in adj.items()}
neighbours={a:set([a]+original_adj[a]+[c for b in original_adj[a] for c in original_adj.get(b,[])]) for a in adj}
adj={a:sorted(b for b in spheres if a!=b and group[b] in neighbours[group[a]]) for a in spheres}
names=[f'joint{i}' for i in range(1,7)];home=[0,-1,-1.2,0,0,0]
k={'format_version':2.0,'urdf_path':str(OUT/'robot.urdf'),'asset_root_path':str(OUT),'base_link':'base_link','tool_frames':['gripper_end'],'collision_link_names':list(spheres),'collision_spheres':spheres,'collision_sphere_buffer':0.,'self_collision_ignore':adj,'self_collision_buffer':{n:0. for n in spheres},'mesh_link_names':list(spheres),'lock_joints':{'joint_left':.05,'joint_right':.05},'load_meshes':False,'cspace':{'joint_names':names,'default_joint_position':home,'null_space_weight':[1.]*6,'cspace_distance_weight':[1.]*6,'max_acceleration':10.,'max_jerk':100.}}
(OUT/'curobo.yml').write_text(yaml.safe_dump({'robot_cfg':{'kinematics':k},'planner':{'frame_bias':[0,0,0]}}))
(OUT/'geometry-audit.json').write_text(json.dumps({'source_urdf':str(SRC/'urdf/00-arm-rs_asm-v3.urdf'),'source_sha256':hashlib.sha256((SRC/'urdf/00-arm-rs_asm-v3.urdf').read_bytes()).hexdigest(),'controlled_point':'gripper_end','collision_approximation':'conservative 3D per-link AABB cell circumspheres, maximum cell side 30mm; not calibrated collision surface','fixed_link_groups':group,'self_collision_exemptions':'same rigid group and up to two movable joints apart; all other pairs retained','bounds':bounds,'sphere_count':sum(map(len,spheres.values()))},indent=2))
print('prepared',OUT)
