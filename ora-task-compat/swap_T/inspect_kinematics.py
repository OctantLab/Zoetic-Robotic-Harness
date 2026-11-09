"""CPU-only bounded numerical IK cross-check using robot URDF, no scene solver."""
import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path[:0]=[str(HERE),str(ROOT/'work'),str(ROOT/'work/ora-b601-pickup')]
from launch import save
from isaac_storage import require_data_path

def main():
 p=argparse.ArgumentParser();p.add_argument('run',type=Path);args=p.parse_args();run=require_data_path(args.run)
 tree=ET.parse(ROOT/'work/ora-b601-pickup/robot/robot.urdf').getroot();joint_by_child={j.find('child').get('link'):j for j in tree.findall('joint')}
 chain=[];link='gripper_end'
 while link!='base_link':
  j=joint_by_child[link];chain.append(j);link=j.find('parent').get('link')
 chain.reverse();fixed=[];axes=[];indices=[]
 names=[f'joint{i}' for i in range(1,7)];bounds=np.array([[float(tree.find(f"joint[@name='{n}']/limit").get(k)) for k in ('lower','upper')] for n in names])
 for j in chain:
  o=j.find('origin');M=np.eye(4);M[:3,3]=np.fromstring(o.get('xyz','0 0 0'),sep=' ');M[:3,:3]=Rotation.from_euler('xyz',np.fromstring(o.get('rpy','0 0 0'),sep=' ')).as_matrix()
  fixed.append(M);indices.append(names.index(j.get('name')) if j.get('name') in names else None);a=j.find('axis');axes.append(np.fromstring(a.get('xyz'),sep=' ') if a is not None else None)
 def fk(q):
  T=np.eye(4)
  for M,i,axis in zip(fixed,indices,axes):
   T=T@M
   if i is not None:
    R=np.eye(4);R[:3,:3]=Rotation.from_rotvec(axis*q[i]).as_matrix();T=T@R
  return T
 rows=[];rng=np.random.default_rng(173)
 for arm,bx in (('left',-.3),('right',.3)):
  base=np.eye(4);base[:3,3]=[bx,-.45,.765];base[:3,:3]=Rotation.from_euler('z',np.pi/2).as_matrix()
  for target_i,xpos in enumerate((-.06,.06)):
   for height in (.8625,.9325,1.0025):
    for heading in (0.,np.pi/2,np.pi,3*np.pi/2):
     x=np.array([0,0,-1.]);y=np.array([np.cos(heading),np.sin(heading),0]);z=np.cross(x,y)
     world=np.eye(4);world[:3,:3]=np.column_stack([x,y,z]);world[:3,3]=[xpos,-.175,height];goal=np.linalg.inv(base)@world
     def residual(q):
      T=fk(q);return np.r_[(T[:3,3]-goal[:3,3])*4,Rotation.from_matrix(goal[:3,:3].T@T[:3,:3]).as_rotvec()]
     best=None
     for seed in [np.array([0,-1,-1.2,0,0,0])]+list(rng.uniform(bounds[:,0]+1e-6,bounds[:,1]-1e-6,(11,6))):
      out=least_squares(residual,seed,bounds=(bounds[:,0],bounds[:,1]),max_nfev=140,ftol=1e-7,xtol=1e-7,gtol=1e-7)
      T=fk(out.x);pos=float(np.linalg.norm(T[:3,3]-goal[:3,3]));angle=float(Rotation.from_matrix(goal[:3,:3].T@T[:3,:3]).magnitude())
      row=dict(arm=arm,target=f't{target_i}',height_m=height,heading_rad=heading,joint_target=out.x.tolist(),position_error_m=pos,orientation_error_rad=angle,
       geometric_ik_found=pos<.001 and angle<.02,collision_checked=False)
      if best is None or pos*4+angle<best['position_error_m']*4+best['orientation_error_rad']:best=row
      if row['geometric_ik_found']:break
     rows.append(best)
     print('CPU_IK',arm,target_i,height,round(heading,2),best['geometric_ik_found'],round(best['position_error_m'],5),round(best['orientation_error_rad'],5),flush=True)
     save(run/'independent-urdf-ik.json',dict(scope='bounded geometric search only; no self/scene/inter-arm collision certificate',rows=rows))

if __name__=='__main__':main()
