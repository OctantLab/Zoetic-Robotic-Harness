"""CPU engineering search over tabletop mounts; never a policy trajectory."""
import argparse,json,sys
from pathlib import Path
from types import SimpleNamespace as S
import numpy as np
import yaml
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path[:0]=[str(HERE),str(ROOT/'work'),str(ROOT/'ORA'),str(ROOT/'work/ora-b601-pickup')]
from launch import save
from isaac_storage import require_data_path
from kinematics_adapter import bind_collision_screens

def main():
 p=argparse.ArgumentParser();p.add_argument('run',type=Path);a=p.parse_args();run=require_data_path(a.run)
 k=yaml.safe_load((ROOT/'work/ora-b601-pickup/robot/curobo.yml').read_text())['robot_cfg']['kinematics']
 s=S(robots={a:S(robot_name='b601_rs',arm_joints_name=[f'joint{i}' for i in range(1,7)]) for a in ('left','right')},environment=S(robot_manager=S(ik_solver={'b601_rs':S(robot_cfg={'robot_cfg':{'kinematics':k}})})))
 bind_collision_screens(s);model=s._self_collision_models['left']
 import xml.etree.ElementTree as ET
 tree=ET.parse(k['urdf_path']).getroot();bounds=np.array([[float(tree.find(f"joint[@name='joint{i}']/limit").get(key)) for key in ('lower','upper')] for i in range(1,7)])
 rng=np.random.default_rng(89);rows=[]
 for bx,by in ((-.30,-.45),(-.22,-.45),(-.18,-.45),(-.22,-.50),(-.18,-.50),(-.22,-.55),(-.18,-.55),(-.26,-.50)):
  base=np.eye(4);base[:3,3]=[bx,by,.765];base[:3,:3]=Rotation.from_euler('z',np.pi/2).as_matrix()
  count=0
  for target_idx,tx in enumerate((-.06,.06)):
   for heading in (0.,np.pi/2):
    best=None
    for tilt_deg in (0.,-20.,20.,-35.,35.):
     y=np.array([np.cos(heading),np.sin(heading),0]);down=np.array([0.,0.,-1.]);t=np.deg2rad(tilt_deg)
     x=down*np.cos(t)+np.cross(y,down)*np.sin(t);z=np.cross(x,y)
     world=np.eye(4);world[:3,:3]=np.column_stack([x,y,z]);world[:3,3]=[tx,-.175,.8525];goal=np.linalg.inv(base)@world
     def residual(q):
      T=model._link_frames(q)['gripper_end'];return np.r_[(T[:3,3]-goal[:3,3])*4,Rotation.from_matrix(goal[:3,:3].T@T[:3,:3]).as_rotvec()]
     for seed in [np.array([0,-1,-1.2,0,0,0])]+list(rng.uniform(bounds[:,0]+1e-5,bounds[:,1]-1e-5,(3,6))):
      out=least_squares(residual,seed,bounds=(bounds[:,0],bounds[:,1]),max_nfev=110,ftol=1e-6,xtol=1e-6,gtol=1e-6)
      T=model._link_frames(out.x)['gripper_end'];pos=float(np.linalg.norm(T[:3,3]-goal[:3,3]));ang=float(Rotation.from_matrix(goal[:3,:3].T@T[:3,:3]).magnitude())
      clear,pair=model.clearance(out.x);valid=pos<.001 and ang<.02 and clear>.0005
      row=dict(base_position_m=[bx,by,.765],target=f't{target_idx}',heading_rad=heading,tilt_deg=tilt_deg,position_m=world[:3,3].tolist(),
       orientation_xyzw=Rotation.from_matrix(world[:3,:3]).as_quat().tolist(),position_error_m=pos,angle_error_rad=ang,self_clearance_m=clear,limiting_pair=pair,joint_target=out.x.tolist(),
       geometric_and_self_endpoint_passed=valid,scene_interarm_and_path_checked=False)
      if best is None or (valid and not best['geometric_and_self_endpoint_passed']) or ((valid==best['geometric_and_self_endpoint_passed']) and pos*4+ang<best['position_error_m']*4+best['angle_error_rad']):best=row
      if valid:break
     if best['geometric_and_self_endpoint_passed']:break
    rows.append(best);count+=best['geometric_and_self_endpoint_passed'];save(run/'mount-workspace-search.json',dict(scope='CPU robot design numerical endpoint/self-sphere screening; no trajectory or PhysX proof',rows=rows))
  print('MOUNT',bx,by,'endpoint+self passes',count,'of 4',flush=True)

if __name__=='__main__':main()
