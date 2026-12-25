"""Process-local B601 registration. Upstream X5 assets and source stay unchanged."""
from pathlib import Path
import types,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent

def arm_effort_limits():
 """Per-joint source-design limits; not measured motor capability."""
 import xml.etree.ElementTree as ET
 root=ET.parse(HERE/'robot/robot.urdf').getroot()
 return {f'joint{i}':float(root.find(f"joint[@name='joint{i}']/limit").get('effort')) for i in range(1,7)}

def arm_drive_gains():
 # Simulation tuning, not a manufacturer servo calibration. The loaded
 # gravity-enabled bench exposed static shoulder/elbow error without effort
 # saturation. A second load posture still had ~15mm TCP bias at 2400/84.85.
 # Four times the original proportional gain, damping scaled by sqrt(4);
 # preserve the manufacturer's force caps and all other joint gains.
 return ({f'joint{i}':4800. if i in (2,3) else 1200. for i in range(1,7)},
         {f'joint{i}':120. if i in (2,3) else 60. for i in range(1,7)})

def _apply_convex_decomp_collision(col_prim, UsdPhysics, PhysxSchema):
 UsdPhysics.MeshCollisionAPI.Apply(col_prim).CreateApproximationAttr().Set('convexDecomposition')
 decomp=PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(col_prim)
 decomp.CreateShrinkWrapAttr().Set(True)
 decomp.CreateErrorPercentageAttr().Set(1.0)
 decomp.CreateMaxConvexHullsAttr().Set(64)
 decomp.CreateVoxelResolutionAttr().Set(200000)
 decomp.CreateMinThicknessAttr().Set(0.0002)
 PhysxSchema.PhysxCollisionAPI.Apply(col_prim).CreateRestOffsetAttr().Set(0.0)

def spawn_with_private_contact_reports(prim_path,cfg,**kwargs):
 # This source USD has rigid links nested below rigid links. IsaacLab's
 # generic helper stops traversing at the first rigid body, so it misses
 # descendants here. Add reporting APIs on every rigid body, configure
 # convexDecomposition on link2..link5 guide meshes, and filter link3/link5
 # pairs before PhysX initialization (without touching link2-link4 or link1-link3).
 import isaaclab.sim as su
 from pxr import Usd,UsdPhysics,PhysxSchema
 prim=su.spawn_from_usd(prim_path,cfg,**kwargs)
 target_links=('link2','link3','link4','link5')
 arm_rbs={}
 instance_parents=[]
 direct_col_meshes=[]
 for child in list(Usd.PrimRange(prim)):
  if child.HasAPI(UsdPhysics.RigidBodyAPI):
   PhysxSchema.PhysxRigidBodyAPI.Apply(child).CreateDisableGravityAttr().Set(False)
   report=PhysxSchema.PhysxContactReportAPI.Apply(child)
   report.CreateThresholdAttr().Set(0.)
   name=child.GetName()
   if name in ('link3','link5'):
    prefix=str(child.GetPath()).rsplit('/',1)[0]
    arm_rbs.setdefault(prefix,{})[name]=child
  path_str=str(child.GetPath())
  for link in target_links:
   if path_str.endswith(f'/Geometry/{link}/{link}'):
    instance_parents.append((link,child))
   elif path_str.endswith(f'/Geometry/{link}/{link}/{link}') and child.HasAPI(UsdPhysics.CollisionAPI):
    direct_col_meshes.append(child)
 configured=set()
 for link,parent in instance_parents:
  if parent.IsInstance():
   parent.SetInstanceable(False)
  suffix=f'/Geometry/{link}/{link}/{link}'
  for desc in Usd.PrimRange(parent):
   pstr=str(desc.GetPath())
   if pstr.endswith(suffix) and desc.HasAPI(UsdPhysics.CollisionAPI) and pstr not in configured:
    _apply_convex_decomp_collision(desc,UsdPhysics,PhysxSchema)
    configured.add(pstr)
 for col in direct_col_meshes:
  pstr=str(col.GetPath())
  if pstr not in configured:
   _apply_convex_decomp_collision(col,UsdPhysics,PhysxSchema)
   configured.add(pstr)
 for _,pair in sorted(arm_rbs.items()):
  if 'link3' in pair and 'link5' in pair:
   UsdPhysics.FilteredPairsAPI.Apply(pair['link3']).CreateFilteredPairsRel().AddTarget(pair['link5'].GetPath())
 return prim

def install(composed):
 from prepare_visual_physics_assets import prepare
 robot_asset,_=prepare()
 from camera_adapter import install as install_camera
 install_camera()
 from ik_planner import install as install_ik
 install_ik()
 from isaaclab.assets import ArticulationCfg
 from isaaclab.actuators import ImplicitActuatorCfg
 import isaaclab.sim as su
 from env.robot_manager import robot_manager as rm
 # Keep virtual sensor rigs at episode root: Hydra can compose a transformed
 # robot ancestor even when a nested sensor Xform declares a reset stack.
 if not getattr(rm.RobotManager._load_camera_cfg,'_b601_sensor_root',False):
  original_camera_cfg=rm.RobotManager._load_camera_cfg
  def load_camera_cfg(manager,config):
   result=original_camera_cfg(manager,config)
   if any(getattr(robot,'robot_name',None)=='b601_rs' for robot in manager.robot_list):
    from omegaconf import open_dict
    with open_dict(config):
     for arm in ('left','right'):
      config[f'cam_{arm}_wrist']['camera']['mount_link']=f'B601SensorMount_{arm}'
   return result
  load_camera_cfg._b601_sensor_root=True
  rm.RobotManager._load_camera_cfg=load_camera_cfg
 class B601:
  def __init__(self,cfg):
   self.robot_type='arm';self.robot_name='b601_rs';self.is_coupled=False
   self.default_root_pos=list(cfg.default_root_pos);self.default_root_rot=list(cfg.default_root_rot);self.entity_origin_pose=self.default_root_pos+self.default_root_rot
   self.grasp_perfect_direction=cfg.grasp_perfect_direction
   self.SceneCfg=None;self.static_camera_list=None;self.robot_file=str(HERE/'robot');self.urdf_path=str(HERE/'robot/robot.urdf');self.srdf_path='';self.curobo_yml_path=str(HERE/'robot/curobo.yml')
   self.ee_joint_name='joint6';self.ee_link_name='gripper_end';self.arm_joints_name=[f'joint{i}' for i in range(1,7)];self.gripper_joints_name=['joint_left','joint_right'];self.save_gripper_joints_name=self.arm_joints_name+self.gripper_joints_name
   self.gripper_move={'base':'joint_left','sign':1.,'mimic':['joint_right',1.,0.]};self.gripper_scale=[0.,.05];self.gripper_bias=0.;self.base_link='base_link';self.delta_matrix=np.eye(3);self.inv_delta_matrix=np.eye(3);self.global_trans_matrix=np.eye(3);self.ee_type='gripper';self.rotate_lim=[-3.14,3.14];self.grasp_camera_reference_axis=[1,0,0];self.mesh_dir=str(HERE/'robot')
   self.camera=[{'link':'B601SensorMount','name':'cam_wrist','type':'d435','mesh':'pinhole','pos':[0.,0.,0.],'ori':[1.,0.,0.,0.]}]
 def robot_config():
  stiffness,damping=arm_drive_gains()
  return ArticulationCfg(spawn=su.UsdFileCfg(usd_path=str(robot_asset),func=spawn_with_private_contact_reports,activate_contact_sensors=False,rigid_props=su.RigidBodyPropertiesCfg(disable_gravity=False,max_depenetration_velocity=5.),articulation_props=su.ArticulationRootPropertiesCfg(enabled_self_collisions=True,solver_position_iteration_count=32,solver_velocity_iteration_count=4,fix_root_link=True)),init_state=ArticulationCfg.InitialStateCfg(joint_pos={'joint1':0.,'joint2':-1.,'joint3':-1.2,'joint4':0.,'joint5':0.,'joint6':0.,'joint_left':.05,'joint_right':.05}),actuators={'arm':ImplicitActuatorCfg(joint_names_expr=['joint[1-6]'],effort_limit_sim=arm_effort_limits(),velocity_limit_sim=2.,stiffness=stiffness,damping=damping),'gripper':ImplicitActuatorCfg(joint_names_expr=['joint_left','joint_right'],effort_limit_sim=30.,velocity_limit_sim=.1,stiffness=2300.,damping=100.)})
 for prefix,attrs in [('robot_class',{'B601':B601}),('robot_config',{'get_robot_config':robot_config})]:
  name=f'env.robot_manager.{prefix}.b601_rs';m=types.ModuleType(name);m.__dict__.update(attrs);sys.modules[name]=m
 rm.ROBOT_CLASS_REGISTRY['b601_rs']={'module':'b601_rs','classes':('B601',)};rm.ROBOT_CONFIG_REGISTRY['b601_rs']='b601_rs'
 for robot in composed.robot.robots:robot.robot_name='b601_rs'
