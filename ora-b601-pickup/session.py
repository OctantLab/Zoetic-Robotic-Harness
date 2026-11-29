from ora.environment.backends.robodojo.session import RobodojoSession
from ora.environment.backends.robodojo.common import write_json,file_hash
from bootstrap import build_environment
class B601Session(RobodojoSession):
 def __init__(self,config,output_root):super().__init__(config=config,output_root=output_root,environment_factory=build_environment)
 def public_feedback_contract(self):
  from motion_profile import public_contract
  return public_contract(self.config.get('b601_motion_profile','adaptive'))
 def _read_observation_sensors(self):
  from sensor_diagnostics import validate_depth_streams
  return validate_depth_streams(self)
 def _run_native_control(self,**kwargs):
  diagnostic=getattr(self,'drive_diagnostics',None)
  if diagnostic:
   diagnostic.context={'action_id':kwargs['action_id'],'segment':kwargs['segment']}
   diagnostic.last_context=diagnostic.context
  try:return super()._run_native_control(**kwargs)
  finally:
   if diagnostic:diagnostic.context=None
 def _persist_receipt(self,receipt,**kwargs):
  result=super()._persist_receipt(receipt,**kwargs)
  diagnostic=getattr(self,'drive_diagnostics',None)
  if diagnostic:
   try:diagnostic.receipt(result['receipt'])
   except Exception as exc:diagnostic.errors.append({'receipt_recording':repr(exc)})
  return result
 def _task_instruction(self):
  if self.config.get('task_goal')=='vial_lift_any_10cm':
   from vial_lift_task import MISSION
   return MISSION
  return super()._task_instruction()
 def observe(self,destination):
  from pathlib import Path
  import json
  from camera_adapter import check_observation
  payload,paths=super().observe(destination)
  checks=check_observation(payload,Path(destination)/payload['observation_id'])
  with (self.output_root/'camera-mount-gate.jsonl').open('a') as stream:
   stream.write(json.dumps({'observation_id':payload['observation_id'],'checks':checks})+'\n')
  if not all(row['passed'] for row in checks):
   raise RuntimeError('B601 wrist-camera mount failed; observation not published to model')
  return payload,paths
 def start(self):
  self.output_root.mkdir(parents=True,exist_ok=True)
  self.environment,self.app,self.source=self.environment_factory(self.config)
  self._reset_environment('reset-initialization-stack.txt')
  from camera_adapter import restore_declared_mounts
  restore_declared_mounts(self.environment,self.output_root)
  self.robots={r.arm_name.split('_')[0]:r for r in self.environment.robot_manager.robot_list if r.type=='target'}
  from render_geometry_gate import install as install_render_geometry_gate
  write_json(self.output_root/'robot-render-quality-contract.json',install_render_geometry_gate(self))
  assert set(self.robots)=={'left','right'}
  for robot,art in zip(self.environment.robot_manager.robot_list,self.environment.robot_manager.robot_key):
   assert robot.robot_name=='b601_rs' and robot.ee_link_name=='gripper_end'
   assert set(robot.arm_joints_name+robot.gripper_joints_name)<=set(art.joint_names)
   assert 'gripper_end' in art.body_names and art.is_fixed_base
  self._bind_reset_state();self.robot_geometry_verification=None
  from camera_adapter import CONSTRUCTION_CHECKS
  write_json(self.output_root/'camera-construction-checks.json',CONSTRUCTION_CHECKS)
  if not CONSTRUCTION_CHECKS or not all(v['unchanged'] for v in CONSTRUCTION_CHECKS):
   raise RuntimeError('B601 camera construction check missing or failed')
  from kinematics_adapter import bind_collision_screens
  write_json(self.output_root/'robot-collision-binding.json',bind_collision_screens(self))
  from ora.environment.backends.robodojo.reachability import fk_link6
  from ora.environment.backends.robodojo.common import pose_error
  checks={}
  for arm,state in self._proprioception()['end_effectors'].items():
   fk=fk_link6(self,arm,state['arm_joint_qpos']);position,rotation=pose_error(state['pose_xyz_xyzw'],fk)
   checks[arm]={'position_error_m':position,'orientation_error_rad':rotation,'passed':position<.002 and rotation<.02,'controlled_link':'gripper_end'}
  write_json(self.output_root/'robot-fk-qualification.json',checks)
  assert all(v['passed'] for v in checks.values()),'B601 URDF/loaded USD FK mismatch'
  # FK alone cannot detect a permanently infeasible collision model. A fresh
  # exact-pose and nearby-pose IK gate must pass before any task LLM is called.
  from ora.environment.backends.robodojo.ik import solve_ik
  admission=[]
  for arm,measured in self._proprioception()['end_effectors'].items():
   for dz in (0.,.02):
    target=list(measured['pose_xyz_xyzw']);target[2]+=dz
    result=solve_ik(self,arm,target)
    admission.append({'arm':arm,'vertical_delta_m':dz,'passed':result['ik_status']=='Success',
                      'ik_selection':result['ik_selection']})
  write_json(self.output_root/'robot-ik-qualification.json',admission)
  assert all(row['passed'] for row in admission),'B601 startup IK/collision admission failed; task model not started'

  if self.source.get('scene_additions'):
   from production_vials import warm_up_rendering
   warm_up_rendering(self.environment,self.output_root)
   import carb
   from glass_render_quality import verify
   self.source['glass_refraction_quality']['after_scene_warmup']=verify(carb.settings.get_settings())

  self.source['robot_swap']={'robot':'B601-RS','layout':0,
   'original_scene_and_evaluator':not bool(self.source.get('scene_additions')),
   'original_evaluator':not bool(self.source.get('task_override')),'original_table_clutter_retained':True,
   'official_benchmark':False,'reason':'robot embodiment replaced; scene additions recorded separately'}
  self.source['b601_controller_profile']=self.public_feedback_contract()
  from pathlib import Path
  from prepare_visual_physics_assets import ROBOT,VIAL
  self.source['b601_asset_repair']={
   'robot':{'path':str(ROBOT),'sha256':file_hash(ROBOT)},
   'vial':{'path':str(VIAL),'sha256':file_hash(VIAL) if Path(VIAL).is_file() else None,'present':Path(VIAL).is_file()},
   'robot_solver_iterations':[32,4],'vial_solver_iterations':[32,8],
   'render_geometry_gate':True,'no_environment_truth_in_policy':True}
  write_json(self.output_root/'source-manifest.json',self.source);self.source_hash=file_hash(self.output_root/'source-manifest.json');self.started=True
  if self.config.get('b601_motion_profile','adaptive')=='adaptive':
   from motion_profile import bind
   bind(self)
  from drive_diagnostics import DriveDiagnostics
  self.drive_diagnostics=DriveDiagnostics(self)
  from robot_adapter import arm_effort_limits
  expected=arm_effort_limits()
  for arm,readback in self.drive_diagnostics.config.items():
   assert readback['gravity_disabled_config'] is False,'B601 gravity must remain enabled'
   assert all(v is False for v in readback['gravity_disabled_by_body'].values()),'B601 rigid body gravity readback not enabled'
   assert readback['effort_limit'] is not None,'Missing runtime force-limit readback'
   assert all(abs(readback['effort_limit'][readback['joint_names'].index(n)]-v)<1e-5 for n,v in expected.items()),'Runtime arm torque limits differ from source design'
  self._start_execution_capture()
  return {'task_instruction':self._task_instruction()}
