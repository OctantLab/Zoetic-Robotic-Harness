"""Privileged camera-placement diagnostic; never exposed to a policy worker."""
import json,os,time
from pathlib import Path
import numpy as np
from isaac_adapter import start_simulation,configure_fixed_camera,IsaacSensorAdapter,JOINT_NAMES,atomic_json
from sensor_smoke import coordination,check_coordination
out=Path(os.environ['CAMERA_SURVEY_OUT']);out.mkdir(parents=True,exist_ok=False)
check_coordination();coordination('固定相机安装检查；旧抓取关节反馈姿态，仅相机诊断；'+str(out),'占用')
app=adapter=None
try:
 app,world,robot,stage,cameras=start_simulation(out,seed=int(os.environ.get('CAMERA_SURVEY_SEED','0')))
 from isaacsim.core.utils.types import ArticulationAction
 adapter=IsaacSensorAdapter(world,robot,stage,cameras,out/'sensor_packets')
 names=list(robot.dof_names);indices=[names.index(n) for n in JOINT_NAMES]
 home=robot.get_joint_positions().copy()
 old=Path(os.environ['ISAAC_DATA_ROOT'])/'outputs/b601-dual-seed-20261025T141630/seed-0/simulator/sensor_packets'
 poses={'home':home}
 for label,oid in [('approach','observation-00001034'),('lift_attempt','observation-00001157')]:
  data=json.loads((old/oid/'observation.json').read_text());q=home.copy();q[indices]=data['robot']['joint_positions'];q[indices[-2:]]=.025;poses[label]=q
 cfg=json.loads(Path(__file__).with_name('fixed_camera.json').read_text());rows=[]
 for x in [.46]:
  c=dict(cfg,position_m=[x,0,.455]);clear=configure_fixed_camera(stage,c)
  for label,q in poses.items():
   robot.set_joint_positions(q);robot.set_joint_velocities(np.zeros_like(q));robot.apply_action(ArticulationAction(joint_positions=q))
   for _ in range(15):world.step(render=True)
   path=adapter.capture();pkt=json.loads(path.read_text())
   from PIL import Image
   img=Image.open(path.parent/pkt['cameras']['fixed']['rgb']);name=f'x-{x:.2f}-{label}.png';img.save(out/name)
   rows.append({'x':x,'pose':label,'image':name,**clear})
 atomic_json(out/'survey.json',{'samples':rows,'configuration_is_privileged':True,'method':'Three installation candidates; previous robot self-feedback poses; RGB inspection; no policy access to scene poses.'})
 print('CAMERA_SURVEY_DONE',out,flush=True)
finally:
 if adapter:adapter.close()
 coordination('固定相机安装诊断已完成；'+str(out),'已释放')
 if app:app.close(wait_for_replicator=False)
os._exit(0)
