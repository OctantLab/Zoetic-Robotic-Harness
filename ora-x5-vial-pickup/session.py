"""Original ORA X5 embodiment, observation and execution; added-vial task only."""
from ora.environment.backends.robodojo.session import RobodojoSession
from ora.environment.backends.robodojo.common import write_json
from bootstrap import build_environment
from vial_lift_task import MISSION
class X5VialSession(RobodojoSession):
 def __init__(self,config,output_root):
  super().__init__(config=config,output_root=output_root,environment_factory=build_environment)
 def _task_instruction(self):return MISSION
 def start(self):
  result=super().start()
  facts={arm:{'robot_name':r.robot_name,'ee_link':r.ee_link_name,'arm_joints':list(r.arm_joints_name)} for arm,r in self.robots.items()}
  assert all(v['ee_link']=='link6' for v in facts.values()),facts
  assert all('b601' not in v['robot_name'].lower() for v in facts.values()),facts
  write_json(self.output_root/'original-x5-embodiment-check.json',{'passed':True,'robots':facts,'robot_swap_adapter_loaded':False})
  from production_vials import warm_up_rendering
  warm_up_rendering(self.environment,self.output_root)
  return result
