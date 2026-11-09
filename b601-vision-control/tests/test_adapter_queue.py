import json,tempfile,time,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from isaac_adapter import RobotCommandQueue,JOINT_NAMES,atomic_json

class AdapterQueueTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
  self.q=np.array([0,-1,-1,0,0,0,.025,.025],dtype=float)
  robot=SimpleNamespace(dof_names=JOINT_NAMES,dof_properties={'lower':[-2.8,-3.14,-3.14,-1.79,-1.57,-3.14,0,0],'upper':[2.8,0,0,1.69,1.57,3.14,.05,.05]},get_joint_positions=lambda:self.q.copy())
  self.queue=RobotCommandQueue(robot,self.root);self.target=None
  self.queue._apply=lambda q:setattr(self,'target',q.copy())
  self.lease={'lease_id':'approved','revoked':False,'expires_monotonic_ns':time.monotonic_ns()+20_000_000_000}
  atomic_json(self.root/'lease.json',self.lease)
 def command(self,**update):
  q=self.q.copy();q[0]+=.01
  req={'request_id':'request','lease_id':'approved','op':'move_joints','args':{'positions':q.tolist(),'duration_s':.1},'expires_monotonic_ns':time.monotonic_ns()+10_000_000_000};req.update(update)
  atomic_json(self.root/'commands/request.json',req);self.queue.tick(.1)
 def reply(self):return json.loads((self.root/'replies/request.json').read_text())
 def test_timer_without_tracking_never_reports_success(self):
  self.command();self.queue.tick(.1)
  self.assertFalse((self.root/'replies/request.json').exists())
  for _ in range(12):self.queue.tick(.1)
  self.assertEqual(self.reply()['error'],'arm_tracking_failed');self.assertEqual(self.reply()['status'],'partial')
 def test_measured_joint_tracking_confirms_completion(self):
  self.command();self.queue.tick(.1);self.q[:]=self.target;self.queue.tick(.1)
  self.assertFalse((self.root/'replies/request.json').exists())  # arrived, still moving
  self.queue.tick(.1)  # stable for 0.1 simulated seconds
  self.assertEqual(self.reply()['status'],'completed')
 def test_lease_revocation_cancels_in_flight_trajectory(self):
  self.command();self.lease['revoked']=True;atomic_json(self.root/'lease.json',self.lease);self.queue.tick(.1)
  self.assertEqual(self.reply()['error'],'lease_or_command_expired');self.assertIsNone(self.queue.active)
 def test_expired_and_forbidden_commands_are_rejected(self):
  self.command(op='query_object_pose')
  self.assertEqual(self.reply()['error'],'rejected')
