import json,tempfile,unittest
from pathlib import Path
import numpy as np
from robot_tools import forward_kinematics,inverse_kinematics,read_history_index,summarize_json
from robot_feedback import tracking,gripper_diagnostics

ROBOT=json.loads((Path(__file__).resolve().parents[1]/'robot.json').read_text())

class RobotToolsTests(unittest.TestCase):
 def setUp(self):self.q=np.array([0.,-1.3,-1.2,0.,0.,0.,.02,.02])
 def test_ik_reachable_local_motion_preserves_orientation(self):
  t=np.asarray(forward_kinematics(self.q,robot=ROBOT));xyz=t[:3,3]+[.001,0,.003]
  result=inverse_kinematics(xyz,self.q,robot=ROBOT)
  self.assertEqual(result['status'],'solution');self.assertLess(result['position_error_m'],.002)
  self.assertFalse(result['collision_checked']);self.assertEqual(len(result['positions']),6)
 def test_ik_unreachable_does_not_claim_a_solution(self):
  result=inverse_kinematics([5,5,5],self.q,robot=ROBOT)
  self.assertEqual(result['status'],'unreachable_within_bounds')
 def test_invalid_rotation_and_joint_feedback_rejected(self):
  with self.assertRaises(ValueError):inverse_kinematics([0,0,0],self.q,target_rotation=np.zeros((3,3)),robot=ROBOT)
  with self.assertRaises(ValueError):forward_kinematics([0]*6,robot=ROBOT)
 def test_tracking_checks_tool_and_joint_errors(self):
  a=self.q.copy();a[1]+=.006
  result=tracking(ROBOT,a,self.q)
  self.assertEqual(result['criterion'],'robot_fk_tool_and_joint_tolerances')
  self.assertIsNotNone(result['tool_position_error_m'])
  self.assertFalse(tracking(None,a,self.q)['within_tolerance'])
  a[0]+=.1;self.assertFalse(tracking(ROBOT,a,self.q)['within_tolerance'])
 def test_gripper_reports_asymmetry_without_certifying_grasp(self):
  result=gripper_diagnostics([0]*6+[.036,.0004],[0]*8,[0]*6+[2.,0.])
  self.assertEqual(result['hint'],'unilateral_force_candidate')
  self.assertAlmostEqual(result['position_asymmetry_m'],.0356)
  self.assertFalse(result['grasp_verified'])
  missing=gripper_diagnostics(self.q,None,None)
  self.assertIsNone(missing['measured_joint_forces_n']);self.assertEqual(missing['hint'],'unavailable')
 def test_history_is_an_array(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'index.json';p.write_text('[{"turn":1,"report_path":"/history/round-001.json"}]')
   self.assertEqual(read_history_index(p)[0]['turn'],1)
   self.assertEqual(summarize_json(p)['type'],'list')
