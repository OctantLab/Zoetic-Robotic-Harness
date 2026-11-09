import copy,json,tempfile,unittest,hashlib
from pathlib import Path
from gripper_profile import build_profile,validate_profile
from run_access import initialize
ROOT=Path(__file__).resolve().parents[1]
class ProfileTests(unittest.TestCase):
 def fixture(self):
  robot=json.loads((ROOT/'robot.json').read_text())
  provenance={'robot_urdf_sha256':robot['source_sha256'],'queue_sha256':hashlib.sha256((ROOT/'robot_queue.py').read_bytes()).hexdigest(),'bench_sha256':'b'*64,'robot_asset_sha256':'c'*64,'physics_dt_s':1/120}
  row={'phase':'hold','measured_effort':[0]*8,'private_contact_force_n':[0,0],'velocity':[0]*8,'q':[0]*8}
  p,v=build_profile([{'scenario':'empty','repeat':0,'limit_n':2.,'rows':[row]*60,'regression':{'no_implicit_open':True}}],provenance)
  return p,robot['source_sha256']
 def test_export_contains_no_private_geometry_or_trajectory(self):
  p,sha=self.fixture();validate_profile(p,sha)
  text=json.dumps(p)
  for key in ('private_tool_transform','private_coupon_position','private_contact_force_n','drive_target','world_pose','seed','trajectory'):
   self.assertNotIn('"'+key+'"',text)
  self.assertIsNone(p['certified_contact_threshold_n'])
  self.assertFalse(p['coverage']['lift'])
 def test_rejects_extra_field_and_robot_mismatch(self):
  p,sha=self.fixture();p['measurements'][0]['object_pose']=[1,2,3]
  with self.assertRaises(ValueError):validate_profile(p,sha)
  p,sha=self.fixture()
  with self.assertRaises(ValueError):validate_profile(p,'d'*64)
 def test_profile_is_published_readonly_without_camera_calibration_claim(self):
  with tempfile.TemporaryDirectory() as tmp:
   tmp=Path(tmp);src=tmp/'frozen';src.mkdir();p,sha=self.fixture()
   f=src/'gripper_sensor_profile.json';f.write_text(json.dumps(p))
   (src/'approved.json').write_text(json.dumps({'sha256':hashlib.sha256(f.read_bytes()).hexdigest()}))
   dest=initialize(tmp/'run',ROOT/'task.json',ROOT/'robot.json',gripper_profile_dir=src)
   index=json.loads((dest/'calibration/index.json').read_text())
   self.assertEqual(index['status'],'unavailable')
   self.assertFalse(index['gripper_sensor_profile']['camera_extrinsics_provided'])
   self.assertEqual(json.loads((dest/'calibration/gripper_sensor_profile.json').read_text()),p)
   self.assertFalse(list((dest/'memory').iterdir()))
   f.write_text('{}')
   with self.assertRaises(ValueError):initialize(tmp/'other',ROOT/'task.json',ROOT/'robot.json',gripper_profile_dir=src)
