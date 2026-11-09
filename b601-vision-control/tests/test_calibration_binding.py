import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from calibration_binding import bind_calibration,validate_bound_calibration
from calibrate_rgbd import fit_calibration
import test_calibration as fixtures

class BindingTests(unittest.TestCase):
 def test_camera_change_or_file_change_invalidates_binding(self):
  spec,obs,robot,_=fixtures.CalibrationTests().samples('fixed')
  doc,_=fit_calibration(spec,obs,robot)
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);(root/'robot.json').write_text(json.dumps(robot))
   record=root/'record.json';fp={'fixed_configuration':'a'*64}
   record.write_text(json.dumps({'schema_version':1,'mount_fingerprint':fp}))
   path=root/'calibration.json';path.write_text(json.dumps(doc))
   with patch('calibration_binding.mount_fingerprint',return_value=fp):
    bind_calibration(path,record,root)
    self.assertIn('fixed',validate_bound_calibration(path,root).cameras)
    changed=copy.deepcopy(doc);changed['cameras']['fixed']['version']='different'
    path.write_text(json.dumps(changed))
    with self.assertRaises(ValueError):validate_bound_calibration(path,root)
    path.write_text(json.dumps(doc))
   with patch('calibration_binding.mount_fingerprint',return_value={'fixed_configuration':'b'*64}):
    with self.assertRaises(ValueError):validate_bound_calibration(path,root)
 def test_no_binding_is_not_silently_accepted(self):
  with tempfile.TemporaryDirectory() as tmp:
   path=Path(tmp)/'calibration.json';path.write_text('{}')
   with self.assertRaises(FileNotFoundError):validate_bound_calibration(path)
