import copy,hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from run_access import initialize
from capability_preflight import verify_attestation
from native_codex import validate_generate,NativeError
S=Path(__file__).resolve().parents[1]
class DeviceInformationTests(unittest.TestCase):
 def test_same_frozen_device_bundle_but_empty_independent_memory(self):
  with tempfile.TemporaryDirectory() as d:
   roots=[initialize(Path(d)/str(i),S/'task.json',S/'robot.json') for i in range(2)]
   self.assertEqual((roots[0]/'calibration/device_information.json').read_bytes(),(roots[1]/'calibration/device_information.json').read_bytes())
   doc=json.loads((roots[0]/'calibration/device_information.json').read_text())
   self.assertFalse(doc['environment_geometry_included'])
   for id in ['tcp','gap_mapping','fixed_extrinsics','wrist_extrinsics']:
    row=next(x for x in doc['items'] if x['id']==id)
    self.assertEqual(row['status'],'unavailable');self.assertIsNone(row['value'])
   (roots[0]/'memory/prior.txt').write_text('not shared')
   self.assertEqual(list((roots[1]/'memory').iterdir()),[])
   self.assertEqual(len(doc['robot_link_design']),10)
   self.assertFalse(list(roots[0].rglob('*.usda')))
 def test_attestation_must_match_actual_model(self):
  with tempfile.TemporaryDirectory() as d,patch('capability_preflight.fingerprint',return_value={'x':'same'}):
   p=Path(d)/'a.json';p.write_text(json.dumps({'passed':True,'fingerprint':{'x':'same'},'model':'gpt-6-astra','effort':'high'}))
   verify_attestation(p,'gpt-6-astra')
   with self.assertRaisesRegex(RuntimeError,'model/effort mismatch'):verify_attestation(p,'gpt-6.1-terra')
 def test_terra_is_explicit_no_fallback(self):
  r={'model':'gpt-6.1-terra','reasoning_effort':'high','system':'test','prompt':'test','images':[],'episode_id':'test','context':None}
  validate_generate(r)
  r['model']='gpt-6.1-terra-typo'
  with self.assertRaises(NativeError):validate_generate(r)
