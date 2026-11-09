import hashlib,json,tempfile,unittest
from pathlib import Path
from run_comparison_campaign import verified_delivery,FOLDER,verify_frozen
class CampaignTests(unittest.TestCase):
 def test_stage_gate_requires_metadata_and_checksum(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'delivery').mkdir();m=p/'delivery/manifest.json'
   m.write_text(json.dumps({'uploads':[{'name':'report.txt','sha256':'abc','bytes':12}]}))
   self.assertFalse(verified_delivery(p))
   receipt={'status':'verified','folder_id':FOLDER,'manifest_sha256':hashlib.sha256(m.read_bytes()).hexdigest(),'files':[{'id':'drive-id','name':'report.txt','sha256':'abc','bytes':12,'parents':[FOLDER],'metadata_readback_verified':True,'checksum_verified':True}]}
   r=p/'delivery_verified.json';r.write_text(json.dumps(receipt));self.assertTrue(verified_delivery(p))
   receipt['files'][0]['checksum_verified']=False;r.write_text(json.dumps(receipt))
   with self.assertRaisesRegex(ValueError,'checksum'):verified_delivery(p)
 def test_mutated_manifest_cannot_unlock_next_model(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'delivery').mkdir();(p/'delivery/manifest.json').write_text('{}')
   (p/'delivery_verified.json').write_text(json.dumps({'status':'verified','folder_id':FOLDER,'manifest_sha256':'wrong'}))
   with self.assertRaises(ValueError):verified_delivery(p)
 def test_source_freeze_blocks_cross_group_changes(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'program.py';p.write_text('same')
   c={'source_fingerprints':{str(p):hashlib.sha256(p.read_bytes()).hexdigest()}}
   verify_frozen(c);p.write_text('changed')
   with self.assertRaisesRegex(ValueError,'source changed'):verify_frozen(c)
