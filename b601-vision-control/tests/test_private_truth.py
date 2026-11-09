"""Offline private evaluator regressions, using explicitly synthetic contacts."""
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from private_truth import analyze

class PrivateEvaluator(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)

    def make_log(self,separations):
        previous='0'*64
        with gzip.open(self.root/'states-and-contacts.jsonl.gz','wt') as f:
            for step,sep in enumerate(separations,1):
                contacts=[] if sep=='absent' else [{'collider0':'/a','collider1':'/b','contacts':[
                    {'separation_m':sep,'position':[0,0,0],'normal':[0,0,1],'impulse':[0,0,.01]}]}]
                event={'kind':'physics_step','step':step,'simulation_s':step/120,'physics_dt_s':1/120,
                    'action_id':'test','last_observation_id':'obs','transforms':[[0,0,0,0,0,0,1]],
                    'velocities':[[0]*6],'contacts':contacts}
                payload=json.dumps(event,allow_nan=False,separators=(',',':'))
                digest=hashlib.sha256((previous+payload).encode()).hexdigest()
                f.write(json.dumps({'previous':previous,'sha256':digest,'payload':event})+'\n');previous=digest
        for name,value in {'body-index.json':{'paths':['/a']},'collector-result.json':{'steps':len(separations),'complete':True},
            'recording-result.json':{'final_sha256':previous,'events':len(separations),'complete':True}}.items():
            (self.root/name).write_text(json.dumps(value))

    def test_penetration_episodes_do_not_count_duplicate_points_as_duration(self):
        self.make_log([-.01,-.002,0.,-.003]);r=analyze(self.root)
        p=r['physical_penetration_pairs'][0]
        self.assertEqual(p['penetrating_step_count'],3);self.assertEqual(len(p['episodes']),2)
        self.assertAlmostEqual(p['max_penetration_m'],.01)
        self.assertAlmostEqual(p['episodes'][0]['sampled_duration_s'],2/120)

    def test_missing_or_positive_separation_not_claimed_as_penetration(self):
        self.make_log([None,.001,-.0001,'absent']);r=analyze(self.root)
        self.assertEqual(r['physical_penetration_pairs'],[]);self.assertEqual(r['missing_separation_samples'],1)
        self.assertEqual(r['visual_intersection_status'],'not_evaluated')
        self.assertTrue(r['limitations'])

    def test_corrupted_contact_record_is_rejected(self):
        self.make_log([-.01])
        path=self.root/'states-and-contacts.jsonl.gz'
        with gzip.open(path,'rt') as f:record=json.loads(f.read())
        record['payload']['contacts'][0]['contacts'][0]['separation_m']=0.
        with gzip.open(path,'wt') as f:f.write(json.dumps(record)+'\n')
        with self.assertRaisesRegex(ValueError,'hash chain'):analyze(self.root)

    def test_truncated_log_is_never_complete_proof(self):
        self.make_log([-.01,-.02])
        path=self.root/'states-and-contacts.jsonl.gz'
        with gzip.open(path,'rt') as f:lines=f.readlines()
        with gzip.open(path,'wt') as f:f.write(lines[0])
        self.assertFalse(analyze(self.root)['hash_chain_valid'])
