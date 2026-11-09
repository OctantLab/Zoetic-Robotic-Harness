import copy
import unittest
from runner import validate_round_report

def report():
 return {'observations':[{'observation_id':'frame1','source':'wrist','finding':'Bottle neck visible'}],
         'judgment_summary':'Grasp not yet confirmed','uncertainties':['Occlusion'],
         'information_needed':['Second frame after trial lift'],'next_action':'Small trial lift',
         'verification_criteria':['Bottle separates from support and follows gripper'],'previous_result':None}

class RoundReportTests(unittest.TestCase):
 def test_valid_report(self):self.assertEqual(validate_round_report(report(),{'frame1'},True),report())
 def test_missing_fields_rejected(self):
  for key in report():
   r=report();del r[key]
   with self.subTest(key=key),self.assertRaises(ValueError):validate_round_report(r,{'frame1'},True)
 def test_unknown_evidence_rejected(self):
  with self.assertRaises(ValueError):validate_round_report(report(),{'frame2'},True)
 def test_prior_result_required_after_first_round(self):
  with self.assertRaises(ValueError):validate_round_report(report(),{'frame1'},False)
 def test_empty_criteria_rejected(self):
  r=report();r['verification_criteria']=[]
  with self.assertRaises(ValueError):validate_round_report(r,{'frame1'},True)
