import unittest
import cli_gateway as g
class AdapterTests(unittest.TestCase):
 def test_images_preserve_order_and_task_history(self):
  b={'model':'gpt-6-astra','messages':[{'role':'system','content':'original instructions'},{'role':'user','content':[{'type':'text','text':'current observation'},{'type':'image_url','image_url':{'url':'data:image/png;base64,YQ=='}}]},{'role':'tool','tool_call_id':'call1','content':'approved result'}],'tools':[]}
  r=g.prepare(b,'new-run',{})
  self.assertEqual(len(r['job']['images']),1);self.assertIn('original instructions',r['job']['system']);self.assertIn('approved result',r['job']['prompt']);self.assertNotIn('base64',r['job']['prompt'])
 def test_terra_model_preserved(self):
  r=g.prepare({'model':'gpt-6.1-terra','messages':[{'role':'user','content':'new task'}]},'fresh',{})
  self.assertEqual(r['job']['model'],'gpt-6.1-terra')
 def test_wrong_model_rejected(self):
  with self.assertRaises(g.wire.InvalidRequest):g.prepare({'model':'other'},'run',{})
 def test_wrong_effort_rejected(self):
  with self.assertRaises(g.wire.InvalidRequest):g.prepare({'model':'gpt-6-astra','reasoning_effort':'low'},'run',{})
 def test_schema_contains_only_offered_tool_names(self):
  b={'model':'gpt-6-astra','messages':[{'role':'user','content':'x'}],'tools':[{'type':'function','function':{'name':'observe','parameters':{'type':'object'}}}]}
  r=g.prepare(b,'run',{});self.assertEqual(r['job']['output_schema']['properties']['tool_calls']['items']['properties']['name']['enum'],['observe'])
if __name__=='__main__':unittest.main()
