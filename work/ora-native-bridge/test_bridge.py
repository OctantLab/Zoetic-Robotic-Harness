import unittest
from codex_bridge import convert,to_chat,InvalidRequest
class BridgeTests(unittest.TestCase):
 def body(self): return {'model':'gpt-6-astra','messages':[{'role':'user','content':'hello'}],'reasoning_effort':'high'}
 def test_only_supplied_data(self):
  r=convert(self.body(),'seed-a',{});self.assertEqual(r['tools'],[]);self.assertFalse(r['store']);self.assertNotIn('previous_response_id',r)
 def test_remote_image_refused(self):
  b=self.body();b['messages'][0]['content']=[{'type':'image_url','image_url':{'url':'file:///scene.usd'}}]
  with self.assertRaises(InvalidRequest):convert(b,'a',{})
 def test_tools_and_result_roundtrip(self):
  b=self.body();b['tools']=[{'type':'function','function':{'name':'observe','parameters':{'type':'object'}}}]
  r=convert(b,'a',{});self.assertEqual(r['tools'][0]['name'],'observe')
  b['messages'] += [{'role':'assistant','content':None,'tool_calls':[{'id':'c1','type':'function','function':{'name':'observe','arguments':'{}'}}]},{'role':'tool','tool_call_id':'c1','content':'result'}]
  r=convert(b,'a',{});self.assertEqual(r['input'][-1]['call_id'],'c1')
 def test_opaque_continuation_run_isolation(self):
  state={};r=to_chat({'id':'r','status':'completed','output':[{'type':'reasoning','encrypted_content':'fake'}]},'a',state)
  b=self.body();b['messages']=[r['choices'][0]['message']];convert(b,'a',state)
  with self.assertRaises(InvalidRequest):convert(b,'b',state)
 def test_missing_usage_unknown(self):
  r=to_chat({'id':'r','status':'completed','output':[]},'a',{});self.assertIsNone(r['usage'])
 def test_never_accept_incomplete(self):
  with self.assertRaises(RuntimeError):to_chat({'id':'r','status':'incomplete'},'a',{})
 def test_unsupported_tool_no_fallback(self):
  b=self.body();b['tools']=[{'type':'web_search'}]
  with self.assertRaises(InvalidRequest):convert(b,'a',{})
 def test_output_budget_and_effort_forwarded(self):
  b=self.body();b['max_completion_tokens']=123;r=convert(b,'a',{});self.assertEqual(r['max_output_tokens'],123);self.assertEqual(r['reasoning']['effort'],'high')
 def test_forced_function_without_namespace(self):
  b=self.body();b['tools']=[{'type':'function','function':{'name':'observe','parameters':{'type':'object'}}}]
  b['tool_choice']={'type':'function','function':{'name':'observe'}}
  self.assertEqual(convert(b,'a',{})['tool_choice'],{'type':'function','name':'observe'})
 def test_unknown_request_field_refused(self):
  b=self.body();b['previous_response_id']='other-run'
  with self.assertRaises(InvalidRequest):convert(b,'a',{})
if __name__=='__main__':unittest.main()

