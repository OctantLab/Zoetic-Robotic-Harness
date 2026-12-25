"""Transport qualification with synthetic inputs only; no account/model calls."""
import concurrent.futures, json, tempfile, threading, unittest, urllib.request, urllib.error
from pathlib import Path
from unittest.mock import patch
from codex_bridge import Bridge

class HTTPBridgeTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.audit=Path(self.tmp.name)
  self.server=Bridge(('127.0.0.1',0),'test-key',self.audit)
  self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
 def tearDown(self):
  self.server.shutdown();self.server.server_close();self.thread.join();self.tmp.cleanup()
 def send(self,session='a',key='test-key'):
  req=urllib.request.Request(f'http://127.0.0.1:{self.server.server_port}/v1/chat/completions',data=json.dumps({'model':'gpt-6-astra','messages':[{'role':'user','content':'fixture'}]}).encode(),headers={'Authorization':'Bearer '+key,'X-Session-ID':session,'Content-Type':'application/json'})
  try:
   with urllib.request.urlopen(req,timeout=5) as r:return r.status,json.load(r)
  except urllib.error.HTTPError as e:return e.code,json.load(e)
 def result(self,*args):return {'id':'fixture','status':'completed','output':[]}
 def test_auth_rejected_before_egress(self):
  with patch('codex_bridge.upstream',side_effect=self.result) as call:
   self.assertEqual(self.send(key='wrong')[0],401);call.assert_not_called()
 def test_request_evidence_exists_before_egress(self):
  def probe(body):
   self.assertEqual(len(list(self.audit.rglob('request.json'))),1)
   self.assertEqual(len(list(self.audit.rglob('responses-request.json'))),1)
   return self.result()
  with patch('codex_bridge.upstream',side_effect=probe):self.assertEqual(self.send()[0],200)
 def test_audit_write_failure_blocks_egress(self):
  with patch('codex_bridge.dump',side_effect=OSError('fixture disk failure')),patch('codex_bridge.upstream') as call:
   self.assertEqual(self.send()[0],502);call.assert_not_called()
 def test_two_runs_do_not_serialize_model_wait(self):
  barrier=threading.Barrier(2)
  def probe(body):barrier.wait(timeout=3);return self.result()
  with patch('codex_bridge.upstream',side_effect=probe),concurrent.futures.ThreadPoolExecutor(2) as pool:
   a=pool.submit(self.send,'run-a');b=pool.submit(self.send,'run-b')
   self.assertEqual(a.result()[0],200);self.assertEqual(b.result()[0],200)
  self.assertEqual(len(list(self.audit.rglob('timing-usage.json'))),2)
if __name__=='__main__':unittest.main()
