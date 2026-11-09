import io,json,os
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
from runner import Episode,SYSTEM
from providers import OpenAICompatibleProvider,ProviderConfig
from observations import model_views

ROOT=Path(__file__).resolve().parents[1]
class RunnerTests(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
  self.root=Path(self.temp.name);self.sensors=self.root/'sensors';self.sensors.mkdir()
  for name in ('fixed','wrist'):
   Image.fromarray(np.full((16,16,3),100,dtype=np.uint8)).save(self.sensors/(name+'.png'))
   np.save(self.sensors/(name+'.npy'),np.full((16,16),.4,dtype=np.float32))
  self.packet={'observation_id':'frame1','timestamp_ns':100,'cameras':{name:{'rgb':name+'.png','depth':name+'.npy','intrinsics':{'fx':30,'fy':30,'cx':4,'cy':4,'width':16,'height':16},'depth_unit':'m','timestamp_ns':100} for name in ('fixed','wrist')},'robot':{'joint_positions':[0,-1,-1,0,0,0,.02,.02],'joint_velocities':[0]*8,'measured_efforts':None,'effort_units':['Nm']*6+['N']*2,'gripper_opening_m':.04,'timestamp_ns':100},'calibration':{'status':'unavailable'}}
  (self.sensors/'latest.json').write_text(json.dumps(self.packet))
  self.episode=Episode(self.sensors,self.root/'out',json.loads((ROOT/'task.json').read_text()),json.loads((ROOT/'robot.json').read_text()))
  self.addCleanup(self.episode.close)
 def test_real_sensor_video_audit_checklist(self):
  status=self.episode.inspect();self.assertFalse(status['model_called']);self.assertFalse(status['motion_requested'])
  self.assertEqual(len(self.episode.capture()['files']),4)
  self.assertEqual(self.episode.home_joint_positions,self.packet['robot']['joint_positions'])
  self.assertGreater(self.episode.audit.verify()['events'],4)
  self.assertFalse(self.episode.tracker.report()['task_complete'])
 def test_frame_delivered_is_frame_registered(self):
  self.episode.broker.begin(5)
  original_read=self.episode.sensors.read
  count=[0]
  def read_once():
   count[0]+=1
   if count[0]>1: raise AssertionError('must not reread latest after RPC')
   return original_read()
  self.episode.sensors.read=read_once
  result=self.episode.handle('observe',{})
  self.assertIn(result['packet']['observation_id'],self.episode.tracker.observations)
 def test_geometry_capabilities_and_audited_context(self):
  self.episode.capture()
  result=self.episode.handle('geometry_query',{'camera':'fixed','points':[[4,4]],'observation_id':'frame1'})
  self.assertIsNone(result['points'][0]['base_xyz_m'])
  summary=self.episode.broker.geometry.summary()
  self.assertEqual(summary['calibrated_cameras'],[])
  self.assertEqual(summary['recent_measurements'][0]['observation_id'],'frame1')
  self.assertIn('geometry_query',SYSTEM);self.assertIn('placement_query',SYSTEM)
  self.assertFalse(self.episode.tracker.report()['task_complete'])
 def test_no_fake_success_or_unconfirmed_shake(self):
  self.episode.capture()
  result=self.episode.decide({'kind':'finish'},{})
  self.assertFalse(result['task_complete'])
  with self.assertRaises(ValueError):
   self.episode.decide({'kind':'program','phase':'shake','code':'print(1)'},{})
  self.assertEqual(self.episode.tracker.report()['hard_gates']['no_unconfirmed_grasp_progression']['status'],'fail')
 def test_large_program_output_is_preserved_separately_from_preview(self):
  from executor import ExecutionResult
  from unittest.mock import Mock
  full='start'+('x'*1000000)+'end'
  self.episode.executor=Mock()
  self.episode.executor.run.return_value=ExecutionResult('completed',0,full,'',[],1.)
  result=self.episode.decide({'kind':'program','phase':'observe','code':'print(1)'},{})
  self.assertLess(len(result['stdout']),17000)
  self.assertTrue(result['stdout'].startswith('start'));self.assertTrue(result['stdout'].endswith('end'))
  saved=list((self.episode.output/'program-logs').glob('*-stdout.txt'))
  self.assertEqual(len(saved),1);self.assertEqual(saved[0].read_text(),full)
 def test_program_end_returns_async_command_terminal_status(self):
  from executor import ExecutionResult
  from unittest.mock import Mock
  from types import SimpleNamespace
  requests={}
  terminal={'request_id':'own-command','status':'cancelled','terminal':True,'executed':True,
            'elapsed_sim_s':.1,'error':'cancelled','joint_positions':[0]*8,'joint_error':None,
            'arm_status':'pending','gripper_status':'position','lease_valid':False}
  actuator=SimpleNamespace(requests=requests,begin=lambda _: 'lease',
      stop=lambda:{'status':'revoked','terminal_confirmed':True},status=lambda request_id:terminal)
  self.episode.broker.actuator=actuator
  def execute(*args,**kwargs):
   requests['own-command']='signature'
   return ExecutionResult('completed',0,'','',[],.1)
  self.episode.executor=Mock();self.episode.executor.run.side_effect=execute
  result=self.episode.decide({'kind':'program','phase':'observe','code':'pass'},{})
  self.assertEqual(result['action_results'][-1]['status'],'cancelled')
  self.assertTrue(result['program_finalization']['terminal_confirmed'])
 @unittest.skipUnless(os.environ.get('B601_TEST_SANDBOX')=='1','host sandbox integration opt-in')
 def test_mock_model_to_isolated_program_to_sensor_to_audit(self):
  value=self.episode.capture();images,grids=model_views(value)
  output={'kind':'program','phase':'observe','code':'from sdk import observe,depth_roi,geometry_query,mark_point,placement_query\np=observe()["packet"]\nprint(p["observation_id"])\nprint(depth_roi("fixed",[0,0,8,8])["median"])\ng=geometry_query("fixed",points=[[4,4]],observation_id=p["observation_id"])\nassert g["points"][0]["base_xyz_m"] is None\nassert abs(g["points"][0]["camera_xyz_m"][2]-.4)<1e-6\nassert mark_point("fixed",[4,4],"A")["name"]=="A"\nprint(placement_query("fixed",[0,0,16,16],[[0,0,16,16]],.01)["status"])'}
  response=json.dumps({'choices':[{'message':{'content':json.dumps(output)},'finish_reason':'stop'}]}).encode()
  provider=OpenAICompatibleProvider(ProviderConfig('openai_compatible','offline-test','https://invalid.example','UNUSED',True,'mock transport only'),self.episode.audit,lambda body:response)
  result=provider.generate(SYSTEM,'observe only',images=images,context={'packet':value['packet'],'depth':grids},episode_id=self.episode.id)
  done=self.episode.decide(result.output,value['files'])
  self.assertEqual(done['status'],'completed');self.assertIn('frame1',done['stdout']);self.assertIn('0.400000',done['stdout'])
  events=[json.loads(x)['kind'] for x in self.episode.audit.events.read_text().splitlines()]
  self.assertIn('egress_intent',events);self.assertIn('tool_response',events);self.assertIn('program_execution',events)
  self.assertTrue(self.episode.broker.revoked)

 def test_budget_waits_for_model_then_records_without_executing(self):
  from unittest.mock import patch
  from native_codex import NativeCodexClient
  from providers import ModelResult
  self.episode.provider=NativeCodexClient()
  def generate(*args,**kwargs):
   (self.episode.output/'stop_after_call.json').write_text('{}')
   return ModelResult('codex','gpt-6-astra',{'kind':'observation'},'{}',b'{}',{'usage':{'requests':[]}})
  original_file=Path.is_file; original_exists=Path.exists
  def is_file(path): return True if str(path)=='/config/provider.json' else original_file(path)
  def exists(path): return False if str(path)=='/home' else original_exists(path)
  with patch.object(Path,'is_file',is_file),patch.object(Path,'exists',exists),patch.object(self.episode.provider,'generate',side_effect=generate) as model,patch.object(self.episode,'decide') as decide:
   self.episode.run(40)
  model.assert_called_once();decide.assert_not_called()
  status=json.loads((self.episode.output/'run_status.json').read_text())
  self.assertEqual(status['state'],'time_budget')
  self.assertTrue(status['completed_call_recorded'])
  events=[json.loads(x)['kind'] for x in self.episode.audit.events.read_text().splitlines()]
  self.assertIn('model_result',events)
 def test_round_report_is_saved_before_action_and_after_feedback(self):
  from unittest.mock import patch
  from native_codex import NativeCodexClient
  from providers import ModelResult
  from test_round_reports import report
  self.episode.provider=NativeCodexClient()
  decision={'kind':'observe','round_report':report()}
  result=ModelResult('codex','gpt-6-astra',decision,'{}',b'{}',{})
  original_file=Path.is_file;original_exists=Path.exists
  def is_file(p):return True if str(p)=='/config/provider.json' else original_file(p)
  def exists(p):return False if str(p)=='/home' else original_exists(p)
  def execute(d,files):
   stored=json.loads((self.episode.output/'round_reports/round-001.json').read_text())
   self.assertEqual(stored['status'],'before_execution')
   self.assertNotIn('round_report',d)
   return {'status':'observation_refreshed'}
  with patch.object(Path,'is_file',is_file),patch.object(Path,'exists',exists),patch.object(self.episode.provider,'generate',return_value=result),patch.object(self.episode,'decide',side_effect=execute) as action:
   self.episode.run(1)
  action.assert_called_once()
  stored=json.loads((self.episode.output/'round_reports/round-001.json').read_text())
  self.assertTrue(stored['report_valid']);self.assertEqual(stored['execution_feedback']['status'],'observation_refreshed')
