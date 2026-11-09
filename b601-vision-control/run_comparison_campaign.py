"""Host-only staged campaign. A completed verified Drive delivery unlocks stage 2.
No state from this supervisor is mounted into any experimental CLI.
"""
import argparse,fcntl,hashlib,json,os,secrets,shutil,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
from broker import atomic_json
from capability_preflight import verify_attestation
from package_trial_batch import package
S=Path(__file__).resolve().parent
FOLDER='1li6D384EFBcbFk1EEPbFqEpgjAIW8-OS'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def snapshot():
 # Only host dependency fingerprints; never model-visible material.
 paths=list(S.glob('*.py'))+list(S.glob('*.json'))+[S/'device_information.txt']
 return {str(p):sha(p) for p in sorted(paths)}
def verify_frozen(campaign):
 for p,digest in campaign['source_fingerprints'].items():
  if not Path(p).is_file() or sha(p)!=digest:raise ValueError('Campaign source changed: '+p)
def verified_delivery(batch):
 """Readback metadata must match every declared upload before advancing."""
 batch=Path(batch);receipt=batch/'delivery_verified.json';manifest=batch/'delivery/manifest.json'
 if not receipt.exists():return False
 value=json.loads(receipt.read_text());expected=json.loads(manifest.read_text())
 if value.get('manifest_sha256')!=sha(manifest) or value.get('folder_id')!=FOLDER or value.get('status')!='verified':
  raise ValueError('Delivery receipt does not bind the current manifest/folder')
 by_name={r['name']:r for r in value['files']}
 if len(by_name)!=len(value['files']) or len({r['id'] for r in value['files']})!=len(value['files']):raise ValueError('Duplicate upload identity')
 for x in expected['uploads']:
  r=by_name.get(x['name'])
  if not r or not r.get('id') or r.get('sha256')!=x['sha256'] or r.get('bytes')!=x['bytes'] or r.get('parents')!=[FOLDER] or r.get('metadata_readback_verified') is not True:
   raise ValueError('Missing or unverified upload: '+x['name'])
  if r.get('checksum_verified') is not True:raise ValueError('Remote checksum verification missing')
 return True

def create(root,astra,terra):
 root=Path(root).resolve();data=Path(os.environ['ISAAC_DATA_ROOT']).resolve()
 if not root.is_relative_to(data):raise ValueError('Use migrated storage')
 for model,proof in [('gpt-6-astra',astra),('gpt-6.1-terra',terra)]:verify_attestation(proof,model)
 root.mkdir(parents=True,exist_ok=False)
 seeds=[]
 while len(seeds)<4:
  x=secrets.randbelow(900000)+100000
  if x not in seeds:seeds.append(x)
 bundle=root/'frozen-device-information';bundle.mkdir()
 for n in ['device_information.json','device_information.txt','robot.json','model_catalog.json','model_catalog.provenance.json','HARNESS_RULES.txt']:
  shutil.copyfile(S/n,bundle/n)
 shutil.copyfile(S/'calibration_profiles/v5_final/gripper_sensor_profile.json',bundle/'gripper_sensor_profile.json')
 stages=[]
 for i,(name,model,proof) in enumerate([('astra','gpt-6-astra',astra),('terra','gpt-6.1-terra',terra)]):
  stages.append({'index':i,'label':name,'model':model,'reasoning_effort':'high','seeds':seeds[i*2:i*2+2],
   'batch':str(root/(name+'-dual')),'config':str(S/('provider.codex-'+name+'.json')),'capability_attestation':str(Path(proof).resolve())})
 campaign={'schema_version':1,'created_at':datetime.now(timezone.utc).isoformat(),'stages':stages,
  'rounds':40,'seconds':3600,'llm_call_timeout_seconds':None,'time_mode':'decision_step','video_mode':'motion_only',
  'video_time_basis':'simulation_seconds','playback_rate':1.0,'drive_folder_id':FOLDER,
  'device_information_sha256':sha(S/'device_information.json'),'source_fingerprints':snapshot(),
  'policy':'Astra 2 fresh independent runs -> reports/video verification -> verified Drive uploads -> Terra 2 fresh independent runs -> reports/videos/upload. Never share run history.',
  'comparison_limit':'Different seeds as requested; two runs per model are exploratory, not a paired or statistically powered model ranking.',
  'independent_camera_tcp_gap_calibration':'unavailable; explicitly disclosed identically to all runs'}
 atomic_json(root/'campaign.json',campaign)
 atomic_json(root/'campaign_state.json',{'state':'prepared','stage':0})
 atomic_json(root/'postprocess-request.json',{'campaign':str(root/'campaign.json'),'stages':stages,'upload_gate':'For each stage write delivery_verified.json only after all manifest files have remote metadata and checksum verified. See run_comparison_campaign.verified_delivery schema.',
  'video':'H265/MP4 1280x960 motion_only simulation_seconds 1x; preserve footer; no waiting padding',
  'package_script':str(S/'package_trial_batch.py'),'finalize_script':str(S/'finalize_motion_videos.py'),'drive_folder_id':FOLDER,
  'notify':'Only completion/failure/decision; pause heartbeat after both stage deliveries verified.'})
 return campaign

def run(root):
 root=Path(root).resolve();campaign=json.loads((root/'campaign.json').read_text())
 lock=(root/'supervisor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 atomic_json(root/'supervisor.json',{'pid':os.getpid(),'started_at':datetime.now(timezone.utc).isoformat()})
 def state(value,stage,**kw):atomic_json(root/'campaign_state.json',dict(state=value,stage=stage,updated_at=datetime.now(timezone.utc).isoformat(),**kw))
 stage=None
 try:
  verify_frozen(campaign)
  for stage in campaign['stages']:
   i=stage['index'];batch=Path(stage['batch'])
   verify_frozen(campaign);verify_attestation(stage['capability_attestation'],stage['model'])
   if batch.exists() and not (batch/'parallel_report.json').exists():
    raise RuntimeError('Existing incomplete stage; inspect recorded processes, do not restart it automatically')
   if not batch.exists():
    state('running',i,model=stage['model'],seeds=stage['seeds'])
    command=[sys.executable,str(S/'run_parallel_trials.py'),'--out',str(batch),'--seeds',*map(str,stage['seeds']),
      '--rounds',str(campaign['rounds']),'--seconds',str(campaign['seconds']),'--config',stage['config'],
      '--time-mode','decision_step','--video-mode','motion_only','--capability-attestation',stage['capability_attestation']]
    with (root/(stage['label']+'-supervisor.log')).open('ab') as log:
     child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
     atomic_json(root/(stage['label']+'-process.json'),{'pid':child.pid,'command':command})
     while child.poll() is None:time.sleep(5)
     atomic_json(root/(stage['label']+'-exit.json'),{'returncode':child.returncode})
   if not (batch/'parallel_report.json').exists():raise RuntimeError('Stage ended without parallel_report')
   atomic_json(batch/'postprocess-request.json',{'campaign':str(root),'stage':stage,'video_mode':'motion_only','time_basis':'simulation_seconds','playback_rate':1.0,'drive_folder_id':FOLDER,'package_script':str(S/'package_trial_batch.py'),'device_information_sha256':campaign['device_information_sha256']})
   state('packaging',i)
   # Each trial finalized its video before writing trial_report; retry only if
   # needed, using idempotent exporter which refuses to overwrite mismatches.
   from finalize_motion_videos import finalize
   for seed in stage['seeds']:
    trial=batch/f'seed-{seed}'
    if (trial/'simulator/videos/sparse-captures.jsonl').exists():finalize(trial)
   manifest=package(batch)
   if not manifest['complete_videos']:
    missing=[]
    for seed in stage['seeds']:
     trial=batch/f'seed-{seed}';p=trial/'motion-video-report.json'
     v=json.loads(p.read_text()) if p.exists() else {}
     videos=v.get('videos',[])
     if len(videos)!=2 or any(x.get('status')!='no_motion' and not Path(x.get('path','/nonexistent')).is_file() for x in videos):missing.append(seed)
    if missing:raise RuntimeError('Missing/incomplete requested videos: '+str(missing))
   # Prove same device bytes actually delivered to both isolated CLIs.
   for seed in stage['seeds']:
    path=batch/f'seed-{seed}/controller/agent-run/calibration/device_information.json'
    if not path.exists() or sha(path)!=campaign['device_information_sha256']:
     raise RuntimeError('Seed did not receive the frozen device information: '+str(seed))
   state('awaiting_verified_upload',i,manifest=str(batch/'delivery/manifest.json'),next_model=campaign['stages'][i+1]['model'] if i+1<len(campaign['stages']) else None)
   while not verified_delivery(batch):time.sleep(10)
   state('stage_delivered',i)
  state('complete',len(campaign['stages'])-1)
 except BaseException as exc:
  state('fault',stage['index'] if stage else None,error=type(exc).__name__+': '+str(exc))
  raise
 finally:lock.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['create','run','check-delivery']);p.add_argument('root',type=Path);p.add_argument('--astra',type=Path);p.add_argument('--terra',type=Path);a=p.parse_args()
 if a.action=='create':print(json.dumps(create(a.root,a.astra,a.terra),ensure_ascii=False))
 elif a.action=='run':run(a.root)
 else:print(json.dumps({'verified':verified_delivery(a.root)}))
