"""Host-only independent runs and automatic local delivery; no policy feedback."""
import json,subprocess,sys,time,hashlib,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def save(p,v):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2));t.replace(p)
def main():
 batch=Path(sys.argv[1]).resolve();spec=json.loads((batch/'batch.json').read_text());jobs=[]
 sys.path.insert(0,str(ROOT/'work'))
 from isaac_storage import require_data_path
 require_data_path(batch)
 from launch_vial_batch import verify_preflight
 verify_preflight(batch/'preflight/attestation.json',spec['model'])
 from runtime_dependencies import worker_environment,verify_libraries
 worker_env=worker_environment()
 save(batch/'supervisor-native-library-preflight.json',verify_libraries(ROOT/'ora-runtime/robodojo-runtime/env/bin/python',worker_env))
 save(batch/'supervisor.json',{'pid':os.getpid(),'status':'running','started_unix':time.time()})
 for run in spec['runs']:
  log=(batch/(run['run_id']+'.log')).open('w')
  cmd=[str(ROOT/'ora-runtime/robodojo-runtime/env/bin/python'),'-B',str(ROOT/'work/ora-b601-pickup/run_trial.py'),'--model',spec['model'],'--seed',str(run['seed']),'--goal','vial_lift_any_10cm','--scene-variant','production-vials-2','--preflight',str(batch/'preflight/attestation.json'),'--headless','--output',run['directory']]
  process=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,env=worker_env)
  jobs.append((run,process,log));save(batch/(run['run_id']+'-process.json'),{'pid':process.pid,'command':cmd})
 for run,process,log in jobs:
  code=process.wait();log.close();directory=Path(run['directory'])
  save(batch/(run['run_id']+'-exit.json'),{'exit_code':code,'finished_unix':time.time()})
  if not (directory/'trial_report.json').exists():continue
  with (batch/(run['run_id']+'-finalize.log')).open('w') as f:
   result=subprocess.run([str(ROOT/'ORA/.venv/bin/python'),str(ROOT/'work/ora-b601-pickup/finalize_trial.py'),str(directory)],stdout=f,stderr=subprocess.STDOUT)
  save(batch/(run['run_id']+'-finalize.json'),{'exit_code':result.returncode})
 uploads=[]
 for run,_,_ in jobs:
  directory=Path(run['directory'])/'delivery'
  for name in ('REPORT.txt','delivery-report.json','public-step-reports.json','head-motion-h265.mp4','left_wrist-motion-h265.mp4','right_wrist-motion-h265.mp4'):
   p=directory/name
   if p.exists():
    data=p.read_bytes();uploads.append({'path':str(p),'name':run['run_id']+'-'+name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest(),'md5':hashlib.md5(data).hexdigest()})
 save(batch/'upload-manifest.json',{'folder_id':'1li6D384EFBcbFk1EEPbFqEpgjAIW8-OS','uploads':uploads})
 save(batch/'supervisor.json',{'pid':os.getpid(),'status':'awaiting_review_and_upload','finished_unix':time.time(),'note':'Review actual evidence before any success claim. Missing videos may be no_motion or a fault.'})
if __name__=='__main__':main()
