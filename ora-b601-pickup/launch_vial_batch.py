"""Storage-bound fresh two-seed launcher; qualification never becomes policy history."""
import argparse,hashlib,json,os,secrets,subprocess,sys,time,uuid
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'work'))
from isaac_storage import project_data,require_data_path,IMAGE,ensure_storage

def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2))
    temporary.replace(path)

def source_hashes():
    files=list((ROOT/'work/ora-b601-pickup').glob('*.py'))
    files+=list((ROOT/'work/ora-codex-cli').glob('*.py'))
    files+=list((ROOT/'work/ora-codex-cli/runtime').glob('*.py'))
    files+=list((ROOT/'ORA/ora').rglob('*.py'))
    files += [ROOT/'work/isaac_storage.py',ROOT/'work/ora-b601-pickup/MANUAL.txt',Path('/usr/lib/chatgpt/resources/codex')]
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(files))}

def verify_preflight(path, model="gpt-6-astra"):
    path=require_data_path(path);proof=json.loads(path.read_text())
    if proof.get('passed') is not True or proof.get('model')!=model or proof.get('effort')!='high':
        raise RuntimeError('Fresh selected-model/high qualification missing')
    if proof['source_hashes']!=source_hashes():raise RuntimeError('Code changed since qualification')
    for name in ('isolation-qualification.json','provider-qualification.json','compute-qualification.json'):
        if not json.loads((path.parent/name).read_text()).get('passed'):raise RuntimeError('Qualification failed: '+name)

def compute_probe(destination):
    sys.path.insert(0,str(ROOT/'ORA'));os.chdir(ROOT/'ORA')
    from ora.agent.tools.compute import RestrictedComputeRuntime
    worker=RestrictedComputeRuntime();checks=[]
    try:
        numeric=worker.evaluate('result = np.array([1.0, 2.0, 3.0]) + 1.0')
        if 'error' in numeric:raise RuntimeError(str(numeric))
        for expression in ["open('/home/example/.codex/auth.json').read()","np.load('/private/truth.npy')","__import__('os').listdir('/')"]:
            try:
                result=worker.evaluate(expression);blocked='error' in result
            except Exception:blocked=True
            checks.append({'operation':expression,'blocked':blocked})
        save(destination,{'passed':all(c['blocked'] for c in checks),'numeric_result':numeric,'rejected_access':checks,'scope':'Original ORA restricted numeric evaluator; arbitrary CLI programs are separately OS-isolated.'})
    finally:worker.close()

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--model",choices=["gpt-6-astra","gpt-6.1-terra"],default="gpt-6-astra");args=parser.parse_args()
    model=args.model;label="terra" if model=="gpt-6.1-terra" else "astra"
    ensure_storage(min_free_gib=32)
    from runtime_dependencies import worker_environment, verify_libraries
    os.environ.update(worker_environment())
    dependency_check=verify_libraries(ROOT/'ora-runtime/robodojo-runtime/env/bin/python',dict(os.environ))
    stamp=datetime.now(ZoneInfo('Asia/Singapore')).strftime('%Y%m%dT%H%M%S')
    batch=project_data('ora-b601-pickup')/'batches'/('vial-repaired-'+label+'-dual-'+stamp+'-'+uuid.uuid4().hex[:6]);batch.mkdir(parents=True)
    from bootstrap import bind_process_paths
    paths=bind_process_paths(batch/'runtime')
    save(batch/'native-library-preflight.json',dependency_check)
    seeds=[]
    while len(seeds)<2:
        seed=secrets.randbelow(900000)+100000
        if seed not in seeds:seeds.append(seed)
    runs=[]
    for seed in seeds:
        run_id='b601-vial-'+label+'-'+stamp+'-'+uuid.uuid4().hex[:8]
        runs.append({'run_id':run_id,'seed':seed,'directory':str(batch/'runs'/run_id)})
    spec={'batch_id':batch.name,'model':model,'effort':'high','runs':runs,'task':'vial_lift_any_10cm','robot':'dual B601-RS','scene':'original ORA clutter with two production vials','seed_scope':'vial positions only','storage_backing_file':str(IMAGE),'process_paths':paths,'fresh_history':True}
    save(batch/'batch.json',spec)
    save(project_data('ora-b601-pickup')/'latest-batch.json',{'directory':str(batch),'status':'preflight','pid':os.getpid()})
    save(batch/'postprocess-request.json',{'reports':'per-seed public rounds, action evidence, token usage and uncertainty; no hidden reasoning','video_mode':'motion_only','clock':'simulation_seconds','speed':1,'codec':'H265','container':'MP4','resolution':[1280,960],'native_resolution':[640,480],'cameras':['head','left_wrist','right_wrist'],'upload_folder_id':'1li6D384EFBcbFk1EEPbFqEpgjAIW8-OS','no_raw_private_truth_upload':True,'manifest':'upload-manifest.json','review_before_success_claim':True})
    print(json.dumps({'batch':str(batch),'seeds':seeds,'status':'preflight'}),flush=True)
    preflight=batch/'preflight';preflight.mkdir()
    try:
        with (preflight/'qualification.log').open('w') as log:
            subprocess.run([str(ROOT/'ORA/.venv/bin/python'),'-B',str(ROOT/'work/ora-codex-cli/qualify_cli.py'),'--model',model,'--output',str(preflight)],stdout=log,stderr=subprocess.STDOUT,check=True,cwd=ROOT)
        compute_probe(preflight/'compute-qualification.json')
        save(preflight/'attestation.json',{'passed':True,'model':model,'effort':'high','completed_unix':time.time(),'source_hashes':source_hashes(),'preflight_token_excluded_from_trials':True})
        verify_preflight(preflight/'attestation.json',model)
        with (batch/'supervisor.log').open('w') as log:
            process=subprocess.Popen([sys.executable,'-B',str(ROOT/'work/ora-b601-pickup/supervise_vial_batch.py'),str(batch)],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT,start_new_session=True)
        save(batch/'launch.json',{'pid':process.pid,'status':'supervisor_started','started_unix':time.time()})
        print(json.dumps({'status':'supervisor_started','pid':process.pid,'batch':str(batch)}),flush=True)
    except BaseException as exc:
        save(batch/'launch.json',{'status':'preflight_or_launch_fault','error':repr(exc),'time':time.time()});raise

if __name__=='__main__':main()
