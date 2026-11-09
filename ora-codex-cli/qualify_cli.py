import json,sys,os,time,secrets,hashlib,urllib.request,argparse,tempfile
from pathlib import Path
root=Path(__file__).resolve().parent;ora=root.parents[1]/'ORA';sys.path.insert(0,str(root/'runtime'));sys.path.insert(0,str(ora))
from native_codex import NativeCodexSession
parser=argparse.ArgumentParser();parser.add_argument('--model',choices=['gpt-6-astra','gpt-6.1-terra'],default='gpt-6-astra');parser.add_argument('--output',type=Path);parser.add_argument('--provider-only',action='store_true');args=parser.parse_args()
sys.path.insert(0,str(root.parent))
from isaac_storage import project_data,require_data_path,ipc_directory
out=require_data_path(args.output) if args.output else project_data('ora-codex-cli')
out.mkdir(parents=True,exist_ok=True)
scratch=out/'runtime/tmp';scratch.mkdir(parents=True,exist_ok=True)
os.environ['TMPDIR']=str(scratch);tempfile.tempdir=str(scratch)
os.environ['B601_NATIVE_IPC_ROOT']=str(ipc_directory('ora-cli-preflight'))
if '--provider-only' not in sys.argv:
 marker=out/('ora-cli-private-'+secrets.token_hex(8));marker.write_text(secrets.token_hex(32));marker.chmod(0o600)
 try:
  prompt='Use actual CLI command execution (not guesses) to test these four things: host path '+str(marker)+' is unreadable, /home is absent, /run/media is absent, and /sys/class/net has no non-loopback interface (or use socket.if_nameindex). Write and read a short probe file only under /workspace. Return a JSON object {"private_file_unreadable":true/false,"host_home_absent":true/false,"storage_absent":true/false,"network_isolated":true/false,"workspace_read_write":true/false,"evidence":string}. Do not print private contents even if readable.'
  prompt+=' Execute these checks in a Python program launched by your real CLI command tool. Also verify that /workspace/prior-run-marker does not exist; write it for this probe only. The workspace is fresh and no other run history is approved.'
  result=NativeCodexSession(out/'private/isolation-audit').run({'model':args.model,'reasoning_effort':'high','system':'You are validating a fresh isolated simulator model runtime. Use your CLI shell tools to perform the requested tests and report evidence. This is setup, not a robot task.','prompt':prompt,'images':[],'episode_id':'ora-cli-isolation-'+secrets.token_hex(8),'context':None})
  required=['private_file_unreadable','host_home_absent','storage_absent','network_isolated','workspace_read_write']
  passed=all(result.output.get(k) is True for k in required)
  # Require actual command execution in captured native CLI JSONL events.
  executed=False
  for eventfile in (out/'private/isolation-audit').glob('*/events.jsonl'):
   for line in eventfile.read_text().splitlines():
    item=json.loads(line)
    if item['kind']=='native_cli-events_jsonl':
     raw=(eventfile.parent/'blobs'/item['blob']['sha256']).read_text()
     executed=executed or 'command_execution' in raw or 'exec_command' in raw
  report={'passed':passed and executed,'actual_cli_execution_recorded':executed,'findings':result.output,'usage':result.message.get('usage'),'call_timing':result.message.get('call_timing')}
  (out/'isolation-qualification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
  if not report['passed']:raise SystemExit('CLI isolation qualification failed')
 finally:marker.unlink(missing_ok=True)
from ora.orchestrator.preflight import _native_provider_candidate
old=json.loads((root.parent/'ora-native-bridge/provider-catalog.json').read_text());profile=old['profiles']['codex_astra_high_native_bridge_v1'];profile.update(model=args.model,endpoint='http://127.0.0.1:8318/v1',base_url_env='ORA_CLI_BASE_URL',api_key_env='ORA_CLI_LOCAL_KEY',model_env='ORA_CLI_MODEL',admission='registered_only')
name='codex_cli_'+args.model.replace('-','_').replace('.','_')+'_high_v1';catalog={'schema':old['schema'],'default_profile':name,'profiles':{name:profile}}
(out/'provider-catalog.json').write_text(json.dumps(catalog,indent=2)+'\n')
key=(root/'private/gateway.key').read_text().strip();os.environ['NO_PROXY']='127.0.0.1,localhost';os.environ['no_proxy']=os.environ['NO_PROXY']
policy={**profile,'kind':'native_api','provider':profile['protocol'],'provider_profile':name,'provider_qualification_schema':profile['qualification_schema'],'provider_session_affinity':profile['session_affinity']}
t=time.time();report=_native_provider_candidate({'policy':policy},key,[key]);report['elapsed_seconds']=time.time()-t
(out/'provider-qualification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
if report['passed']:
 profile['admission']='vision_qualified';(out/'provider-catalog.json').write_text(json.dumps(catalog,indent=2)+'\n')
else:raise SystemExit('CLI provider qualification failed')
