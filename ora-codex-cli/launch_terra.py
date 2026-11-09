import json,os,sys,uuid,subprocess
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
root=Path(__file__).resolve().parent;workspace=root.parents[1];ora=workspace/'ORA';sys.path.insert(0,str(ora))
from ora.orchestrator.robodojo_spec import build_spec,compose,layered_qualification
prep=root.parent/'ora-replication-20261027';q=json.loads((prep/'qualification-progress.json').read_text())
assert json.loads((root/'terra-provider-qualification.json').read_text())['passed']
assert json.loads((root/'terra-isolation-qualification.json').read_text())['passed']
experiment='hao-pick-cli-terra-'+datetime.now(ZoneInfo('Asia/Singapore')).strftime('%Y%m%dt%H%M%S')+'-'+uuid.uuid4().hex[:6]
spec=build_spec('general_pickup',experiment=experiment,gpu='0',resource_profile='robodojo-gpu0',infrastructure_qualification=layered_qualification(Path(q['task_records']['general_pickup'])),provider_profile='codex_cli_terra_high_v1',provider_catalog=root/'terra-provider-catalog.json',service_report=Path((prep/'service-qualification-path.txt').read_text().strip()))
path=compose(spec);job=ora/'outputs'/experiment
manifest={'experiment':experiment,'spec':str(path),'task':'general_pickup','model':'gpt-6.1-terra','effort':'high','backend':'actual_codex_exec','adapter_change':'Original tool schemas and approved conversation supplied to CLI; strict JSON next-tool-call envelope returned to original ORA executor','source_ora_unchanged':True,'layout':0,'seed':0,'run_history':'fresh','requested_at':datetime.now(ZoneInfo('Asia/Singapore')).isoformat(),'official_request_recovery_seconds':180,'private_contact_collector_integrated':False,'cli_gateway':str(root/'private/gateway.json')}
(job/'operator-request.json').write_text(json.dumps(manifest,indent=2)+'\n');(root/'latest-launch.json').write_text(json.dumps(manifest,indent=2)+'\n')
os.environ.update(ORA_CLI_MODEL='gpt-6.1-terra',ORA_CLI_BASE_URL='http://127.0.0.1:8318/v1',ORA_CLI_LOCAL_KEY=(root/'private/gateway.key').read_text().strip(),NO_PROXY='127.0.0.1,localhost',no_proxy='127.0.0.1,localhost')
print(json.dumps(manifest),flush=True)
with (job/'launch.log').open('w') as f:
 result=subprocess.run([str(ora/'.venv/bin/python'),'-m','ora.orchestrator.cli','launch','--yes',str(path)],cwd=ora,stdout=f,stderr=subprocess.STDOUT)
manifest['launcher_exit_code']=result.returncode;(root/'latest-launch.json').write_text(json.dumps(manifest,indent=2)+'\n');print('launch exit:',result.returncode,flush=True)
if result.returncode:raise SystemExit(result.returncode)
print((job/'launch.log').read_text()[-2200:],flush=True)
