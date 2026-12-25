import json,sys,time,os,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parents[1]/'ORA'))
from ora.agent.providers.profiles import load_provider_profiles
from ora.orchestrator.preflight import _native_provider_candidate
profiles=load_provider_profiles(root/'provider-catalog.json')
p=profiles['codex_astra_high_native_bridge_v1']
policy={**p,'kind':'native_api','provider':p['protocol'],'provider_profile':'codex_astra_high_native_bridge_v1','provider_qualification_schema':p['qualification_schema'],'provider_session_affinity':p['session_affinity']}
key=(root/'private/gateway.key').read_text().strip()
os.environ['NO_PROXY']='127.0.0.1,localhost';os.environ['no_proxy']=os.environ['NO_PROXY']
t=time.time();result=_native_provider_candidate({'policy':policy},key,[key]);result['elapsed_seconds']=time.time()-t;result['bridge_sha256']=hashlib.sha256((root/'codex_bridge.py').read_bytes()).hexdigest()
(root/'provider-qualification.json').write_text(json.dumps(result,indent=2)+'\n')
if result.get('passed') is True:
 catalog=json.loads((root/'provider-catalog.json').read_text());catalog['profiles']['codex_astra_high_native_bridge_v1']['admission']='vision_qualified';(root/'provider-catalog.json').write_text(json.dumps(catalog,indent=2)+'\n')
print(json.dumps(result,indent=2))
