from pathlib import Path
import json,secrets,subprocess,os,time,urllib.request,hashlib
root=Path(__file__).resolve().parent
import socket
with socket.socket() as probe:
    probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
    try: probe.bind(('127.0.0.1',8319))
    except OSError: raise SystemExit('Port 8319 is occupied; inspect existing server, do not overwrite its ownership record.')
private=root/'private';private.mkdir(mode=0o700,exist_ok=True);private.chmod(0o700)
key=private/'gateway.key'
if not key.exists():key.write_text(secrets.token_urlsafe(36)+'\n');key.chmod(0o600)
config={'schema':'ora.native-provider-catalog.v1','default_profile':'codex_astra_high_native_bridge_v1','profiles':{}}
profile={'protocol':'openai_compatible','endpoint':'http://127.0.0.1:8319/v1','model':'gpt-6-astra','model_env':'ORA_CODEX_MODEL','base_url_env':'ORA_CODEX_BASE_URL','api_key_env':'ORA_CODEX_LOCAL_KEY','proxy_env':['NO_PROXY','no_proxy'],'reasoning_effort':'high','context_window_tokens':262144,'max_output_tokens':16384,'stream':True,'supports_images':True,'qualification_schema':'ora.native-provider-probe.v1','qualification_version':1,'auth_scheme':'bearer','endpoint_transport':'loopback_http_v1','session_affinity':'x_session_id_run_v1','tool_strictness':'explicit_false','output_token_parameter':'max_completion_tokens','admission':'registered_only','usage_scope':'general_api'}
config['profiles']['codex_astra_high_native_bridge_v1']=profile
ora=root.parents[1]/'ORA'
import sys
sys.path.insert(0,str(ora))
from ora.agent.providers.profiles import load_builtin_provider_profiles,load_provider_profiles
config['profiles']['deepseek_flash_openai_low_16k_v1']=load_builtin_provider_profiles()['deepseek_flash_openai_low_16k_v1']
p=root/'provider-catalog.json';p.write_text(json.dumps(config,indent=2)+'\n');load_provider_profiles(p)
with (private/'server.log').open('ab') as log:
 process=subprocess.Popen([sys.executable,str(root/'codex_bridge.py'),'--key-file',str(key),'--audit',str(private/'audit')],stdout=log,stderr=log,start_new_session=True)
for _ in range(50):
    if process.poll() is not None: raise SystemExit('Gateway exited; inspect private server log')
    try:
        with urllib.request.urlopen('http://127.0.0.1:8319/health',timeout=1) as r:
            if json.load(r).get('ready') is True: break
    except OSError: pass
    time.sleep(.1)
else: raise SystemExit('Gateway did not become ready')
(private/'server.json').write_text(json.dumps({'pid':process.pid,'source':str(root/'codex_bridge.py'),'port':8319,'bridge_sha256':hashlib.sha256((root/'codex_bridge.py').read_bytes()).hexdigest()},indent=2)+'\n')
print(json.dumps({'pid':process.pid,'port':8319,'provider_catalog':str(p),'credential_printed':False}))
