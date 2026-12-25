import hashlib,json,os,secrets,socket,subprocess,sys,time,urllib.request
from pathlib import Path
root=Path(__file__).resolve().parent;private=root/'private';private.mkdir(mode=0o700,exist_ok=True)
sys.path.insert(0,str(root.parent))
from isaac_storage import project_data, ipc_directory
state=project_data('ora-codex-cli')/'private';state.mkdir(mode=0o700,exist_ok=True)
bytecode=state/'runtime/cache/python';bytecode.mkdir(parents=True,exist_ok=True)
os.environ['PYTHONPYCACHEPREFIX']=str(bytecode)
scratch=state/'runtime/tmp';scratch.mkdir(parents=True,exist_ok=True)
os.environ['TMPDIR']=str(scratch)
os.environ['B601_NATIVE_IPC_ROOT']=str(ipc_directory('ora-cli'))
with socket.socket() as s:
 s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1);s.bind(('127.0.0.1',8318))
key=private/'gateway.key'
if not key.exists():key.write_text(secrets.token_urlsafe(36));key.chmod(0o600)
with (state/'gateway.log').open('ab') as f:
 proc=subprocess.Popen([sys.executable,str(root/'cli_gateway.py'),'--key-file',str(key),'--audit',str(state/'audit')],stdout=f,stderr=f,start_new_session=True)
for _ in range(100):
 if proc.poll() is not None:raise SystemExit('CLI gateway exited; inspect host log')
 try:
  with urllib.request.urlopen('http://127.0.0.1:8318/health',timeout=1) as r:
   if json.load(r).get('ready'):break
 except OSError:pass
 time.sleep(.1)
else:raise SystemExit('CLI gateway did not become ready')
files=[root/'cli_gateway.py',*(root/'runtime').glob('*.py'),root/'runtime/model_catalog.json']
record={'pid':proc.pid,'port':8318,'transport':'actual codex exec in bwrap','source_hashes':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},'cli_binary_sha256':hashlib.sha256(Path('/usr/lib/chatgpt/resources/codex').read_bytes()).hexdigest()}
(state/'gateway.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps({'pid':proc.pid,'ready':True,'port':8318}))
