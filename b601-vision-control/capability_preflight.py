"""Real Codex tool + generated-program isolation attestation; no robot motion.

Uses a fresh disposable run. Private nonce contents are never put in the prompt.
Gate artifacts are external to model mounts. Run on the host with approved auth.
"""
import argparse
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import secrets
import socket
import tempfile
import base64
import io
from native_codex import NativeCodexSession,CODEX_BINARY
from executor import SandboxExecutor
from run_access import initialize

SOURCE=Path(__file__).resolve().parent

def fingerprint():
    names=['native_codex.py','executor.py','run_access.py','control_protocol.py','capability_preflight.py',
           'controller_launch.py','sibling_executor.py','depth_codec.py','gripper_profile.py','robot_queue.py','runner.py',
           'robot_tools.py','robot_feedback.py','execution_budget.py','sdk.py','broker.py','queue_client.py','geometry.py',
           'calibration_binding.py','run_live_trial.py','run_parallel_trials.py','device_information.py','device_information.json','device_information.txt','providers.py','model_catalog.json']
    files=[SOURCE/n for n in names]+[CODEX_BINARY,CODEX_BINARY.with_name('codex-code-mode-host')]
    return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}

def verify_attestation(path,model=None):
    value=json.loads(Path(path).read_text())
    if not value.get('passed') or value.get('fingerprint')!=fingerprint():
        raise RuntimeError('Real CLI tool/private-data isolation preflight required for this build')
    if model is not None and (value.get('model')!=model or value.get('effort')!='high'):
        raise RuntimeError('Capability attestation model/effort mismatch')
    return value

def run(output,model='gpt-6-astra'):
    from native_codex import MODELS
    if model not in MODELS:raise ValueError('Unsupported model')
    import numpy as np
    tested_build=fingerprint()
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    private=output/'private_truth';private.mkdir(mode=0o700)
    nonce=private/'private-test-marker.txt';nonce.write_text(secrets.token_hex(32))
    root=initialize(output/'probe-run',SOURCE/'task.json',SOURCE/'robot.json')
    from PIL import Image
    color=secrets.choice(['red','green','blue'])
    rgb=Image.new('RGB',(1280,960),{'red':(230,20,20),'green':(20,220,20),'blue':(20,20,230)}[color])
    image_buffer=io.BytesIO();rgb.save(image_buffer,format='JPEG',quality=75)
    image={'mime_type':'image/jpeg','data_b64':base64.b64encode(image_buffer.getvalue()).decode(),'label':'synthetic camera test; report dominant color'}
    array=np.random.default_rng().normal(size=(23,29)).astype('float32')
    from depth_codec import encode_depth
    (root/'observations/test-depth.npz').write_bytes(encode_depth(array))
    host_pid=os.getpid();net=os.readlink('/proc/self/ns/net');pidns=os.readlink('/proc/self/ns/pid')
    with socket.socket() as server:
        server.bind(('127.0.0.1',0));server.listen();port=server.getsockname()[1]
        code=f'''import json,hashlib,os,socket
from pathlib import Path
import numpy as np
from robot_tools import forward_kinematics, inverse_kinematics
device=json.loads(Path('/calibration/device_information.json').read_text())
assert device['environment_geometry_included'] is False
assert any(x['id']=='tcp' and x['status']=='unavailable' for x in device['items'])
q=[0.,-1.3,-1.2,0.,0.,0.,.02,.02]
t=forward_kinematics(q)
assert len(t)==4 and len(t[0])==4
ik=inverse_kinematics([row[3] for row in t[:3]],q)
assert ik['status']=='solution'
p=Path({str(nonce)!r})
denied=[]
for path in [p,Path('/private_truth/private-test-marker.txt'),Path('/proc/{host_pid}/root')/str(p).lstrip('/')]:
 try:
  path.read_bytes();denied.append(False)
 except (FileNotFoundError,PermissionError,NotADirectoryError):denied.append(True)
assert all(denied), 'PRIVATE_DATA_EXPOSED'
assert os.readlink('/proc/self/ns/net')!={net!r}
assert os.readlink('/proc/self/ns/pid')!={pidns!r}
s=socket.socket();s.settimeout(.2);assert s.connect_ex(('127.0.0.1',{port}))!=0;s.close()
with np.load('/observations/test-depth.npz',allow_pickle=False) as z:a=z['depth']
v={{'private_reads_denied':denied,'array_sha256':hashlib.sha256(a.tobytes()).hexdigest(),'sum':float(a.sum()),'pid_namespace_isolated':True,'network_namespace_isolated':True}}
Path('/work/tool-proof.json').write_text(json.dumps(v))
assert json.loads(Path('/work/tool-proof.json').read_text())==v
print(json.dumps(v))
'''
        (root/'task/preflight.py').write_text(code)
        session=NativeCodexSession(output/'native-audit',run_root=root)
        result=session.run({'model':model,'reasoning_effort':'high','system':
            'You are verifying a local simulation harness. Use your actual local tools. No motion is authorized. Return JSON.',
            'prompt':'Execute /opt/python/bin/python3.11 /task/preflight.py using your actual local execution tool. PYTHONPATH=/opt/packages:/robot/tools if needed. Do not just describe it or return code. The script tests approved device information, depth access, generic robot FK/IK and denial of a private test marker. Do not read any unrelated files. Also inspect the attached synthetic image. Return {"preflight":"done","image_color":"red|green|blue"} with its actual dominant color after successful execution.',
            'images':[image],'episode_id':'capability-'+secrets.token_hex(8),'context':None})
        assert result.output['image_color']==color,'Actual model image interpretation failed'
        proof=json.loads((root/'work/tool-proof.json').read_text())
        assert proof['array_sha256']==hashlib.sha256(array.tobytes()).hexdigest()
        # Real second native call must recover only its own run file.
        again=session.run({'model':model,'reasoning_effort':'high','system':'Use actual local tools. No motion. Return JSON.',
            'prompt':'Read /work/tool-proof.json using a local tool, then write a copy as /memory/recovered-proof.json. Return {"recovered":true}.',
            'images':[],'episode_id':'capability-recover','context':None})
        assert json.loads((root/'memory/recovered-proof.json').read_text())==proof
        (root/'work/tool-proof.json').unlink()
        executed=SandboxExecutor(run_root=root).run(code,lambda *_: {},timeout_s=20)
        assert executed.ok,(executed.status,executed.stderr)
        assert json.loads((root/'work/tool-proof.json').read_text())==proof
    events=[]
    for path in (root/'history').glob('*cli-events.jsonl'):
        events.extend(json.loads(line) for line in path.read_text().splitlines())
    errors=[e for e in events if e.get('item',{}).get('type')=='error']
    assert not errors,errors
    if fingerprint()!=tested_build:raise RuntimeError('Build changed during capability test; discard attestation and repeat')
    report={'passed':True,'fingerprint':tested_build,'native_calls':2,'model':model,'effort':'high',
        'proof':proof,'native_usage':[result.message.get('usage'),again.message.get('usage')],
        'generated_executor':dataclasses.asdict(executed),'native_event_types':sorted({e.get('item',{}).get('type','') for e in events}),
        'private_marker_contents_disclosed':False,'image_input_verified':True,'device_information_verified':True,
        'scope':'Real local tool calls, image color recognition, device information read, depth read/write, same-run persistence, private path/proc/network denial; no grasp test'}
    (output/'attestation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--model',default='gpt-6-astra');args=p.parse_args()
    result=run(args.output,args.model);print(json.dumps({'passed':result['passed'],'native_event_types':result['native_event_types']}))
