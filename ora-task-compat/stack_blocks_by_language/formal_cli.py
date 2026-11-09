"""Direct audited native CLI, pinned to one public run root and astra/high."""
import base64
import json
import os
from pathlib import Path
import sys
import tempfile
import uuid
from formal_io import ROOT,HERE,save,sha


def initialize_imports():
    for p in (ROOT/'work/b601-vision-control',ROOT/'work/ora-codex-cli/runtime'):
        if str(p) not in sys.path:sys.path.insert(0,str(p))


def fingerprint():
    paths=list(HERE.glob('*.py'))+[HERE/'POLICY_MANUAL.txt']
    for folder in ('work/ora-codex-cli/runtime','work/ora-b601-pickup'):
        paths.extend((ROOT/folder).glob('*.py'))
    paths.extend((ROOT/'ORA/ora').rglob('*.py'))
    paths.extend(p for p in (ROOT/'ORA/ora/policy/tool_surfaces').rglob('*') if p.is_file())
    import xml.etree.ElementTree as ET
    paths.extend(Path(m.attrib['filename']).resolve() for m in ET.parse(ROOT/'work/ora-b601-pickup/robot/robot.urdf').findall('.//mesh'))
    paths += [ROOT/'work/b601-vision-control'/n for n in ('run_access.py','executor.py')]
    paths += [ROOT/'work/ora-b601-pickup/robot'/n for n in ('robot.urdf','b601-flat-v1.usdc','curobo.yml')]
    paths += [Path('/usr/lib/chatgpt/resources/codex'),Path('/usr/bin/bwrap'),
              ROOT/'work/ora-codex-cli/runtime/model_catalog.json']
    return {str(p):sha(p) for p in sorted(set(paths))}


def call(run,public,prompt,*,system=None,images=(),schema=None):
    approval=run/'explicit-model-qualification-authorization.json'
    if not approval.is_file() or json.loads(approval.read_text()).get('authorized') is not True:
        raise RuntimeError('LLM calls remain prohibited: explicit qualification authorization is required')
    initialize_imports()
    from isaac_storage import ipc_directory
    from native_codex import NativeCodexSession
    scratch=run/'runtime/native-tmp';scratch.mkdir(parents=True,exist_ok=True)
    os.environ['TMPDIR']=str(scratch);tempfile.tempdir=str(scratch)
    os.environ['B601_NATIVE_IPC_ROOT']=str(ipc_directory(run.name))
    job={'model':'gpt-6-astra','reasoning_effort':'high',
        'system':system or 'Execute the requested setup checks using your real native CLI tools. Do not guess results.',
        'prompt':prompt,'images':[{'mime_type':'image/jpeg' if p.suffix=='.jpg' else 'image/png',
                                  'data_b64':base64.b64encode(p.read_bytes()).decode(),'label':p.parent.name+'/'+p.name} for p in images],
        'episode_id':uuid.uuid4().hex,'context':None}
    if schema:job['output_schema']=schema
    result=NativeCodexSession(run/'private-cli-audit',run_root=public).run(job)
    return {'output':result.output,'message':result.message}


ENVELOPE={'type':'object','properties':{'report':{'type':'object','properties':
    {**{k:{'type':'string'} for k in ('observation','judgement','uncertainty','needed_information','next_action','verification','previous_result')},
     'evidence_ids':{'type':'array','items':{'type':'string'},'minItems':1}},
    'required':['observation','judgement','uncertainty','needed_information','next_action','verification','previous_result','evidence_ids'],
    'additionalProperties':False},'tool_calls':{'type':'array','items':{'type':'object',
    'properties':{'name':{'type':'string'},'arguments':{'type':'string'}},'required':['name','arguments'],'additionalProperties':False}}},
    'required':['report','tool_calls'],'additionalProperties':False}


def policy_call(run,publisher,tools,round_index,feedback,smoke=False):
    packet=publisher.current;public=publisher.public
    paths=[public/packet['cameras'][c]['files']['rgb']['path'].lstrip('/') for c in packet['cameras']]
    def previews(value):
        if isinstance(value,dict):
            for item in value.get('public_previews',[]):
                path=(public/item['path'].lstrip('/')).resolve()
                if path.is_relative_to(public/'observations') and path.is_file():paths.append(path)
            for k,v in value.items():
                if k!='public_previews':previews(v)
        elif isinstance(value,list):
            for v in value:previews(v)
    previews(feedback)
    paths=paths[:12]
    body={'round':round_index,'latest_observation':packet,'previous_tool_results':feedback,
          'available_tools':tools.definitions(),'history_index':'/history/index.json'}
    system=(HERE/'POLICY_MANUAL.txt').read_text()+'\nTASK: '+json.loads((public/'task/mission.json').read_text())['task']
    if not tools.models_enabled:system+='\nThis run explicitly disables perception/grasp model tools.'
    if smoke:
        system+='\nThis run is an interface smoke check, at most four rounds. Use real CLI Python to read all three full depth arrays and the robot URDF. Request observe and compute. If vision_ground is available, test it on a visible block and then test grasp_plan on one returned current target. Request only one move_pose, single arm, at most 5mm from its current pose with unchanged orientation; after inspecting its result declare smoke completion. Do not close the jaws or execute a grasp. This tests interfaces, not the stacking task.'
    system+='\nReturn the JSON report and your NEXT external tool calls. Arguments is JSON encoded text. Host executes external calls; do not invent results. Use CLI freely for approved data analysis and save your own code in /work.'
    result=call(run,public,json.dumps(body,ensure_ascii=False),system=system,images=paths,schema=ENVELOPE)
    save(run/'calls'/f'{round_index:03d}.json',result)
    return result
