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
    import native_codex
    if not getattr(native_codex,'_conveyor_paths_bound',False):
        original=native_codex.sandbox_command
        def bound(workspace,*args,**kwargs):
            command=original(workspace,*args,**kwargs)
            additions=[]
            for name,destination in (('cli-home','/codexhome'),('cli-tmp','/tmp')):
                path=Path(workspace).parent/name;path.mkdir(mode=0o700)
                additions+=['--bind',str(path),destination]
            additions+=['--setenv','TMPDIR','/tmp','--setenv','XDG_CACHE_HOME','/codexhome/cache',
                        '--setenv','XDG_DATA_HOME','/codexhome/data']
            position=command.index('--');command[position:position]=additions
            return command
        native_codex.sandbox_command=bound
        native_codex._conveyor_paths_bound=True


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
    paths += [ROOT/'work/isaac_storage.py', ROOT/'ora-runtime/envs/perception/bin/python']
    return {str(p):sha(p) for p in sorted(set(paths))}


def call(run,public,prompt,*,system=None,images=(),schema=None):
    initialize_imports()
    from isaac_storage import ipc_directory
    from native_codex import NativeCodexSession
    scratch=run/'runtime/native-tmp';scratch.mkdir(parents=True,exist_ok=True)
    os.environ['TMPDIR']=str(scratch);tempfile.tempdir=str(scratch)
    os.environ['B601_NATIVE_IPC_ROOT']=str(ipc_directory(run.name))
    job={'model':'gpt-6-astra','reasoning_effort':'high',
        'system':system or 'Execute the requested setup checks using your real native CLI tools. Do not guess results.',
        'prompt':prompt,'images':[{'mime_type':'image/jpeg' if p.suffix=='.jpg' else 'image/png',
                                  'data_b64':base64.b64encode(p.read_bytes()).decode(),'label':p.name} for p in images],
        'episode_id':uuid.uuid4().hex,'context':None}
    if schema:job['output_schema']=schema
    result=NativeCodexSession(run/'private-cli-audit',run_root=public).run(job)
    return {'output':result.output,'message':result.message}


ENVELOPE={'type':'object','properties':{'report':{'type':'object','properties':
    {k:{'type':'string'} for k in ('observation','judgement','uncertainty','needed_information','next_action','verification','previous_result')},
    'required':['observation','judgement','uncertainty','needed_information','next_action','verification','previous_result'],
    'additionalProperties':False},'tool_calls':{'type':'array','items':{'type':'object',
    'properties':{'name':{'type':'string'},'arguments':{'type':'string'}},'required':['name','arguments'],'additionalProperties':False}}},
    'required':['report','tool_calls'],'additionalProperties':False}


def policy_call(run,publisher,tools,round_index,feedback,smoke=False):
    packet=publisher.current;public=publisher.public
    paths=[public/packet['cameras'][c]['files']['rgb']['path'].lstrip('/') for c in packet['cameras']]
    body={'round':round_index,'latest_observation':packet,'previous_tool_results':feedback,
          'available_tools':tools.definitions(),'history_index':'/history/index.json'}
    system=(HERE/'POLICY_MANUAL.txt').read_text()+'\nTASK: '+json.loads((public/'task/mission.json').read_text())['task']
    if smoke:
        system+='\nThis run is an interface smoke check. Use real CLI Python to read all three full depth arrays and the robot URDF. Request observe, compute and one small empty-arm move of at most 5mm based on the current robot pose; then declare smoke completion. Do not grasp in this interface check.'
    system+='\nReturn the JSON report and your NEXT external tool calls. Arguments is JSON encoded text. Host executes external calls; do not invent results. Use CLI freely for approved data analysis and save your own code in /work.'
    result=call(run,public,json.dumps(body,ensure_ascii=False),system=system,images=paths,schema=ENVELOPE)
    save(run/'calls'/f'{round_index:03d}.json',result)
    return result
