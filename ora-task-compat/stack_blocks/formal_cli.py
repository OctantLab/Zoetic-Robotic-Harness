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
    paths=list(HERE.glob('*.py'))+[HERE/'POLICY_MANUAL.txt',HERE/'MODEL_POLICY_MANUAL.txt']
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
    system=(HERE/('MODEL_POLICY_MANUAL.txt' if tools.models_enabled else 'POLICY_MANUAL.txt')).read_text()+'\nTASK: '+json.loads((public/'task/mission.json').read_text())['task']
    if smoke and not tools.models_enabled:
        system+='\nThis run is an interface smoke check. Use real CLI Python to read all three full depth arrays and the robot URDF. Request observe, compute and one small empty-arm move of at most 5mm based on the current robot pose; then declare smoke completion. Do not grasp in this interface check.'
    elif smoke:
        system+='\nThis run is a model-tool integration check, not a stacking benchmark. Use real CLI Python to read all three full depth arrays and the robot URDF. Request observe, compute and one small empty-arm move of at most 5mm based on the current robot pose. Exercise vision_ground, vision_segment and grasp_plan on a visible block selected from current images. Inspect actual results and at least one published preview with your native image tool. Select a current candidate using its geometry and reported admission, and try grasp_execute; report rejection or the actual terminal result without claiming success from a command alone. If refused before motion, continue by replanning another visible block or suitable arm using only this run evidence. Do not finish after a single unreachable target while other visible targets remain untested. Stop this exploration after an admitted sequence or three distinct grasp attempts. Prefer reported reachable candidates; do not repeat another known-unreachable candidate on the same unchanged target. Never repeat unchanged rejected arguments. After an admitted sequence, request observe and attempt that old candidate again to verify stale-candidate refusal without motion. If all attempts are refused, perform the same stale-reference check and report the limitation without inventing a successful execution. Query submitted action IDs. Finish with an honest integration outcome; do not attempt to complete the stack.'
    system+='\nReturn the JSON report and your NEXT external tool calls. Arguments is JSON encoded text. Host executes external calls; do not invent results. Use CLI freely for approved data analysis and save your own code in /work.'
    result=call(run,public,json.dumps(body,ensure_ascii=False),system=system,images=paths,schema=ENVELOPE)
    save(run/'calls'/f'{round_index:03d}.json',result)
    return result
