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


def fingerprint(robot=None):
    """Source/binary hashes for admission proofs. robot=None keeps the v0.2 set (everything);
    a robot id leaves out the other robots' asset bundles so their edits do not invalidate it."""
    paths=list(HERE.glob('*.py'))+list(HERE.glob('*.txt'))+list((HERE/'robots').glob('*.json'))+[HERE/'robot_refined/finger-spheres.json',HERE/'robot_refined/link-spheres.json']
    for folder in ('work/ora-codex-cli/runtime','work/ora-b601-pickup'):
        paths.extend((ROOT/folder).glob('*.py'))
    paths.extend((ROOT/'ORA/ora').rglob('*.py'))
    paths.extend(p for p in (ROOT/'ORA/ora/policy/tool_surfaces').rglob('*') if p.is_file())
    paths += [ROOT/'work/b601-vision-control'/n for n in ('run_access.py','executor.py')]
    if robot in (None,'b601'):
        import xml.etree.ElementTree as ET
        paths.extend(Path(m.attrib['filename']).resolve() for m in ET.parse(ROOT/'work/ora-b601-pickup/robot/robot.urdf').findall('.//mesh'))
        paths += [ROOT/'work/ora-b601-pickup/robot'/n for n in ('robot.urdf','b601-flat-v1.usdc','curobo.yml')]
    if robot in (None,'arx_x5'):
        x5=ROOT/'ora-runtime/robodojo-runtime/assets/Assets/Robots/x5'
        paths += [x5/n for n in ('X5A.urdf','robot_config.yml','curobo.yml')]
    paths += [Path('/usr/lib/chatgpt/resources/codex'),Path('/usr/bin/bwrap'),
              ROOT/'work/ora-codex-cli/runtime/model_catalog.json']
    return {str(p):sha(p) for p in sorted(set(paths))}


CLI_RSS_LIMIT=8*1024**3
CLI_HOST_MIN_AVAILABLE=4*1024**3


def call(run,public,prompt,*,system=None,images=(),schema=None):
    initialize_imports()
    from isaac_storage import ipc_directory
    from native_codex import NativeCodexSession
    scratch=run/'runtime/native-tmp';scratch.mkdir(parents=True,exist_ok=True)
    os.environ['TMPDIR']=str(scratch);tempfile.tempdir=str(scratch)
    os.environ['B601_NATIVE_IPC_ROOT']=str(ipc_directory(run.name))
    req=run/'request.json'
    request=json.loads(req.read_text()) if req.is_file() else {}
    model=request.get('model','gpt-6-astra')
    if model not in ('gpt-6-astra','gpt-6.1-terra','gpt-6.1-sol'):raise ValueError(f'unsupported policy model {model}')
    job={'model':model,'reasoning_effort':'high',
        'system':system or 'Execute the requested setup checks using your real native CLI tools. Do not guess results.',
        'prompt':prompt,'images':[{'mime_type':'image/jpeg' if p.suffix=='.jpg' else 'image/png',
                                  'data_b64':base64.b64encode(p.read_bytes()).decode(),'label':p.name} for p in images],
        'episode_id':uuid.uuid4().hex,'context':None}
    if schema:job['output_schema']=schema
    if request.get('speed')=='fast':job['service_tier']='fast'
    # Provider capacity refusals ("model is at capacity") are retried with the
    # same model and effort; the model is never switched. Retries stay inside
    # this one policy call (no hard model-call timeout) and are audited.
    import json as _json,time as _time
    from native_codex import NativeError
    import native_codex as _nc
    if not getattr(_nc,'_generic_rss_guard',False):
        # Generic harness only (shared runtime default unchanged): the 4 GiB
        # per-call CLI tree limit becomes 8 GiB, plus a host guard that stops
        # the call if system MemAvailable drops below 4 GiB.
        _orig_rss=_nc.process_tree_rss
        def _guarded_rss(pid,_orig=_orig_rss):
            rss=_orig(pid)
            try:avail=int(next(l for l in open('/proc/meminfo') if l.startswith('MemAvailable')).split()[1])*1024
            except Exception:avail=1<<62
            if avail<CLI_HOST_MIN_AVAILABLE or rss>CLI_RSS_LIMIT:return max(rss,4*1024**3+1)
            return min(rss,4*1024**3)
        _nc.process_tree_rss=_guarded_rss;_nc._generic_rss_guard=True
        guard=run/'cli-memory-guard.json'
        if not guard.exists():save(guard,{'cli_tree_rss_limit_bytes':CLI_RSS_LIMIT,'host_min_available_bytes':CLI_HOST_MIN_AVAILABLE,
            'previous_limit_bytes':4*1024**3,'changed':'2026-11-05 user decision A','scope':'generic harness only'})
    delays=(30,60,120,180,300,300,300,300)
    memory_retries=0;start_retries=0
    import budget
    for attempt in range(len(delays)+4):
        started=_time.time()
        try:
            result=NativeCodexSession(run/'private-cli-audit',run_root=public).run(job)
            return {'output':result.output,'message':result.message}
        except NativeError as exc:
            # The 4 GiB CLI process-tree limit is kept; an over-limit analysis
            # voids that call and the same round is retried with a notice.
            if 'native_physical_memory_limit' in str(exc) and memory_retries<2:
                memory_retries+=1
                with (run/'model-memory-limit-retries.jsonl').open('a') as f:
                    f.write(_json.dumps({'retry':memory_retries,'failed_at':_time.time(),'attempt_seconds':_time.time()-started,
                        'limit':'8 GiB CLI tree RSS or host MemAvailable < 4 GiB'})+'\n')
                budget.credit(_time.time()-started,'cli_attempt_voided_by_memory_guard')
                job=dict(job,episode_id=uuid.uuid4().hex,system=job['system']+'\nNOTICE: your previous CLI analysis in this round was stopped by the CLI memory guard (CLI over 8 GiB, or host memory ran low) and its results were discarded. Keep CLI processing within memory (for example downsample depth or process in chunks).')
                continue
            events=sorted((public/'history').glob('native-*-cli-events.jsonl'),key=lambda p:p.stat().st_mtime)
            text=events[-1].read_text(errors='replace')[-4000:] if events else ''
            if 'at capacity' not in text:
                # A CLI start/transport failure is retried once with a fresh session; the failed attempt is not the policy's time.
                if start_retries>=1:raise
                start_retries+=1
                with (run/'model-cli-failure-retries.jsonl').open('a') as f:
                    f.write(_json.dumps({'retry':start_retries,'failed_at':_time.time(),'attempt_seconds':_time.time()-started,'error':str(exc)[:200]})+'\n')
                budget.credit(_time.time()-started,'cli_attempt_failed_and_retried')
                job=dict(job,episode_id=uuid.uuid4().hex)
                continue
            if attempt>=len(delays):raise
            with (run/'model-capacity-retries.jsonl').open('a') as f:
                f.write(_json.dumps({'attempt':attempt+1,'failed_at':_time.time(),'attempt_seconds':_time.time()-started,
                    'wait_s':delays[min(attempt,len(delays)-1)],'model':job['model'],'effort':job['reasoning_effort'],'service_tier':job.get('service_tier'),
                    'events_file':events[-1].name,'reason':'provider reported selected model at capacity'})+'\n')
            budget.credit(_time.time()-started+delays[min(attempt,len(delays)-1)],'provider_at_capacity_backoff')
            _time.sleep(delays[min(attempt,len(delays)-1)])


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
    profile=tools.profile;manual=lambda name:profile.manual(name,tools.toolset)
    system=manual('MODEL_POLICY_MANUAL.txt' if tools.models_enabled else 'POLICY_MANUAL.txt')+'\nTASK: '+json.loads((public/'task/mission.json').read_text())['task']
    if smoke and not tools.models_enabled:
        system+='\nThis run is an interface smoke check. Use real CLI Python to read all three full depth arrays and the robot URDF. Request observe, compute and one small empty-arm move of at most 5mm based on the current robot pose; then declare smoke completion. Do not grasp in this interface check.'
    elif smoke:
        system+='\nThis run is a model-tool integration check, not a stacking benchmark. Use real CLI Python to read all three full depth arrays and the robot URDF. Request observe, compute and one small empty-arm move of at most 5mm based on the current robot pose. Exercise vision_ground, vision_segment and grasp_plan on a visible block selected from current images. Inspect actual results and at least one published preview with your native image tool. Select a current candidate using its geometry and reported admission, and try grasp_execute; report rejection or the actual terminal result without claiming success from a command alone. If refused before motion, continue by replanning another visible block or suitable arm using only this run evidence. Do not finish after a single unreachable target while other visible targets remain untested. Stop this exploration after an admitted sequence or three distinct grasp attempts. Prefer reported reachable candidates; do not repeat another known-unreachable candidate on the same unchanged target. Never repeat unchanged rejected arguments. After an admitted sequence, request observe and attempt that old candidate again to verify stale-candidate refusal without motion. If all attempts are refused, perform the same stale-reference check and report the limitation without inventing a successful execution. Query submitted action IDs. Finish with an honest integration outcome; do not attempt to complete the stack.'
    if tools.session.config.get('thin_object_tools'):system+='\n'+manual('THIN_OBJECT_MANUAL.txt')
    elif tools.session.config.get('reach_map_tool'):system+='\n'+manual('REACH_MANUAL.txt')
    if tools.session.config.get('privileged_scene_info'):system+='\n'+manual('PRIVILEGED_MANUAL.txt')
    if tools.session.config.get('depth_camera') is False:system+='\n'+manual('NO_DEPTH_MANUAL.txt')
    if tools.session.config.get('grasp_journal'):system+='\n'+manual('GRASP_JOURNAL_MANUAL.txt')
    if tools.toolset=='composite':
        import composite_tools;system+='\n'+composite_tools.notes({d['name'] for d in tools.definitions()})
        # Measured characteristics of this robot (sensor statistics and their validity range only; v0.3.1).
        if tools.profile.get('calibration_notes'):system+='\n'+' '.join(tools.profile['calibration_notes'])
    if tools.session.config.get('protocol_notes'):
        import protocol_notes;note=protocol_notes.text(tools.session.config['task'])
        if note:system+='\n'+note
    system+='\nReturn the JSON report and your NEXT external tool calls. Arguments is JSON encoded text. Host executes external calls; do not invent results. Use CLI freely for approved data analysis and save your own code in /work.'
    result=call(run,public,json.dumps(body,ensure_ascii=False),system=system,images=paths,schema=ENVELOPE)
    save(run/'calls'/f'{round_index:03d}.json',result)
    return result
