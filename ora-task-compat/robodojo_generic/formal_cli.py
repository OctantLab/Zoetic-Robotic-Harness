"""Direct audited native CLI, pinned to one public run root and astra/high."""
import base64
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import uuid
from formal_io import ROOT,HERE,save,sha


_SHA_CACHE={}


def _cached_sha(path):
    p=Path(path);st=p.stat();key=(str(p),st.st_mtime_ns,st.st_size)
    digest=_SHA_CACHE.get(key)
    if digest is None:
        digest=sha(p);_SHA_CACHE[key]=digest
    return digest


def initialize_imports():
    for folder in ('work/ora-codex-cli/runtime', 'work/ora-agy-cli/runtime'):
        runtime = str(ROOT / folder)
        if runtime not in sys.path:
            sys.path.insert(0, runtime)


def _working_tree_provenance():
    """Git commit, branch, dirty status, bounded porcelain list, and working-tree content SHA-256 under work/."""
    work_dir = ROOT / 'work'
    try:
        commit = subprocess.run(['git', '-C', str(work_dir), 'rev-parse', 'HEAD'], capture_output=True, text=True, timeout=20, check=True).stdout.strip()
        branch = subprocess.run(['git', '-C', str(work_dir), 'branch', '--show-current'], capture_output=True, text=True, timeout=20, check=True).stdout.strip()
        status_raw = subprocess.run(['git', '-C', str(work_dir), 'status', '--porcelain'], capture_output=True, text=True, timeout=20, check=True).stdout
        status_lines = [line for line in status_raw.splitlines() if line]
        diff_bytes = subprocess.run(['git', '-C', str(work_dir), 'diff', '--binary', 'HEAD'], capture_output=True, timeout=20, check=True).stdout
        untracked_raw = subprocess.run(['git', '-C', str(work_dir), 'ls-files', '--others', '--exclude-standard'], capture_output=True, text=True, timeout=20, check=True).stdout
        h = hashlib.sha256()
        h.update(b'DIFF\0')
        h.update(diff_bytes)
        for rel in sorted(line for line in untracked_raw.splitlines() if line):
            h.update(b'UNTRACKED\0' + rel.encode('utf-8') + b'\0')
            fp = work_dir / rel
            if fp.is_symlink():
                h.update(b'LINK\0' + os.readlink(fp).encode('utf-8', 'replace') + b'\0')
            elif fp.is_file():
                h.update(_cached_sha(fp).encode('ascii') + b'\0')
        return {
            'git_commit': commit or None,
            'git_branch': branch or None,
            'dirty': bool(status_lines),
            'git_status_porcelain': status_lines[:200],
            'working_tree_sha256': h.hexdigest(),
        }
    except Exception:
        return {
            'git_commit': None,
            'git_branch': None,
            'dirty': None,
            'git_status_porcelain': [],
            'working_tree_sha256': None,
        }


def boundary_fingerprint(model=None):
    """Hash ONLY the runtime isolation surface (not robot/scene/kinematics/physics)."""
    paths = [HERE / 'program_tools.py', HERE / 'observation_reads.py',
             ROOT / 'work/ora-codex-cli/runtime/model_catalog.json', Path('/usr/bin/bwrap')]
    is_agy = model is not None and str(model).startswith('gemini-')
    if model is None or not is_agy:
        paths.extend((ROOT / 'work/ora-codex-cli/runtime').glob('*.py'))
        paths.append(Path('/usr/lib/chatgpt/resources/codex'))
    if model is None or is_agy:
        paths.extend((ROOT / 'work/ora-agy-cli/runtime').glob('*.py'))
        paths.append((Path.home() / '.local/bin/agy'))
    files = {str(p): _cached_sha(p) for p in sorted(set(paths)) if p.is_file()}
    digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()
    return {'boundary_fingerprint_sha256': digest, 'files': files}


def _robot_profile_asset_paths(robot_id, ET):
    """Collect URDF, mesh, and descriptor paths from robot_profile.load(robot_id) when available."""
    import robot_profile
    try:
        prof = robot_profile.load(robot_id)
    except Exception:
        return []
    paths = []
    desc = prof.get('ora_descriptor')
    if desc:
        p = Path(desc) if Path(desc).is_absolute() else (ROOT / desc)
        if p.is_file():
            paths.append(p)
    pd = prof.get('public_design') or {}
    mesh_root = pd.get('mesh_root')
    mesh_root_dir = (Path(mesh_root) if Path(mesh_root).is_absolute() else (ROOT / mesh_root)) if mesh_root else None
    def add_urdf(urdf_file):
        if not urdf_file.is_file():
            return
        paths.append(urdf_file)
        for m in ET.parse(urdf_file).findall('.//mesh'):
            fn = m.attrib.get('filename')
            if not fn:
                continue
            cand = Path(fn)
            if cand.is_absolute():
                resolved = cand.resolve()
                if resolved.is_file():
                    paths.append(resolved)
                continue
            for base in (urdf_file.parent, mesh_root_dir, ROOT):
                if base is None:
                    continue
                resolved = (base / cand).resolve()
                if resolved.is_file():
                    paths.append(resolved)
                    break
    if pd.get('urdf'):
        urdf_p = Path(pd['urdf'])
        add_urdf(urdf_p if urdf_p.is_absolute() else (ROOT / urdf_p))
    if pd.get('root'):
        rdir = Path(pd['root'])
        if not rdir.is_absolute():
            rdir = ROOT / rdir
        if rdir.is_dir():
            for name in ('robot_config.yml', 'curobo.yml'):
                if (rdir / name).is_file():
                    paths.append(rdir / name)
            for urdf_file in sorted(rdir.glob('*.urdf')):
                add_urdf(urdf_file)
    return paths


def fingerprint(robot=None):
    """Source/binary hashes for admission proofs. robot=None keeps the all-robot set;
    a robot id leaves out the other robots' asset bundles so their edits do not invalidate it."""
    import xml.etree.ElementTree as ET
    paths=list(HERE.glob('*.py'))+list(HERE.glob('*.txt'))+list((HERE/'robots').glob('*.json'))+[HERE/'robot_refined/finger-spheres.json',HERE/'robot_refined/link-spheres.json']
    for folder in ('work/ora-codex-cli/runtime','work/ora-agy-cli/runtime','work/ora-b601-pickup'):
        paths.extend((ROOT/folder).glob('*.py'))
    paths.extend((ROOT/'ORA/ora').rglob('*.py'))
    paths.extend(p for p in (ROOT/'ORA/ora/policy/tool_surfaces').rglob('*') if p.is_file())
    paths += [ROOT/'work/isaac_storage.py', ROOT/'work/storage_maintenance.py', HERE.parent/'tools/egg_anomaly_review.py',
              HERE/'zrh-collection-v1.schema.json', HERE.parent/'tools/render_review_video.py']
    paths += [ROOT/'work/ora-codex-cli/runtime'/n for n in ('run_access.py','executor.py','audit.py')]
    if robot in (None,'b601'):
        paths.extend(HERE / name for name in ('egg_contact_profile.json', 'egg_tray_contact_profile.json'))
        paths.append(ROOT/'ORA/ora/extensions/b601/descriptor.json')
        paths.extend(Path(m.attrib['filename']).resolve() for m in ET.parse(ROOT/'work/ora-b601-pickup/robot/robot.urdf').findall('.//mesh'))
        paths += [ROOT/'work/ora-b601-pickup/robot'/n for n in ('robot.urdf','b601-flat-v1.usdc','curobo.yml')]
    if robot in (None,'arx_x5'):
        x5=ROOT/'ora-runtime/robodojo-runtime/assets/Assets/Robots/x5'
        paths.append(ROOT/'ORA/ora/policy/embodiments/arx-x5/descriptor-public-geometry-v5.json')
        paths.extend((x5/m.attrib['filename']).resolve() for m in ET.parse(x5/'X5A.urdf').findall('.//mesh'))
        paths += [x5/n for n in ('X5A.urdf','robot_config.yml','curobo.yml')]
    if robot is None:
        import robot_profile
        for other in robot_profile.available():
            if other not in ('b601', 'arx_x5'):
                paths.extend(_robot_profile_asset_paths(other, ET))
    elif robot not in ('b601', 'arx_x5'):
        paths.extend(_robot_profile_asset_paths(robot, ET))
    if Path('/usr/bin/strace').is_file():paths.append(Path('/usr/bin/strace'))
    paths += [Path('/usr/lib/chatgpt/resources/codex'),Path('/usr/bin/bwrap'),
              ROOT/'work/ora-codex-cli/runtime/model_catalog.json']
    if (Path.home() / '.local/bin/agy').is_file():
        paths.append((Path.home() / '.local/bin/agy'))
    out = {str(p):_cached_sha(p) for p in sorted(set(paths))}
    out['working_tree_sha256'] = _working_tree_provenance().get('working_tree_sha256') or ''
    out['boundary_fingerprint_sha256'] = boundary_fingerprint()['boundary_fingerprint_sha256']
    return out


FINGERPRINT_FORMAT=2


def fingerprint_scope(robot=None):
    """What a stored fingerprint covers, written beside it in every proof and report (v0.4.46)."""
    return {'format':FINGERPRINT_FORMAT,'robot':robot or 'all','files':len(fingerprint(robot))}


def proof_covers(proof,robot):
    """(True, None) when the admission proof ``proof`` is valid for a launch with ``robot``; otherwise (False, reason).

    v0.4.46 (Codex review 2026-11-17, item 01): the proofs of qualify_formal and qualify_models carry the fingerprint of
    every robot (885 files on this machine), the launcher compared it for equality with the fingerprint of the selected
    robot (B601 882, ARX X5 852). The two could never be equal, so both strict entries refused their own proofs; it went
    unnoticed because the recent task runs all had the admission waived. A proof is valid for a robot when
    - every file of that robot's fingerprint is in the proof with the same hash, and
    - what else the proof lists belongs to the all-robot set (another robot's asset bundle; its hash is not compared,
      so editing another robot's assets does not invalidate this robot's proof), and
    - the proof does not say it was made for a different single robot."""
    held=proof.get('fingerprint') if isinstance(proof,dict) else None
    if not isinstance(held,dict) or not held:return False,'the proof carries no fingerprint'
    stated=(proof.get('fingerprint_scope') or {}).get('robot')
    if stated not in (None,'all',robot):return False,f'the proof was made for robot {stated}; this launch is for {robot}'
    wanted=fingerprint(robot)
    missing=sorted(p for p in wanted if p not in held);changed=sorted(p for p,h in wanted.items() if p in held and held[p]!=h)
    if missing:return False,f'{len(missing)} file(s) of robot {robot} are not in the proof (first: {missing[0]})'
    if changed:return False,f'{len(changed)} file(s) changed since the proof was made (first: {changed[0]})'
    foreign=sorted(set(held)-set(wanted)-set(fingerprint(None)))
    if foreign:return False,f'the proof lists {len(foreign)} file(s) that are no longer part of the checked set (first: {foreign[0]})'
    return True,None


CLI_RSS_LIMIT=8*1024**3
CLI_HOST_MIN_AVAILABLE=4*1024**3


def call(run,public,prompt,*,system=None,images=(),schema=None,conversation=None,round_index=None,rebuild=None):
    initialize_imports()
    from isaac_storage import ipc_directory
    from native_codex import NativeCodexSession
    scratch=run/'runtime/native-tmp';scratch.mkdir(parents=True,exist_ok=True)
    os.environ['TMPDIR']=str(scratch);tempfile.tempdir=str(scratch)
    os.environ['B601_NATIVE_IPC_ROOT']=str(ipc_directory(run.name))
    req=run/'request.json'
    request=json.loads(req.read_text()) if req.is_file() else {}
    model=request.get('model','gpt-6-astra')
    if model not in ('gpt-6-astra','gpt-6.1-terra','gpt-6.1-sol','gpt-6.2-astra','deepseek-flash','deepseek-v4-pro','gemini-4-carbon','gemini-4-neon'):raise ValueError(f'unsupported policy model {model}')
    is_agy = model in ('gemini-4-carbon','gemini-4-neon')
    job={'model':model,'reasoning_effort':'high',
        'system':system or 'Execute the requested setup checks using your real native CLI tools. Do not guess results.',
        'prompt':prompt,'images':[{'mime_type':'image/jpeg' if p.suffix=='.jpg' else 'image/png',
                                  'data_b64':base64.b64encode(p.read_bytes()).decode(),'label':p.name} for p in images],
        'episode_id':uuid.uuid4().hex,'context':None}
    if schema:job['output_schema']=schema
    if request.get('speed')=='fast' and not is_agy:job['service_tier']='fast'
    # Provider capacity refusals ("model is at capacity") are retried with the
    # same model and effort; the model is never switched. Retries stay inside
    # this one policy call (no hard model-call timeout) and are audited.
    import json as _json,time as _time
    from native_codex import NativeError
    import native_codex as _nc
    if is_agy:
        from native_agy import NativeAgySession, NativeError as AgyNativeError
        import native_agy as _na
    else:
        NativeAgySession = None
        AgyNativeError = NativeError
        _na = None
    def _install_rss_guard(mod):
        if mod is None or getattr(mod,'_generic_rss_guard',False):return
        _orig_rss=mod.process_tree_rss
        def _guarded_rss(pid,_orig=_orig_rss):
            rss=_orig(pid)
            try:avail=int(next(l for l in open('/proc/meminfo') if l.startswith('MemAvailable')).split()[1])*1024
            except Exception:avail=1<<62
            if avail<CLI_HOST_MIN_AVAILABLE or rss>CLI_RSS_LIMIT:return max(rss,4*1024**3+1)
            return min(rss,4*1024**3)
        mod.process_tree_rss=_guarded_rss;mod._generic_rss_guard=True
    # Generic harness only (shared runtime default unchanged): the 4 GiB
    # per-call CLI tree limit becomes 8 GiB, plus a host guard that stops
    # the call if system MemAvailable drops below 4 GiB.
    _install_rss_guard(_nc)
    _install_rss_guard(_na)
    guard=run/'cli-memory-guard.json'
    if not guard.exists():save(guard,{'cli_tree_rss_limit_bytes':CLI_RSS_LIMIT,'host_min_available_bytes':CLI_HOST_MIN_AVAILABLE,
        'previous_limit_bytes':4*1024**3,'changed':'2026-11-05 user decision A','scope':'generic harness only'})
    delays=(30,60,120,180,300,300,300,300)
    memory_retries=0;start_retries=0
    import budget,memory_modes
    # v0.4.21: the prompt of a continued conversation leaves out the tool list and the digest of earlier rounds. When a
    # failed attempt costs the conversation itself (no copy to roll back to), the retry starts a new conversation and must
    # be sent the full input again, with the notice that the conversation was restarted. rebuild() returns that input.
    built_for_continued=conversation is not None and conversation.continued()
    def resend_in_full(job):
        nonlocal images
        if not (built_for_continued and rebuild is not None and not conversation.continued()):return job,False
        system2,prompt2,images2=rebuild()
        images=images2
        return dict(job,system=system2,prompt=prompt2,images=[{'mime_type':'image/jpeg' if p.suffix=='.jpg' else 'image/png',
            'data_b64':base64.b64encode(p.read_bytes()).decode(),'label':p.name} for p in images2]),True
    def _attempt_budget_exhausted(before_audits,new_events,exc):
        if 'session_budget_exhausted' in str(exc):return True
        audit_dir=run/'private-cli-audit'
        if audit_dir.is_dir():
            for sess_dir in sorted(set(audit_dir.iterdir())-before_audits):
                ev_path=sess_dir/'events.jsonl'
                if not ev_path.is_file():continue
                for line in ev_path.read_text(errors='replace').splitlines():
                    try:ev=json.loads(line)
                    except ValueError:continue
                    if ev.get('kind')=='native_gateway_denied':
                        blob=sess_dir/'blobs'/ev.get('blob',{}).get('sha256','')
                        if blob.is_file() and 'session_budget_exhausted' in blob.read_text(errors='replace'):return True
        return any('session_request_limit' in p.read_text(errors='replace')[-4000:] for p in new_events)
    with memory_modes.WorkspaceSnapshot(run,public) as ws_snapshot:
        for attempt in range(len(delays)+4):
            started=_time.monotonic()
            hist_dir=public/'history';audit_dir=run/'private-cli-audit'
            before_events={p:p.stat().st_mtime_ns for p in hist_dir.glob('native-*-cli-events.jsonl')} if hist_dir.is_dir() else {}
            before_audits=set(audit_dir.iterdir()) if audit_dir.is_dir() else set()
            try:
                # Single-run memory (memory_modes.Conversation): the call continues this run's CLI conversation. A voided or
                # failed attempt is rolled back to the state after the last finished round before the retry.
                if conversation is not None:job=dict(job,conversation=conversation.request())
                from observation_reads import ObservationReadTrace
                image_aliases = [(f'/workspace/approved-image-{i}.' + ('jpg' if p.suffix == '.jpg' else 'png'), p)
                                 for i, p in enumerate(images)]
                read_trace = ObservationReadTrace(run, round_index, 'native_cli_strace',
                                                  public_prefix='/observations', images=image_aliases)
                session_cls = NativeAgySession if is_agy else NativeCodexSession
                try:result=session_cls(audit_dir,run_root=public,read_trace=read_trace).run(job)
                except BaseException:
                    ws_snapshot.restore()
                    if conversation is not None:conversation.restore()
                    raise
                if conversation is not None:conversation.update(result.message,round_index);conversation.sanitize();conversation.checkpoint()
                return {'output':result.output,'message':result.message}
            except (NativeError, AgyNativeError) as exc:
                # The CLI process-tree limit is kept; an over-limit analysis voids that call and rolls back /work and /memory,
                # retrying up to 2 times without crediting back thinking time.
                job,resent=resend_in_full(job)
                if resent:built_for_continued=False
                if 'native_physical_memory_limit' in str(exc):
                    if memory_retries>=2:raise
                    memory_retries+=1
                    with (run/'model-memory-limit-retries.jsonl').open('a') as f:
                        f.write(_json.dumps({'retry':memory_retries,'failed_at':_time.time(),'attempt_seconds':_time.monotonic()-started,
                            'limit':'8 GiB CLI tree RSS or host MemAvailable < 4 GiB'})+'\n')
                    _notice='\nNOTICE: your previous CLI analysis in this round was stopped by the CLI memory guard (CLI over 8 GiB, or host memory ran low) and its results (/work, /memory) were discarded. Keep CLI processing within memory (for example downsample depth or process in chunks).'
                    # In a continuous conversation the system text must stay the same in every round (it is the cached start of
                    # the conversation), so the notice goes into the prompt instead.
                    job=dict(job,episode_id=uuid.uuid4().hex,**({'system':job['system']+_notice} if conversation is None else {'prompt':job['prompt']+_notice}))
                    continue
                after_events=sorted(hist_dir.glob('native-*-cli-events.jsonl'),key=lambda p:p.stat().st_mtime) if hist_dir.is_dir() else []
                new_events=[p for p in after_events if before_events.get(p)!=p.stat().st_mtime_ns]
                cap_tokens=('at capacity','RESOURCE_EXHAUSTED','Error 429','Error 503','model_at_capacity','server_is_overloaded')
                cap_event=next((p for p in reversed(new_events) if any(tok in p.read_text(errors='replace')[-4000:] for tok in cap_tokens)),None)
                if cap_event is None:
                    exhausted=_attempt_budget_exhausted(before_audits,new_events,exc)
                    if start_retries>=1:raise
                    start_retries+=1
                    attempt_s=_time.monotonic()-started
                    entry={'retry':start_retries,'failed_at':_time.time(),'attempt_seconds':attempt_s,'error':str(exc)[:200]}
                    if exhausted:entry['reason']='session_budget_exhausted'
                    with (run/'model-cli-failure-retries.jsonl').open('a') as f:
                        f.write(_json.dumps(entry)+'\n')
                    if not exhausted:
                        budget.credit(attempt_s,'cli_attempt_failed_and_retried')
                    job=dict(job,episode_id=uuid.uuid4().hex)
                    continue
                if attempt>=len(delays):raise
                wait_s=delays[min(attempt,len(delays)-1)]
                with (run/'model-capacity-retries.jsonl').open('a') as f:
                    f.write(_json.dumps({'attempt':attempt+1,'failed_at':_time.time(),'attempt_seconds':_time.monotonic()-started,
                        'wait_s':wait_s,'model':job['model'],'effort':job['reasoning_effort'],'service_tier':job.get('service_tier'),
                        'events_file':cap_event.name,'reason':'provider reported selected model at capacity'})+'\n')
                _time.sleep(wait_s)
                budget.credit(_time.monotonic()-started,'provider_at_capacity_backoff')


def todos_note():
    """v0.4.23 (Codex review R2): the advice in this note is under the clean switch like every other advice text. What the
    tool exports (including the task definition source) is a property of the mode and is the same in both text modes."""
    from prompt_mode import guide
    return ('scene_read_all gives you the complete simulator description of the scene'+guide(': call it once early')+'. It writes the scene USD, every '
    'object mesh (metres, object frame), physics properties, the layout and asset documents and the task definition source to /task/scene_read_all/ '
    'and returns measured mesh sizes and current world extents per object. The sizes in asset metadata (scene_read geometry / physics_size) are not always '
    'the real mesh size; when they differ, the measured mesh values are the real ones.'+guide(' Use the meshes to choose grasp points, working faces of tools, '
    'hole and slot positions and clearances, and the task definition to know exactly what the end state must satisfy.'))


def line_motion_note(atomic=False):
  from prompt_mode import guide
  composite_clause=('carry_to, the lift in grasp_and_verify and the first part of the descent in place_and_release are each one such straight move at reduced speed. '
                    if not atomic else '')
  return ('Single-arm move_pose / move_to / rotate_wrist / rotate_pitch move the controlled frame on a straight line from the current pose to the target '
    '(orientation turns at a constant rate along the way), so the hand never swings below or beside that segment. The result carries line_motion: '
    'planned_fraction (how much of the segment has a continuous arm configuration), blocked (what stops the rest: joint_branch_change names the joint '
    'that would have to jump and how close it is to its limit; self_collision_path / inter_arm_collision_path name the links), end_joint_margin, and executed. '
    'When only part of the segment can be done, that part is executed (failure_code line_partial:<reason>) and the arm stops there'
    +guide(': read the pose reached and continue from it, for example with a different wrist orientation or through an intermediate pose')
    +'. line_blocked:<reason> means nothing moved. '
    'With open jaws a blocked segment is retried with the gripper turned 180 degrees about its approach axis (same jaw line, path "turned_180"); the reported '
    'orientation then differs from your request by that half turn. controller_stalled means the arm stopped moving before the end of the segment (contact or load). '
    +composite_clause+
    'This screen covers the robot only (itself and the other arm): nothing checks the table, scene objects or a held object for you'
    +guide(', so choose segments that are clear')+'.')


ENVELOPE={'type':'object','properties':{'report':{'type':'object','properties':
    {k:{'type':'string'} for k in ('observation','judgement','uncertainty','needed_information','next_action','verification','previous_result')},
    'required':['observation','judgement','uncertainty','needed_information','next_action','verification','previous_result'],
    'additionalProperties':False},'tool_calls':{'type':'array','items':{'type':'object',
    'properties':{'name':{'type':'string'},'arguments':{'type':'string'}},'required':['name','arguments'],'additionalProperties':False}}},
    'required':['report','tool_calls'],'additionalProperties':False}

# Report with three more fields (user 2026-11-15, wording approved by the user that day; default on since v0.4.30 by the
# user's decision of the same day, --no-self-check-report turns it off): so that every
# round names what it acts on, the state of that thing, and whether the model's own criterion of the round before was met.
# The criterion is the one the model wrote itself under verification; nothing here is a scoring or completion condition.
SELF_CHECK_FIELDS=(('target','The object or place this step acts on, in a few words.'),
    ('target_state',"Its state now, as far as this round's observation shows (where it is relative to the robot or to other objects, held or not, upright or not). Write unknown for what you cannot tell."),
    ('previous_step_check','Whether the verification criterion you wrote last round was met: met, partly, not_met or cannot_tell, followed by the observation or action IDs you base it on. Write none in the first round.'))


def envelope(config=None):
    """Reply format of a round. Switch off (or a config without the key) = the seven-field format of v0.4.26, unchanged."""
    if not (config or {}).get('self_check_report'):return ENVELOPE
    import copy;schema=copy.deepcopy(ENVELOPE);report=schema['properties']['report']
    for name,text in SELF_CHECK_FIELDS:report['properties'][name]={'type':'string','description':text};report['required'].append(name)
    return schema


def self_check_note():
    return 'The report has three more fields. '+' '.join(f'{name}: {text}' for name,text in SELF_CHECK_FIELDS)


def tool_entry(entry):
    """(name, arguments, problem) of one item of the reply's tool_calls. problem is None for a well-formed item
    ({"name": str, "arguments": JSON text}); otherwise it says what is wrong and the item must not be run (v0.4.21:
    until v0.4.20 an item such as {} or 42 raised outside the per-tool handling and ended the whole task run)."""
    if not isinstance(entry,dict):return '(malformed)',entry,'a tool call must be an object with "name" and "arguments"'
    name=entry.get('name');arguments=entry.get('arguments')
    if not isinstance(name,str) or not name:return '(malformed)',arguments,'tool call without a "name" string'
    if 'arguments' not in entry:return name,None,'tool call without "arguments" (a JSON string, "{}" when there are none)'
    return name,arguments,None


def policy_input(run,publisher,tools,round_index,feedback,smoke=False,context=None,conversation=None):
    """What the host sends the model for one round: (system text, body, image paths). conversation=None is the layout used
    since v0.4.3; with a conversation (single-run memory) the digest of earlier rounds is left out and, once the
    conversation exists, the tool list is not repeated."""
    packet=publisher.current;public=publisher.public
    paths=[public/packet['cameras'][c]['files']['rgb']['path'].lstrip('/') for c in packet['cameras']]
    body={'round':round_index,'latest_observation':packet,'previous_tool_results':feedback,
          'available_tools':tools.definitions(),'history_index':'/history/index.json'}
    if context:body.update(context)
    if conversation is not None:
        if conversation.continued():
            body.pop('earlier_rounds',None);body.pop('available_tools',None);body.pop('history_index',None)
            body['unchanged']='manual, task and tool list are at the start of this conversation and still apply'
        elif round_index>0:
            # The conversation of this run could not be continued (see memory-events.jsonl): this round starts a new one, so it
            # gets the digest of earlier rounds and the tool list like a run without memory, and is told why.
            body['conversation_restarted']='the earlier conversation of this task run could not be continued; what happened before is summarised in earlier_rounds and recorded under /history'
        else:body.pop('earlier_rounds',None)
    profile=tools.profile;manual=lambda name:profile.manual(name,tools.toolset)
    system=manual('MODEL_POLICY_MANUAL.txt' if tools.models_enabled else 'POLICY_MANUAL.txt')+'\nTASK: '+json.loads((public/'task/mission.json').read_text())['task']
    if smoke and not tools.models_enabled:
        # v0.4.32 (Codex review F11): with --no-depth there is no depth array to read.
        system+='\nThis run is an interface smoke check. Use real CLI Python to read '+('all three full depth arrays' if tools.session.config.get('depth_camera') is not False else 'all three RGB images and their calibration files')+' and the robot URDF. Request observe, compute and one small empty-arm move of at most 5mm based on the current robot pose; then declare smoke completion. Do not grasp in this interface check.'
    elif smoke:
        system+='\nThis run is a model-tool integration check, not a stacking benchmark. Use real CLI Python to read all three full depth arrays and the robot URDF. Request observe, compute and one small empty-arm move of at most 5mm based on the current robot pose. Exercise vision_ground, vision_segment and grasp_plan on a visible block selected from current images. Inspect actual results and at least one published preview with your native image tool. Select a current candidate using its geometry and reported admission, and try grasp_execute; report rejection or the actual terminal result without claiming success from a command alone. If refused before motion, continue by replanning another visible block or suitable arm using only this run evidence. Do not finish after a single unreachable target while other visible targets remain untested. Stop this exploration after an admitted sequence or three distinct grasp attempts. Prefer reported reachable candidates; do not repeat another known-unreachable candidate on the same unchanged target. Never repeat unchanged rejected arguments. After an admitted sequence, request observe and attempt that old candidate again to verify stale-candidate refusal without motion. If all attempts are refused, perform the same stale-reference check and report the limitation without inventing a successful execution. Query submitted action IDs. Finish with an honest integration outcome; do not attempt to complete the stack.'
    if tools.session.config.get('thin_object_tools'):system+='\n'+manual('THIN_OBJECT_MANUAL.txt')
    elif tools.session.config.get('reach_map_tool'):system+='\n'+manual('REACH_MANUAL.txt')
    if tools.session.config.get('privileged_scene_info'):system+='\n'+manual('PRIVILEGED_MANUAL.txt')
    if tools.session.config.get('scene_truth_todos'):system+='\n'+todos_note()
    if tools.session.config.get('depth_camera') is False:system+='\n'+manual('NO_DEPTH_MANUAL.txt')
    if tools.session.config.get('grasp_journal'):system+='\n'+manual('GRASP_JOURNAL_MANUAL.txt')
    if tools.session.config.get('spatial_guidance'):
        import spatial_guidance;system+='\n'+spatial_guidance.for_tools(tools)   # v0.4.40: --spatial-guidance
    skill_mode=getattr(tools,'skill_mode',None) or tools.session.config.get('skill_mode') or 'legacy_composite'
    is_atomic=skill_mode=='atomic'
    if tools.toolset=='composite':
        import composite_tools;system+='\n'+composite_tools.notes({d['name'] for d in tools.definitions()},line=bool(tools.session.config.get('line_motion')),atomic=is_atomic)
        if tools.session.config.get('line_motion'):
            system+='\n'+line_motion_note(atomic=is_atomic)
        if tools.session.config.get('program_tool'):
            import program_tools;system+='\n'+program_tools.notes(atomic=is_atomic)
        if is_atomic:
            system+='\nRead-only Python helper functions for closed-loop atomic motions are mounted at /lib/skills.py (inspectable in the sandbox and importable inside run_program).'
        # Measured characteristics of this robot (sensor statistics and their validity range only; v0.3.1).
        # User decision 2026-12-01: kept by default, switched off under --clean (无操作建议模式).
        import prompt_mode as _pm
        if tools.profile.get('calibration_notes') and not _pm.CLEAN and not tools.session.config.get('clean_prompts'):
            system+='\n'+' '.join(tools.profile['calibration_notes'])
    import limits;system+='\n'+limits.sentence(tools.session)
    if tools.session.config.get('protocol_notes'):
        import protocol_notes;note=protocol_notes.text(tools.session.config['task'])
        if note:system+='\n'+note
    if context:
        import os as _os
        model=json.loads((run/'request.json').read_text()).get('model','') if (run/'request.json').is_file() else ''
        limit=60 if model.startswith('deepseek') else 24
        lead=('\nEach prompt carries run_status (round, time and simulation ticks used and allowed) and earlier_rounds, a digest of what you decided and '
            'which tools ran with which outcome in every earlier round of this run; previous_tool_results holds the full results of the last round only, '
            'and the full record of every round is under /history. ') if conversation is None else (
            '\nThis task run is one continuous conversation: everything from the earlier rounds (what you were sent, the commands you ran and their output, your replies) '
            'is above in this conversation, and the full record of every round is also under /history (if a prompt carries conversation_restarted, the conversation had to be started again and that prompt has a digest instead). Each prompt carries run_status (round, time and simulation ticks '
            'used and allowed) and previous_tool_results, the full results of the tools you requested in the last round. After the first round the manual and the tool list '
            'are not sent again; they do not change. ')
        from prompt_mode import guide
        system+=(lead+'Files you wrote to /work and exports under /task stay there'+guide(': do not repeat a query or an export '
            'whose answer you already have')+f'. Inside one round you have at most {limit} model requests (every shell command you run costs one); when they are used up the round '
            'is lost'+guide(', so keep the analysis of one round short and return the JSON reply')+'. The robot tools are NOT functions of your CLI: you request them only through '
            'tool_calls in your JSON reply, and the host runs them after the round.')
    if tools.session.config.get('self_check_report'):system+='\n'+self_check_note()
    import round_rules;system=round_rules.manual_text(system,bool(tools.session.config.get('tell_policy_time')))   # v0.4.31
    system+='\nReturn the JSON report and your NEXT external tool calls. Arguments is JSON encoded text. Host executes external calls; do not invent results. Use CLI freely for approved data analysis and save your own code in /work.'
    return system,body,paths


def policy_call(run,publisher,tools,round_index,feedback,smoke=False,context=None,conversation=None):
    system,body,paths=policy_input(run,publisher,tools,round_index,feedback,smoke,context,conversation);public=publisher.public
    def rebuild():
        system2,body2,paths2=policy_input(run,publisher,tools,round_index,feedback,smoke,context,conversation)
        return system2,json.dumps(body2,ensure_ascii=False),paths2
    result=call(run,public,json.dumps(body,ensure_ascii=False),system=system,images=paths,schema=envelope(tools.session.config),conversation=conversation,round_index=round_index,rebuild=rebuild)
    save(run/'calls'/f'{round_index:03d}.json',result)
    return result
