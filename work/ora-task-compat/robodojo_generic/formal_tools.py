"""Run-configured task tools with isolated model processes and public feedback."""
from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path
import time as _time
import uuid
from formal_io import HERE, ROOT, save, sha, public_feedback, read_artifact


def _atomic_write_text(path, text, *, mode=0o644):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.' + path.name + '.' + uuid.uuid4().hex[:8] + '.tmp')
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path

ALLOWED = frozenset(('observe','mark_point','geometry_query','compute','move_pose','move_to',
    'rotate_wrist','rotate_pitch','recover_pose','wait_ticks','set_gripper','align_plan','report_issue'))
DISABLED = frozenset(('vision_ground','vision_segment','grasp_plan','grasp_execute','check_task',
                      'place_plan','place_execute','place_resume'))
DEPTH_TOOLS=frozenset(('mark_point','geometry_query','align_plan'))
MODEL_TOOLS=frozenset(('vision_ground','vision_segment','grasp_plan','grasp_execute'))
VISUAL_TOOLS=frozenset(('observe','mark_point','geometry_query','align_plan','vision_ground','vision_segment','grasp_plan','grasp_execute','surface_pinch'))
DESCRIPTIONS={
    'vision_ground':'Ground a visible object description with SAM3 in this run current camera image. Returns estimated masks, target references and previews, not semantic truth.',
    'vision_segment':'Query SAM3 masks with image pixel points in this run current RGB-D. Each point is independent. Inspect alternatives and current previews; masks are estimates.',
    'grasp_plan':'Generate Contact-GraspNet proposals from the current target RGB-D, plus generic geometry proposals. Compile to {{ROBOT}} {{LINK}} with manufacturer limits. Inspect complete poses and previews. A candidate is not a grasp success or continuous collision certificate. Actions invalidate candidates.',
    'grasp_execute':'Submit one current candidate through {{ROBOT}} clearance, IK and the current run action channel. Opens first, approaches, closes and probes lift. Query measured terminal results and verify retention visually. A stale candidate must be replanned; a failed/partial action is not success.',
    'mark_point':'Back-project named pixels using the current observation depth and calibration. Returns estimated world points, not object truth.',
    'geometry_query':'Project world points or back-project pixels/regions using this run RGB-D and calibration. Results are observation-derived estimates.',
    'compute':'Pure numeric Python using supplied numbers, np and Rotation. No file, network, process or import access. At most 24 straight-line statements; returns numeric outputs.',
    'move_pose':'Command sparse arm poses using the stated modes and fields. Uses robot IK and collision screening; inspect actual execution feedback. No full-scene or carried-object clearance certificate.',
    'move_to':'Translate selected controlled points to world positions while holding current orientations. Inspect actual execution feedback.',
    'rotate_wrist':'Rotate selected wrist joints by signed degrees; inspect actual execution feedback.',
    'rotate_pitch':'Rotate selected controlled frames by the requested pitch; inspect actual execution feedback.',
    'recover_pose':'Return selected arms to their own current-run previous or initial joint state. Does not reset objects.',
    'wait_ticks':'Advance the physics for the requested control ticks while holding current commands. One tick is 40 ms simulated time.',
    'set_gripper':'Open or close selected grippers. Commands, measured finger positions and contact estimates are distinct. This cannot establish a grasp.',
    'report_issue':'Record a current-run interface issue locally.'}

CLEAN_PHRASES=(('; inspect actual execution feedback',''),(' Inspect actual execution feedback.',''),
    (' Inspect alternatives and current previews;',' Masks are estimates.'),(' masks are estimates.',''),
    (' Inspect complete poses and previews.',''),(' Query measured terminal results and verify retention visually.',''),
    ('; use only after its current orientation is already suitable',''),
    ('; use rotate_pitch, rotate_wrist or move_pose before this call when orientation must change',''))


def mounting_origin(session,arm):
    """The arm's IK planner origin in the episode frame, from the robot's own mount pose (T2 step 10: the backend's kinematics handle)."""
    return session.backend.kinematics().base_origin(arm)


def definition(name,description,properties,required=()):
    return {'name':name,'description':description,'inputSchema':{'type':'object','properties':properties,
            'required':list(required),'additionalProperties':False}}


class TaskTools:
    skill_mode='legacy_composite'
    _lazy_publish_depth=0
    _lazy_dirty=False
    _lazy_feedback=None

    def __init__(self,run,publisher,session,channel):
        from storage_compute import install as bind_compute
        bind_compute(run)
        import robot_profile,pinch_tools,ora_tool_runtime
        from composite_tools import is_composite
        from tool_registry import ToolRegistry
        self.profile=robot_profile.load(session.config.get('robot'))
        self.toolset='composite' if is_composite(session.config) else 'classic'
        self.skill_mode=session.config.get('skill_mode') or 'legacy_composite'
        self._lazy_publish_depth=0;self._lazy_dirty=False;self._lazy_feedback=None
        pinch_tools.FINGERTIP_M=self.profile.fingertip
        self.run,self.publisher,self.session,self.channel=run,publisher,session,channel
        self.models_enabled=session.config.get('model_backends')=='isolated'
        allowed=ALLOWED | MODEL_TOOLS if self.models_enabled else ALLOWED
        # RGB-only run: every tool that reads the depth image is withdrawn (since v0.4.26 the host does not store depth either).
        if session.config.get('depth_camera') is False:allowed=allowed-DEPTH_TOOLS
        self.control=run/'control';self.control.mkdir()
        self.store=ora_tool_runtime.policy_state_store(run,session.config['task'])
        # The manual is rendered for this robot and tool set; the template files hold {{TOKENS}}.
        self.manual_name='MODEL_POLICY_MANUAL.txt' if self.models_enabled else 'POLICY_MANUAL.txt'
        rendered=run/'rendered-manual.txt';_atomic_write_text(rendered,self.profile.manual(self.manual_name,self.toolset))
        # T2 step 13: ORA's tool runtime comes from one adapter; the tool layer does not import or patch ORA's tool modules.
        self.runtime=ora_tool_runtime.build(run=run,session=session,profile=self.profile,allowed=allowed,models_enabled=self.models_enabled,
            control=self.control,store=self.store,manual_path=rendered,base_origin=lambda arm:mounting_origin(session,arm))
        # T2 step 13: every offered tool is a row of the registry (definition, source, handler), in the order the list was built before.
        registry=self.registry=ToolRegistry()
        registry.add(self.runtime.definitions(),'ora_runtime')
        registry.add([definition('artifact_read','Read an approved sandbox text file or inspect full-depth NPZ metadata. CLI can read full arrays directly.',
                {'path':{'type':'string'}},['path'])],'harness',self._artifact_read)
        registry.add([definition('finish_episode','Declare that you want to stop. This does not evaluate or confirm task success.',
                {'declaration':{'type':'string'},'reason':{'type':'string'}},['declaration','reason'])],'harness',self._finish_episode)
        registry.add([definition('action_query','Read the recorded state of one command issued in this run.',
                {'action_id':{'type':'string'}},['action_id'])],'harness',self._action_query)
        registry.add([definition('action_cancel','Request cancellation of a queued or running command; completed commands remain unchanged.',
                {'action_id':{'type':'string'}},['action_id'])],'harness',self._action_cancel)
        for d in registry.definitions():
            if d['name'] in DESCRIPTIONS:d['description']=self.profile.render(DESCRIPTIONS[d['name']])
        # Clean mode: advice inside tool descriptions (ours above, and the upstream field texts) is left out; see prompt_mode.py.
        import prompt_mode;registry.rewrite(lambda definitions:prompt_mode.strip(definitions,CLEAN_PHRASES))
        for d in registry.definitions():
            if d['name']=='vision_ground':
                d['inputSchema']['properties']['max_candidates']['description']='Maximum estimated regions to return, from 1 to 3.'
        registry.drop(('align_plan','observe'))
        registry.add([definition('observe','Capture fresh RGB-D and robot state without advancing physics. Images and complete arrays are in the returned approved paths.',
                {'views':{'type':'array','items':{'type':'string','enum':['head','left_wrist','right_wrist']},'minItems':1,'uniqueItems':True}})],'harness',self._observe)
        registry.add([definition('align_plan','Read-only robot IK candidates above a pixel back-projected from this observation RGB-D. No segmentation model; geometry is an estimate, not object truth or a carried-object clearance certificate.',
                {'camera':{'type':'string','enum':['head','left_wrist','right_wrist']},
                 'pixel_uv':{'type':'array','items':{'type':'integer','minimum':0},'minItems':2,'maxItems':2},
                 'arm':{'type':'string','enum':['left','right']},
                 'standoff_m':{'type':'number','minimum':.02,'maximum':.30}},
                ['camera','pixel_uv','arm','standoff_m'])],'harness',self._align_plan)
        self.thin_tools=bool(session.config.get('thin_object_tools'))
        self.reach_tool=self.thin_tools or bool(session.config.get('reach_map_tool'))
        if self.reach_tool:
            allow_pinch=self.thin_tools and self.skill_mode!='atomic'
            pinch_defs=[d for d in pinch_tools.definitions(definition) if allow_pinch or d['name']=='reach_map']
            if pinch_defs:
                registry.add(json.loads(self.profile.render(json.dumps(pinch_defs))),'harness',self._pinch)
        if session.config.get('privileged_scene_info'):
            import truth_tools
            registry.add(truth_tools.definitions(definition),'harness',self._scene_truth)
            if session.config.get('scene_truth_todos'):registry.add(truth_tools.todos_definitions(definition),'harness',self._scene_truth_todos)
        self.composite=None
        self.primitives=None
        self.last_issued_action_ids=[]
        if self.skill_mode=='atomic':
            import skills_lib
            from composite_tools import PrimitiveDispatch
            self.primitives = PrimitiveDispatch(self)
            skills_lib.install_public_skills(publisher.public)
            if self.toolset=='composite':
                registry.drop(('action_query','action_cancel'))
            if session.backend.has('scripted_task_events'):
                import composite_tools
                registry.add([d for d in composite_tools.definitions(definition,True) if d['name']=='end_turn'],'composite',self._end_turn)
            if session.config.get('program_tool'):
                import program_tools
                registry.add(program_tools.definitions(definition,atomic=True),'program',self._run_program)
        elif self.toolset=='composite':
            import composite_tools
            self.composite=composite_tools.Composite(self)
            registry.drop(('action_query','action_cancel'))
            registry.add(composite_tools.definitions(definition,session.backend.has('scripted_task_events')),'composite')   # T2 step 11
            if session.config.get('program_tool'):
                import program_tools
                registry.add(program_tools.definitions(definition,atomic=False),'program')
        # A tool whose capability this backend does not have is not offered (T2 steps 13/15). On the simulator this only changes
        # an RGB-only run: align_plan reads depth and was still offered there until v0.4.27 although the manual said it was not.
        self.withdrawn=registry.withdraw_unavailable(session.backend.has)
        self._definitions=registry.definitions()
        save(run/'robot-profile.json',{'profile':dict(self.profile),'ora_descriptor_check':self.profile.verify_against_ora(),'toolset':self.toolset,'skill_mode':self.skill_mode})
        save(run/'tool-definitions.json',self._definitions)
        save(run/'tool-registry.json',{'offered':registry.table(),'withdrawn_for_missing_capability':self.withdrawn})
        save(publisher.public/'task/tools.json',self._definitions)
        channel.skill_tools=self;channel.publisher=publisher
        self.refresh_pointer()

    def definitions(self):return deepcopy(self._definitions)

    def refresh_pointer(self):
        raw,source=self.publisher.raw
        snap=self.store.publish(observation=raw,observation_root=source,cause='reset' if not self.store.steps else 'after_action',
            task_instruction=self.session.backend.task_instruction(),previous_public_action=None,
            remaining_budget={'robot_decisions':40,'model_calls':40,'wall_time_s':int(self.session.config.get('policy_time_limit_s') or 3600)})
        save(self.control/'current-observation.json',{'open':True,'source_root':str(source),
            'observation_manifest':str(source/'observation.json'),'observation_id':raw['observation_id'],
            'observation_sha256':sha(source/'observation.json'),'generation':uuid.uuid4().hex,
            'policy_state':{'step':snap['step'],'state_sha256':snap['state_sha256']}})

    def project(self,value):
        denied={'control_trace','ik_attempts','source_root','observation_manifest','official_evaluator_queried',
                'terminal_after_action','task_success','official_success','seed','layout_id','scene_registration',
                '_runtime','policy_state','image_base64','images_base64'}
        if isinstance(value,dict):return {k:self.project(v) for k,v in value.items() if k not in denied and not k.startswith('official_')}
        if isinstance(value,list):return [self.project(v) for v in value]
        if isinstance(value,str):
            for original,public in self.publisher.raw_names.items():value=value.replace(original,public)
            if '/home/' in value or '/run/media/' in value or '/World/' in value:return '[private host reference withheld]'
        return value

    def invoke(self,name,arguments):
        """Policy-facing entry, with host-only timing (private-tool-timing.jsonl; never shown to the policy).
        Every call, including the ones a submitted program makes, is also written with its arguments and its result (or
        the exception) to private-tool-calls.jsonl: the complete tool record the run ledger reads (host only)."""
        from contextlib import nullcontext
        import time
        t0=time.monotonic();status='ok';began=time.time();outcome=None
        # v0.4.50 (Codex review of v0.4.49, item 06): a physics clock that cannot be read here or below must not stop the tool
        # or lose its record line; the simulated time of that call is then written as 'unknown'.
        # (a session without a backend still fails loudly here: AttributeError, no silent fallback)
        backend=self.session.backend
        try:c0=backend.physics_step()
        except Exception:c0=None
        def sim_s():
            try:return 'unknown' if c0 is None else round((backend.physics_step()-c0)*.004,3)
            except Exception:return 'unknown'
        track=getattr(getattr(self,'channel',None),'track_invocation',None)
        self.last_issued_action_ids=[]
        with (track() if callable(track) else nullcontext()) as issued_ids:
            try:
                outcome=self._invoke_policy(name,arguments)
                return outcome
            except BaseException as exc:
                status=type(exc).__name__;outcome={'raised':status,'code':str(getattr(exc,'code','')),'message':str(exc)[:500]};raise
            finally:
                if issued_ids is not None:
                    self.last_issued_action_ids=list(dict.fromkeys(issued_ids))
                try:
                    with (self.run/'private-tool-timing.jsonl').open('a') as f:
                        f.write(json.dumps({'tool':name,'status':status,'wall_s':round(time.monotonic()-t0,3),'sim_s':sim_s(),
                                            'project_s':round(time.monotonic()-self.publisher.started,3)})+'\n')
                except Exception:pass
                try:
                    with (self.run/'private-tool-calls.jsonl').open('a') as f:
                        f.write(json.dumps({'tool':name,'status':status,'arguments':arguments,'result':outcome,
                            'issued_action_ids':self.last_issued_action_ids,'started_unix_s':began,'finished_unix_s':time.time(),
                            'wall_s':round(time.monotonic()-t0,3),'sim_s':sim_s()},default=str,ensure_ascii=False)+'\n')
                except Exception:pass

    @contextmanager
    def lazy_publish(self):
        self._lazy_publish_depth+=1
        try:
            yield
        finally:
            self._lazy_publish_depth=max(0,self._lazy_publish_depth-1)
            if self._lazy_publish_depth==0 and self._lazy_dirty:
                self._flush_lazy_publish()

    def _flush_lazy_publish(self):
        if not self._lazy_dirty:
            return
        feedback=self._lazy_feedback
        self._lazy_dirty=False
        self._lazy_feedback=None
        self.publisher.publish(feedback)
        self.refresh_pointer()

    def _refresh_pointer_lazy(self,feedback=None):
        raw,source=getattr(self.publisher,'raw',(None,None)) or (None,None)
        if not isinstance(raw,dict) or raw.get('schema')!='ora-observation.v1' or source is None:
            self.refresh_pointer()
            return
        oid=f'obs-lazy-{uuid.uuid4().hex[:12]}'
        lazy_dir=self.run/'private-observations'/oid
        lazy_dir.mkdir(parents=True,exist_ok=True)
        proprio=deepcopy(self.session.backend.proprioception())
        save(lazy_dir/'proprioception.json',proprio)
        lazy_raw=deepcopy(raw)
        lazy_raw['observation_id']=oid
        lazy_raw['captured_unix_s']=_time.time()
        lazy_raw['proprioception']=proprio
        if hasattr(self.session,'last_receipt'):
            lazy_raw['previous_execution_receipt']=deepcopy(self.session.last_receipt)
        if isinstance(getattr(self.session,'observation_sequence',None),int):
            lazy_raw['sequence']=int(self.session.observation_sequence)
            self.session.observation_sequence+=1
        if isinstance(feedback,dict) and 'controller_feedback' in feedback:
            lazy_raw['controller_feedback']=deepcopy(feedback['controller_feedback'])
        for cam_name in (raw.get('cameras') or {}):
            src_cam=Path(source)/cam_name
            dst_cam=lazy_dir/cam_name
            if src_cam.exists() and not dst_cam.exists():
                dst_cam.symlink_to(src_cam.resolve(),target_is_directory=src_cam.is_dir())
        save(lazy_dir/'observation.json',lazy_raw)
        for target_obj in (self.session,getattr(self.session,'_runtime',None),getattr(getattr(self.session,'backend',None),'_session',None)):
            if target_obj is not None and hasattr(target_obj,'last_observation_id'):
                target_obj.last_observation_id=oid
        self.publisher.raw=(lazy_raw,lazy_dir)
        if isinstance(getattr(self.publisher,'raw_names',None),dict):
            pub_oid=(getattr(self.publisher,'current',None) or {}).get('observation_id') or oid
            self.publisher.raw_names[oid]=pub_oid
        self.refresh_pointer()

    def _run_program(self,name,arguments):
        import program_tools
        def pump():
            if self.session.config.get('headless',True):return
            try:self.session.backend.idle_pump(None)
            except Exception:pass
        return self.project(program_tools.run_program(self,arguments,pump))

    def _end_turn(self,name,arguments):
        import composite_tools
        dispatch=self.primitives or self.composite
        if dispatch is not None:
            return self.project(dispatch.end_turn(arguments))
        return self.project(composite_tools.run_end_turn(self,arguments))

    def _invoke_policy(self,name,arguments):
        """The composite tool set adds wrappers; composites themselves call _invoke_inner."""
        if self.skill_mode == 'atomic':
            if self.toolset != 'composite':
                return self._invoke_inner(name, arguments)
            self._checked(name, arguments)
            if name == 'run_program':
                return self._run_program(name, arguments)
            if name in VISUAL_TOOLS and name != 'observe' and self._lazy_dirty:
                self._flush_lazy_publish()
            return self.primitives.invoke(name, arguments)
        if self.composite is None:return self._invoke_inner(name,arguments)
        self._checked(name,arguments)
        if name=='run_program':
            return self._run_program(name,arguments)
        if name in VISUAL_TOOLS and name!='observe' and self._lazy_dirty:
            self._flush_lazy_publish()
        return self.composite.invoke(name,arguments)

    def _checked(self,name,arguments):
        """The tool must be offered in this run and the arguments must fit its schema."""
        import ora_tool_runtime
        offered=self.registry.definition(name)
        if offered is None:raise ValueError('tool_disabled')
        ora_tool_runtime.validate(arguments,offered['inputSchema'])

    def _invoke_inner(self,name,arguments):
        self._checked(name,arguments)
        if name in VISUAL_TOOLS and name!='observe' and self._lazy_dirty:
            self._flush_lazy_publish()
        handler=self.registry.handler(name) or self._ora_tool      # T2 step 13: dispatch by the registry row
        return handler(name,arguments)

    # -- handlers of the tools the harness defines itself (one registry row each) ------------------------------------
    def _artifact_read(self, name, arguments):
        path = arguments['path']
        rnd = getattr(self, 'collection_round', None)
        if rnd is None or not isinstance(path, str) or not path.startswith('/observations/'):
            return read_artifact(self.publisher.public, path)
        from observation_reads import approved_source, _append
        def receipt(size):
            source = approved_source(self.run, self.publisher.public / path.lstrip('/'))
            if source is not None:
                _append(self.run, 'file-reads.jsonl', dict(round=rnd, path=source, bytes=size,
                        unix_s=_time.time(), source='artifact_read_sdk', syscall='read'))
        return read_artifact(self.publisher.public, path, read_receipt=receipt)

    def _align_plan(self,name,arguments):
        import numpy as np
        from scipy.spatial.transform import Rotation
        kin=self.session.backend.kinematics()   # T2 step 10
        raw,source=self.publisher.raw;files=raw['cameras'][arguments['camera']]['files']
        depth=np.load(source/files['depth_numpy_m_f32']['path'],allow_pickle=False)
        u,v=arguments['pixel_uv']
        if not (0<=u<depth.shape[1] and 0<=v<depth.shape[0]):raise ValueError('pixel outside sensor')
        z=float(depth[v,u])
        if not np.isfinite(z) or z<=0:raise ValueError('invalid depth at pixel')
        cal=json.loads((source/files['calibration']['path']).read_text())
        ray=np.linalg.solve(np.asarray(cal['intrinsic_cv']),[u,v,1.])*z
        point=(np.asarray(cal['cam2world_cv'])@np.r_[ray,1.])[:3]
        target=point+np.array([0,0,arguments['standoff_m']]);candidates=[]
        frame=np.array([[0.,1.,0.],[0.,0.,-1.],[-1.,0.,0.]])
        for yaw in (0,90,180,270):
            q=Rotation.from_matrix(Rotation.from_euler('z',yaw,degrees=True).as_matrix()@frame).as_quat().tolist()
            result=kin.solve(arguments['arm'],[*target,q[0],q[1],q[2],q[3]])
            candidates.append({'position_m':target.tolist(),'orientation_xyzw':q,'admitted':result['ik_status']=='Success'})
        return {'observation_id':self.publisher.current['observation_id'],'source':'current RGB-D estimate',
                'surface_point_estimate_m':point.tolist(),'arm':arguments['arm'],'candidates':candidates,
                'loaded_path_certified':False}

    def _scene_truth(self,name,arguments):
        import truth_tools
        return self.project(truth_tools.scene_truth(self.session,arguments))

    def _scene_truth_todos(self,name,arguments):
        # User decision 2026-11-10: the complete scene description goes to the policy unfiltered (prim paths included).
        import truth_tools
        return truth_tools.scene_truth_todos(self.session,self.publisher.public,arguments,task_source_root=self.session.backend.task_source_root())

    def _pinch(self,name,arguments):
        import pinch_tools
        origin=lambda arm:mounting_origin(self.session,arm)
        if name=='reach_map':return self.project(pinch_tools.reach_map(self.session,origin,arguments))
        result=pinch_tools.surface_pinch(self.session,origin,self.publisher,self.refresh_pointer,self.channel,arguments)
        return self.project(result)

    def _finish_episode(self,name,arguments):
        save(self.control/'policy-finish.json',arguments)
        return {'accepted':True,'declaration':arguments['declaration'],'evaluation_performed':False}

    def _action_query(self,name,arguments):return self.channel.query(arguments['action_id'])

    def _action_cancel(self,name,arguments):return self.channel.cancel(arguments['action_id'])

    def _observe(self,name,arguments):
        self._lazy_dirty=False;self._lazy_feedback=None
        self.publisher.publish();self.refresh_pointer()
        packet=deepcopy(self.publisher.current)
        if 'views' in arguments:packet['cameras']={k:v for k,v in packet['cameras'].items() if k in arguments['views']}
        return {'packet':packet,'physics_advanced':False}

    def _ora_tool(self,name,arguments):
        """A tool of ORA's own runtime (and the default for rows without a handler of their own)."""
        result=self.runtime.invoke(name,arguments)
        # Publish only decoded/re-encoded model previews, never private paths.
        if isinstance(result,dict):
            import base64,io
            from PIL import Image
            encoded=list(result.get('images_base64',[]))
            if result.get('image_base64'):encoded.append(result['image_base64'])
            previews=[]
            for payload in encoded:
                data=base64.b64decode(payload,validate=True)
                if len(data)>16*1024*1024:raise ValueError('preview too large')
                with Image.open(io.BytesIO(data)) as picture:
                    picture.load()
                    path=self.publisher.public/'observations'/self.publisher.current['observation_id']/('tool-'+uuid.uuid4().hex+'.png')
                    picture.convert('RGB').save(path)
                previews.append({'path':'/'+str(path.relative_to(self.publisher.public)),'sha256':sha(path)})
            if previews:result['public_previews']=previews
        submitted=self.control/'submitted-action.json'
        if submitted.exists():
            action=json.loads(submitted.read_text());submitted.unlink()
            feedback=self.channel.execute(action)
            if self._lazy_publish_depth>0:
                self._lazy_dirty=True;self._lazy_feedback=feedback
                self._refresh_pointer_lazy(feedback)
                obs_id=(self.publisher.current or {}).get('observation_id')
            else:
                self._lazy_dirty=False;self._lazy_feedback=None
                self.publisher.publish(feedback);self.refresh_pointer()
                obs_id=self.publisher.current['observation_id']
            result={'tool_result':result,'action_result':feedback,'observation_id':obs_id}
        return self.project(result)
