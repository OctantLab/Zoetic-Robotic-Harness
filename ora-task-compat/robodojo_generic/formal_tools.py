"""Run-configured task tools with isolated model processes and public feedback."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import uuid
from formal_io import HERE, ROOT, save, sha, public_feedback, read_artifact

ALLOWED = frozenset(('observe','mark_point','geometry_query','compute','move_pose','move_to',
    'rotate_wrist','rotate_pitch','recover_pose','wait_ticks','set_gripper','align_plan','report_issue'))
DISABLED = frozenset(('vision_ground','vision_segment','grasp_plan','grasp_execute','check_task',
                      'place_plan','place_execute','place_resume'))
DEPTH_TOOLS=frozenset(('mark_point','geometry_query','align_plan'))
MODEL_TOOLS=frozenset(('vision_ground','vision_segment','grasp_plan','grasp_execute'))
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
    """The arm's IK planner origin in the episode frame, from the robot's own mount pose."""
    try:
        import numpy as np
        import transforms3d as t3d
        robot=session.robots[arm]
        planner=session.environment.robot_manager.ik_solver[robot.robot_name]
        base=np.asarray(robot.entity_origin_pose,dtype=float)
        origin=base[:3]-t3d.quaternions.quat2mat(base[3:])@np.asarray(planner.frame_bias,dtype=float)
        return origin.tolist() if np.isfinite(origin).all() else None
    except Exception:
        return None


class DisabledBackend:
    def __getattr__(self,name):
        raise RuntimeError('disabled perception/grasp backend accessed')


def definition(name,description,properties,required=()):
    return {'name':name,'description':description,'inputSchema':{'type':'object','properties':properties,
            'required':list(required),'additionalProperties':False}}


class TaskTools:
    def __init__(self,run,publisher,session,channel):
        from storage_compute import install as bind_compute
        bind_compute(run)
        from ora.agent.tools import robot
        from ora.agent.composition.tool_surface import resolve_tool_surface
        import robot_profile,pinch_tools
        from composite_tools import is_composite
        self.profile=robot_profile.load(session.config.get('robot'))
        self.toolset='composite' if is_composite(session.config) else 'classic'
        pinch_tools.FINGERTIP_M=self.profile.fingertip
        if self.profile['tool_runtime']=='ora_native':
            # Native embodiment: ORA's own tool runtime and bindings.
            from ora.agent.tools.runtime import ManipulationToolRuntime as RobotTools
        else:
            from b601_tools import B601Tools as RobotTools
        from ora.agent.evidence.policy_state import PolicyStateStore
        self.run,self.publisher,self.session,self.channel=run,publisher,session,channel
        self.models_enabled=session.config.get('model_backends')=='isolated'
        allowed=ALLOWED | MODEL_TOOLS if self.models_enabled else ALLOWED
        # RGB-only run: every tool that reads the depth image is withdrawn (since v0.4.26 the host does not store depth either).
        if session.config.get('depth_camera') is False:allowed=allowed-DEPTH_TOOLS
        self.control=run/'control';self.control.mkdir()
        self.store=PolicyStateStore(run,uuid.uuid4().hex,hashlib.sha256(('robodojo-generic-public-v1:'+session.config['task']).encode()).hexdigest())
        surface=resolve_tool_surface('robodojo_placement_closed_skills_v2')
        filtered=replace(surface,definitions=tuple(d for d in surface.definitions if d['name'] in allowed),
            mutation_tools=tuple(x for x in surface.mutation_tools if x in allowed),
            lifecycle_tools=tuple(x for x in surface.lifecycle_tools if x in allowed))
        original=robot.resolve_tool_surface
        robot.resolve_tool_surface=lambda *a,**k:filtered
        try:
            denied=DisabledBackend()
            if self.models_enabled:
                from model_backends import Backend
                segmenter=Backend(run,'sam3');proposer=Backend(run,'grasp',self.profile)
                if hasattr(proposer.inner.topdown_backend,'base_origin'):
                    proposer.inner.topdown_backend.base_origin=lambda arm:mounting_origin(session,arm)
            else:segmenter=proposer=denied
            # The manual is rendered for this robot and tool set; the template files hold {{TOKENS}}.
            self.manual_name='MODEL_POLICY_MANUAL.txt' if self.models_enabled else 'POLICY_MANUAL.txt'
            rendered=run/'rendered-manual.txt';rendered.write_text(self.profile.manual(self.manual_name,self.toolset))
            self.runtime=RobotTools(control_root=self.control,manual_path=rendered,
                event_path=run/'private-tool-events.jsonl',workspace_bounds_m=session.config['workspace_bounds_m'],
                state_root=self.store.root,tool_surface_profile=surface.profile_id,allowed_tools=tuple(allowed),
                motion_probe_callback=session.probe_motion,align_plan_callback=session.align_plan,
                segmentation_backend=segmenter,grounding_backend=segmenter,grasp_backend=proposer)
        finally:robot.resolve_tool_surface=original
        self._definitions=self.runtime.definitions()+[
            definition('artifact_read','Read an approved sandbox text file or inspect full-depth NPZ metadata. CLI can read full arrays directly.',
                {'path':{'type':'string'}},['path']),
            definition('finish_episode','Declare that you want to stop. This does not evaluate or confirm task success.',
                {'declaration':{'type':'string'},'reason':{'type':'string'}},['declaration','reason']),
            definition('action_query','Read the recorded state of one command issued in this run.',
                {'action_id':{'type':'string'}},['action_id']),
            definition('action_cancel','Request cancellation of a queued or running command; completed commands remain unchanged.',
                {'action_id':{'type':'string'}},['action_id'])]
        for d in self._definitions:
            if d['name'] in DESCRIPTIONS:d['description']=self.profile.render(DESCRIPTIONS[d['name']])
        # Clean mode: advice inside tool descriptions (ours above, and the upstream field texts) is left out; see prompt_mode.py.
        import prompt_mode;self._definitions=prompt_mode.strip(self._definitions,CLEAN_PHRASES)
        for d in self._definitions:
            if d['name']=='vision_ground':
                d['inputSchema']['properties']['max_candidates']['description']='Maximum estimated regions to return, from 1 to 3.'
        self._definitions=[d for d in self._definitions if d['name'] not in ('align_plan','observe')]+[
            definition('observe','Capture fresh RGB-D and robot state without advancing physics. Images and complete arrays are in the returned approved paths.',
                {'views':{'type':'array','items':{'type':'string','enum':['head','left_wrist','right_wrist']},'minItems':1,'uniqueItems':True}}),
            definition('align_plan','Read-only robot IK candidates above a pixel back-projected from this observation RGB-D. No segmentation model; geometry is an estimate, not object truth or a carried-object clearance certificate.',
                {'camera':{'type':'string','enum':['head','left_wrist','right_wrist']},
                 'pixel_uv':{'type':'array','items':{'type':'integer','minimum':0},'minItems':2,'maxItems':2},
                 'arm':{'type':'string','enum':['left','right']},
                 'standoff_m':{'type':'number','minimum':.02,'maximum':.30}},
                ['camera','pixel_uv','arm','standoff_m'])]
        self.thin_tools=bool(session.config.get('thin_object_tools'))
        self.reach_tool=self.thin_tools or bool(session.config.get('reach_map_tool'))
        if self.reach_tool:
            import pinch_tools
            self._definitions+=json.loads(self.profile.render(json.dumps(
                [d for d in pinch_tools.definitions(definition) if self.thin_tools or d['name']=='reach_map'])))
        if session.config.get('privileged_scene_info'):
            import truth_tools
            self._definitions+=truth_tools.definitions(definition)
            if session.config.get('scene_truth_todos'):self._definitions+=truth_tools.todos_definitions(definition)
        self.composite=None
        if self.toolset=='composite':
            import composite_tools
            self.composite=composite_tools.Composite(self)
            self._definitions=[d for d in self._definitions if d['name'] not in ('action_query','action_cancel')]
            self._definitions+=composite_tools.definitions(definition,bool(getattr(session.environment,'interact',False)))
            if session.config.get('program_tool'):
                import program_tools
                self._definitions+=program_tools.definitions(definition)
        save(run/'robot-profile.json',{'profile':dict(self.profile),'ora_descriptor_check':self.profile.verify_against_ora(),'toolset':self.toolset})
        save(run/'tool-definitions.json',self._definitions)
        save(publisher.public/'task/tools.json',self._definitions)
        channel.skill_tools=self;channel.publisher=publisher
        self.refresh_pointer()

    def definitions(self):return deepcopy(self._definitions)

    def refresh_pointer(self):
        raw,source=self.publisher.raw
        snap=self.store.publish(observation=raw,observation_root=source,cause='reset' if not self.store.steps else 'after_action',
            task_instruction=self.session._task_instruction(),previous_public_action=None,
            remaining_budget={'robot_decisions':40,'model_calls':40,'wall_time_s':int(self.session.config.get('policy_time_limit_s',3600))})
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
        import time
        t0=time.monotonic();c0=self.session.backend.physics_step();status='ok';began=time.time();outcome=None
        try:outcome=self._invoke_policy(name,arguments);return outcome
        except BaseException as exc:
            status=type(exc).__name__;outcome={'raised':status,'code':str(getattr(exc,'code','')),'message':str(exc)[:500]};raise
        finally:
            try:
                with (self.run/'private-tool-timing.jsonl').open('a') as f:
                    f.write(json.dumps({'tool':name,'status':status,'wall_s':round(time.monotonic()-t0,3),'sim_s':round((self.session.backend.physics_step()-c0)*.004,3),
                                        'project_s':round(time.monotonic()-self.publisher.started,3)})+'\n')
            except Exception:pass
            try:
                with (self.run/'private-tool-calls.jsonl').open('a') as f:
                    f.write(json.dumps({'tool':name,'status':status,'arguments':arguments,'result':outcome,'started_unix_s':began,'finished_unix_s':time.time(),
                        'wall_s':round(time.monotonic()-t0,3),'sim_s':round((self.session.backend.physics_step()-c0)*.004,3)},default=str,ensure_ascii=False)+'\n')
            except Exception:pass

    def _invoke_policy(self,name,arguments):
        """The composite tool set adds wrappers; composites themselves call _invoke_inner."""
        if self.composite is None:return self._invoke_inner(name,arguments)
        from ora.agent.composition.schema_validation import validate_schema_instance
        definitions={x['name']:x for x in self._definitions}
        if name not in definitions:raise ValueError('tool_disabled')
        validate_schema_instance(arguments,definitions[name]['inputSchema'])
        if name=='run_program':
            import program_tools
            def pump():
                try:self.session.environment.render()
                except Exception:pass
            return self.project(program_tools.run_program(self,arguments,pump))
        return self.composite.invoke(name,arguments)

    def _invoke_inner(self,name,arguments):
        from ora.agent.composition.schema_validation import validate_schema_instance
        definitions={x['name']:x for x in self._definitions}
        if name not in definitions:raise ValueError('tool_disabled')
        validate_schema_instance(arguments,definitions[name]['inputSchema'])
        if name=='artifact_read':return read_artifact(self.publisher.public,arguments['path'])
        if name=='align_plan':
            import numpy as np
            from scipy.spatial.transform import Rotation
            from ora.environment.backends.robodojo.ik import solve_ik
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
                result=solve_ik(self.session,arguments['arm'],[*target,q[0],q[1],q[2],q[3]])
                candidates.append({'position_m':target.tolist(),'orientation_xyzw':q,'admitted':result['ik_status']=='Success'})
            return {'observation_id':self.publisher.current['observation_id'],'source':'current RGB-D estimate',
                    'surface_point_estimate_m':point.tolist(),'arm':arguments['arm'],'candidates':candidates,
                    'loaded_path_certified':False}
        if name=='scene_truth':
            import truth_tools
            return self.project(truth_tools.scene_truth(self.session,arguments))
        if name=='scene_truth_todos':
            # User decision 2026-11-10: the complete scene description goes to the policy unfiltered (prim paths included).
            import truth_tools
            from pathlib import Path as _P
            source=_P(__file__).resolve().parents[3]/'ora-runtime/robodojo-runtime/source/RoboDojo/task/RoboDojo'
            return truth_tools.scene_truth_todos(self.session,self.publisher.public,arguments,task_source_root=source)
        if name in ('reach_map','surface_pinch') and name in definitions:
            import pinch_tools
            origin=lambda arm:mounting_origin(self.session,arm)
            if name=='reach_map':return self.project(pinch_tools.reach_map(self.session,origin,arguments))
            result=pinch_tools.surface_pinch(self.session,origin,self.publisher,self.refresh_pointer,self.channel,arguments)
            return self.project(result)
        if name=='finish_episode':
            save(self.control/'policy-finish.json',arguments)
            return {'accepted':True,'declaration':arguments['declaration'],'evaluation_performed':False}
        if name=='action_query':return self.channel.query(arguments['action_id'])
        if name=='action_cancel':return self.channel.cancel(arguments['action_id'])
        if name=='observe':
            self.publisher.publish();self.refresh_pointer()
            packet=deepcopy(self.publisher.current)
            if 'views' in arguments:packet['cameras']={k:v for k,v in packet['cameras'].items() if k in arguments['views']}
            return {'packet':packet,'physics_advanced':False}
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
            self.publisher.publish(feedback);self.refresh_pointer()
            result={'tool_result':result,'action_result':feedback,'observation_id':self.publisher.current['observation_id']}
        if name=='observe':
            result={'tool_result':result,'packet':self.publisher.current}
        return self.project(result)
