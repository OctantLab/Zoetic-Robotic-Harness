"""Explicit task tool surface with isolated model services and public feedback."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import uuid
from formal_io import HERE, ROOT, save, sha, public_feedback, read_artifact

ALLOWED = frozenset(('observe','mark_point','geometry_query','compute','move_pose','move_to',
    'rotate_wrist','rotate_pitch','recover_pose','wait_ticks','set_gripper','align_plan','report_issue',
    'vision_ground','vision_segment','grasp_plan','grasp_execute'))
DISABLED = frozenset(('check_task',
                      'place_plan','place_execute','place_resume'))
DESCRIPTIONS={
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
        from ora.agent.tools import robot
        from ora.agent.composition.tool_surface import resolve_tool_surface
        from b601_tools import B601Tools
        from ora.agent.evidence.policy_state import PolicyStateStore
        self.run,self.publisher,self.session,self.channel=run,publisher,session,channel
        self.control=run/'control';self.control.mkdir()
        self.store=PolicyStateStore(run,uuid.uuid4().hex,hashlib.sha256(b'match_and_pick_from_conveyor-public-v1').hexdigest())
        surface=resolve_tool_surface('robodojo_placement_closed_skills_v2')
        filtered=replace(surface,definitions=tuple(d for d in surface.definitions if d['name'] in ALLOWED),
            mutation_tools=tuple(x for x in surface.mutation_tools if x in ALLOWED),
            lifecycle_tools=tuple(x for x in surface.lifecycle_tools if x in ALLOWED))
        original=robot.resolve_tool_surface
        robot.resolve_tool_surface=lambda *a,**k:filtered
        try:
            from isolated_service import backends
            sam,cgn=backends(run)
            cgn.topdown_backend.base_origin=lambda arm:mounting_origin(session,arm)
            self.runtime=B601Tools(control_root=self.control,manual_path=HERE/'POLICY_MANUAL.txt',
                event_path=run/'private-tool-events.jsonl',workspace_bounds_m=session.config['workspace_bounds_m'],
                state_root=self.store.root,tool_surface_profile=surface.profile_id,allowed_tools=tuple(ALLOWED),
                motion_probe_callback=session.probe_motion,align_plan_callback=session.align_plan,
                segmentation_backend=sam,grounding_backend=sam,grasp_backend=cgn)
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
            if d['name'] in DESCRIPTIONS:d['description']=DESCRIPTIONS[d['name']]
        self._definitions=[d for d in self._definitions if d['name'] not in ('align_plan','observe')]+[
            definition('observe','Capture fresh RGB-D and robot state without advancing physics. Images and complete arrays are in the returned approved paths.',
                {'views':{'type':'array','items':{'type':'string','enum':['head','left_wrist','right_wrist']},'minItems':1,'uniqueItems':True}}),
            definition('align_plan','Read-only robot IK candidates above a pixel back-projected from this observation RGB-D. No segmentation model; geometry is an estimate, not object truth or a carried-object clearance certificate.',
                {'camera':{'type':'string','enum':['head','left_wrist','right_wrist']},
                 'pixel_uv':{'type':'array','items':{'type':'integer','minimum':0},'minItems':2,'maxItems':2},
                 'arm':{'type':'string','enum':['left','right']},
                 'standoff_m':{'type':'number','minimum':.02,'maximum':.30}},
                ['camera','pixel_uv','arm','standoff_m'])]
        save(run/'tool-definitions.json',self._definitions)
        save(publisher.public/'task/tools.json',self._definitions)
        self.refresh_pointer()

    def definitions(self):return deepcopy(self._definitions)

    def refresh_pointer(self):
        raw,source=self.publisher.raw
        snap=self.store.publish(observation=raw,observation_root=source,cause='reset' if not self.store.steps else 'after_action',
            task_instruction=__import__('formal_io').MISSION,previous_public_action=None,
            remaining_budget={'robot_decisions':40,'model_calls':40,'wall_time_s':3600})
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
        submitted=self.control/'submitted-action.json'
        if submitted.exists():
            action=json.loads(submitted.read_text());submitted.unlink()
            feedback=self.channel.execute(action)
            self.publisher.publish(feedback);self.refresh_pointer()
            result={'tool_result':result,'action_result':feedback,'observation_id':self.publisher.current['observation_id']}
        if name=='observe':
            result={'tool_result':result,'packet':self.publisher.current}
        return self.project(result)
