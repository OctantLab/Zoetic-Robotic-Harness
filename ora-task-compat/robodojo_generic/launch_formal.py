"""Fresh Test-backed task runs; one seed and an exclusive GPU lifetime."""
from pathlib import Path
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from formal_io import ROOT,HERE,save
import robot_profile
HARNESS_RELEASE=(ROOT/'work/HARNESS_VERSION').read_text().strip() if (ROOT/'work/HARNESS_VERSION').is_file() else 'unversioned'


#: Tasks whose layout is started even when the original stability check fails (user 2026-11-16: the eggs of fill_egg_holder keep
#: moving, which is normal; the model decides whether to wait). Recorded as accept_unsettled_layout in the run config.
NO_SETTLE_GATE_TASKS=('fill_egg_holder',)

def harness_commit():
    """Commit of the harness source repository (work/), plus whether the working tree differs from it."""
    try:
        git=lambda *a:subprocess.run(['git','-C',str(ROOT/'work'),*a],capture_output=True,text=True,timeout=20).stdout.strip()
        return {'commit':git('rev-parse','HEAD'),'branch':git('branch','--show-current'),'dirty':bool(git('status','--porcelain'))}
    except Exception as exc:
        return {'commit':None,'error':type(exc).__name__}
sys.path[:0]=[str(ROOT/'work'),str(ROOT/'work/ora-b601-pickup')]
from isaac_storage import STORAGE_UUID, ensure_storage,new_run,mount_info,ipc_directory
from runtime_dependencies import worker_environment,verify_libraries


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=('qualification','models','mechanism','smoke','formal','cloth_bench','v2check','acceptance','calibration'),required=True)
    p.add_argument('--task',required=True)
    p.add_argument('--direct-scene-start',action=argparse.BooleanOptionalAction,default=None,
                   help='formal runs start in the loaded scene by default; --no-direct-scene-start requests the original mechanism admission and scene reset check')
    p.add_argument('--parallel',action='store_true',help='own per-run GPU lease; model loads still serialized across runs')
    p.add_argument('--admission-mode',choices=('open','boundary','strict'),default='open',help='admission policy: open (default, proofs optional), boundary (require qualification matching runtime isolation boundary), strict (legacy full-tree/model/robot/mechanism/models proofs)')
    p.add_argument('--waive-admission',action='store_true',help='alias for --admission-mode open; user-authorized start without current proofs; recorded in the run')
    p.add_argument('--collection-batch',default=None,help='optional collection batch id to register into (e.g. zrh-unified-data-v1); default None writes local records only')
    _model_arg=p.add_argument('--model',choices=('gpt-6-astra','gpt-6.1-terra','gpt-6.1-sol','gpt-6.2-astra','deepseek-flash','deepseek-v4-pro'),default='gpt-6.2-astra',help='policy CLI model (effort stays high). Default gpt-6.2-astra from v0.4.50 (user 2026-11-17: "好的"); it was gpt-6-astra until v0.4.49, name it to pair with older runs. deepseek-* go to api.deepseek.com through the same sandboxed CLI and audited gateway (user instruction 2026-11-10); gemini-4-carbon and gemini-4-neon run via sandboxed agy CLI')
    _model_arg.choices=(*_model_arg.choices,'gemini-4-carbon','gemini-4-neon')
    p.add_argument('--toolset',choices=('classic','composite'),default=None,help='composite (v0.3 default): action results returned directly, run_program, reach_map cache. classic: the v0.2 tool surface')
    p.add_argument('--skill-mode',choices=('atomic','legacy_composite'),default='atomic',help='atomic (v0.6 default): expose atomic primitives + run_program + read-only /lib/skills.py and withdraw host black-box composite tools; legacy_composite: keep the frozen composite tool surface (grasp_and_verify, carry_to, place_and_release, surface_pinch)')
    p.add_argument('--harness',choices=('v1','v2'),default=None,help='deprecated alias: v1=classic, v2=composite')
    p.add_argument('--protocol-notes',dest='protocol_notes',action='store_true',default=False,help='give the original tasks\' procedural conventions (return home, turn/press protocol); off by default since v0.4.21, kept only to reproduce v0.3.0-v0.4.20 runs')
    p.add_argument('--no-protocol-notes',dest='protocol_notes',action='store_false',help='v0.2 behaviour: do not tell the policy the completion/turn conventions')
    p.add_argument('--calibration-plans',default='empty_close',help='calibration mode: comma list of empty_close,width_scan,hold_carry,contact_descent,tracking,repeat_cycle,camera_check,line_motion,first_moves,table_contact,table_sweep,stop_conditions')
    p.add_argument('--no-depth',action='store_true',help='depth off: no depth image is published, the depth-reading tools are withdrawn, and the host neither checks nor stores depth anywhere in the run; needs --model-backends disabled')
    p.add_argument('--physics-device',choices=('cuda:0','cpu'),default=None,help='host diagnostic: force the PhysX device (default: cuda:0, cpu for articulated layouts)')
    p.add_argument('--calibration-arms',default='left,right',help='calibration mode: comma list of arms')
    p.add_argument('--acceptance-object',help='acceptance mode: label of the object to pick and place (default: first rigid object)')
    p.add_argument('--policy-time-limit-s',type=int,default=3600,help='policy time after which no new round starts (60 to 3600 s, default 3600). A call in flight is allowed to finish. From v0.4.31 the model is not told the value or the time used (see --tell-policy-time)')
    p.add_argument('--tell-policy-time',action='store_true',help='show the thinking time to the model as v0.4.30 and earlier did: policy_seconds_used and policy_seconds_allowed in every prompt, the note on what is counted, and the manual sentence "no new call after 40 rounds or 3600s". Off by default from v0.4.31 (user 2026-11-15: the harness keeps the count itself); use it to pair a run with one of those versions')
    p.add_argument('--policy-time-counts',choices=('model','wall'),default='model',help="what --policy-time-limit-s counts. model (default from v0.4.29): only the time the host waits for the model's replies. wall: all time since the first round, tool execution included (the rule of v0.4.24 to v0.4.28)")
    p.add_argument('--vram-wait-s',type=int,default=1800,help='how long to wait for the robot profile\'s GPU memory before refusing to start')
    p.add_argument('--robot',choices=tuple(robot_profile.available()),default='b601',help='robot profile id (robots/<id>.json)')
    p.add_argument('--speed',choices=('standard','fast'),default='standard',help='policy CLI service tier (fast = Codex Fast / provider priority)')
    p.add_argument('--gripper-effort',type=float,default=30.,help='cloth_bench only: per-finger force limit N (asset 30, ARX X5 100)')
    p.add_argument('--bench-trials',type=str,help='cloth_bench only: JSON list of [arm,keypoint,depth_m,opening]')
    p.add_argument('--coarse-link-spheres',action='store_true',help='use the original 30 mm AABB cell spheres for the arm links and palm instead of the manufacturer-mesh fit')
    p.add_argument('--table-plane',choices=('declared','depth_estimate'),default='declared',help='v0.4.9, runs without scene truth: table top for the line executor\'s dip rule. declared = cell constant in workstation.py; depth_estimate = largest horizontal plane in the first head depth image (falls back to declared when the estimate is refused). The planner table slab always uses the declared constant')
    p.add_argument('--egg-anomaly-review', action=argparse.BooleanOptionalAction, default=None,
                   help='host-only independent CLI review of egg anomalies (default on for formal egg runs)')
    p.add_argument('--egg-events-only', action='store_true', help='host-only per-egg grasp and release events')
    p.add_argument('--egg-noise-calibration', type=Path, help='host-only unloaded/loaded bench receipt for the egg contact audit')
    p.add_argument('--no-contact-diagnostics', action='store_true', help='host only: disable contact reports and contact-force views; the private record marks this missing')
    p.add_argument('--private-marker-test',action='store_true',help='v0.4.9 host check (modes without a policy model): tag every row of the private contact, drive, layout, physics and scoring channels with a unique marker and fail the run if it shows up in any tool result or under public/, action-results/, receipts/')
    p.add_argument('--no-line-motion',action='store_true',help='v0.4: keep the stock one-target move executor even when the robot profile enables line motion')
    p.add_argument('--base-offset',default=None,help='B601 cell layout: "inward,forward,up" metres added to both robot bases (inward = toward the table centre line, forward = +y away from the robot side edge, up = pedestal height). Default: the robot profile value, else the upstream ARX placement')
    p.add_argument('--scene-truth-todos',action='store_true',help='full-information feasibility test: also offer scene_read_all, called scene_truth_todos until v0.4.43 (scene USD, every mesh, physics properties, layout, asset metadata and the task definition source in the policy workspace)')
    p.add_argument('--no-program-tool',action='store_true',help='v0.4: do not offer run_program')
    p.add_argument('--task-time-limit',default=None,help="simulated robot-motion time the task may use: 'robodojo' = the task's original limit (its own number of 0.04 s ticks), '<N>x' = N times that limit, a number of seconds, or 'none'. Default from v0.4.42: none in the modes that call a policy model (formal, smoke) - the time limit of such a run is the model's own time, --policy-time-limit-s, and simulated time is not limited (user 2026-11-16; v0.4.22 to v0.4.41 used 4x); robodojo in the host modes. The model is told which applies; the private readout records whether the task was done within the original limit")
    p.add_argument('--self-check-report',action='store_true',help='report format with three more fields per round (target, target_state, previous_step_check: whether the criterion the model itself wrote last round was met). This is the default since v0.4.30 (user 2026-11-15); the flag is kept so that earlier command lines still work')
    p.add_argument('--no-self-check-report',action='store_true',help='the seven-field report of v0.4.26 and earlier (and the default of v0.4.27-v0.4.29); use it to pair a run with one of those')
    p.add_argument('--no-experience-records',action='store_true',help='do not write the experience records of this task run (one record per round in eight parts, host file under experience-records/; written after the run from its own records, never shown to the model)')
    p.add_argument('--clean',action='store_true',help='clean mode: leave out all advice text the harness authors wrote for the model (prompt_mode.py); the tool set is chosen separately')
    p.add_argument('--native-step-limit-scale',type=float,default=1.0,help='multiply the task\'s original native tick limit (step_lim); 1 = original episode length. Recorded as a deviation when not 1')
    p.add_argument('--coarse-finger-spheres',action='store_true',help='use the original 30 mm AABB finger spheres instead of the refined mesh fit')
    p.add_argument('--privileged-scene-info',action='store_true',help='coordinates-open mode: the model may read object poses and sizes from the simulator with the tool scene_read (called scene_truth until v0.4.43; user-requested exception to the isolation rules)')
    p.add_argument('--grasp-journal',action='store_true',help='require the policy to keep /memory/grasp-journal.md')
    p.add_argument('--single-run-memory-hindsight',action='store_true',help='memory: one continuous model conversation for the whole task run (every earlier round and request stays in context). Off = last round in full + digest of earlier rounds')
    p.add_argument('--todos-run-memory-hindsight',action='store_true',help='memory: give the model experience from other task runs (explicit exception to run isolation; sources are listed in the run manifest)')
    p.add_argument('--reach-map',action='store_true',help='add only the generic robot-kinematics reach_map tool')
    p.add_argument('--thin-object-tools',action='store_true',help='add generic reach_map and surface_pinch tools')
    p.add_argument('--model-backends',choices=('disabled','isolated'),default='isolated')
    p.add_argument('--run-all-rounds',action='store_true',help='v0.4.37: the task run ends only on the round limit or on the model declaring finish_episode: task time limit none, no thinking-time limit, and a reply without tool calls is followed by the next round')
    p.add_argument('--spatial-guidance',choices=('first','pointer'),default=None,help='spatial guidance: one paragraph in the opening text and nothing else. Default: off in sensors-only runs; first in runs with a model that open spatial information (--privileged-scene-info), from v0.4.47. first = start every analysis from the spatial facts and say which values were used; pointer = only say where positions, sizes, geometry and coordinates are in this run. The source list follows the mode (no depth line with --no-depth, scene_truth only with --privileged-scene-info). Nothing is held and no tool is added (spatial_guidance.py)')
    p.add_argument('--eval-seed', type=int, choices=(0,1,2), default=0, help='published evaluation layout directory')
    p.add_argument('--layout-id',type=int,default=21)
    p.add_argument('--seed-selection',type=Path)
    p.add_argument('--qualification',type=Path)
    p.add_argument('--mechanism',type=Path)
    p.add_argument('--models-proof',type=Path)
    args=p.parse_args()
    direct = args.mode == 'formal' if args.direct_scene_start is None else args.direct_scene_start
    if direct and args.mode != 'formal':
        p.error('--direct-scene-start is a formal run option')
    admission_mode='open' if args.waive_admission else args.admission_mode
    if args.egg_events_only and (args.task != 'fill_egg_holder' or args.mode not in ('formal', 'smoke') or args.egg_anomaly_review or args.egg_noise_calibration):
        p.error('--egg-events-only requires formal/smoke fill_egg_holder without anomaly review or calibration')
    if args.mode=='calibration':
        # v0.4.32 (Codex review F07): a plan name that does not exist is refused before storage is touched or a run folder is
        # made (names read from the source text, so the launcher does not import the bench).
        import re as _re;_known=sorted(set(_re.findall(r'^    def plan_(\w+)\(self',(HERE/'calibration_bench.py').read_text(),_re.M)))
        _bad=[x for x in args.calibration_plans.split(',') if x not in _known]
        if _bad:raise ValueError('--calibration-plans: unknown plan '+', '.join(_bad)+'; known: '+', '.join(_known))
    ensure_storage()
    selection=None
    if args.seed_selection:
        selection=json.loads(args.seed_selection.read_text())
        if selection.get('task')!=args.task:raise ValueError('seed selection belongs to another task')
        args.layout_id=int(selection['native_environment_seed'])
        if selection.get('eval_seed_directory',0)!=args.eval_seed:raise ValueError('seed selection belongs to another evaluation directory')
    from formal_cli import boundary_fingerprint,_working_tree_provenance
    provenance=_working_tree_provenance()
    current_boundary=boundary_fingerprint()['boundary_fingerprint_sha256']
    waived=bool(args.waive_admission) and args.mode in ('smoke','formal')
    def _parse_passed_proof(path,what):
        doc=json.loads(path.read_text())
        if not isinstance(doc,dict) or doc.get('passed') is not True:
            raise ValueError(what+': the proof did not pass')
        return doc
    qual_doc=None
    if args.mode in ('smoke','formal'):
        if admission_mode=='strict':
            # v0.4.46 (Codex review item 01): proofs are checked for covering the selected robot (formal_cli.proof_covers);
            # until v0.4.45 the all-robot fingerprint of a proof was compared for equality with the selected robot's.
            from formal_cli import proof_covers
            def admitted(q,what):
                covered,why=proof_covers(q,args.robot)
                if q.get('passed') is not True or not covered:raise ValueError(what+(': '+why if why else ': the proof did not pass'))
            if not args.qualification:raise ValueError('current native qualification required')
            proof=json.loads(args.qualification.read_text())
            admitted(proof,'qualification missing/invalidated by source or binary changes')
            # v0.4.48: the native-tool proof is made with one model; it admits runs of that model only
            if proof.get('model')!=args.model:raise ValueError('qualification was made with model %s; this run uses %s'%(proof.get('model'),args.model))
            # v0.4.50 / v0.6.0: fail-closed when robot_design is absent or mismatches the requested robot.
            if not proof.get('robot_design') or proof.get('robot_design')!=args.robot:raise ValueError('qualification missing robot_design or read the public design of robot %s; this run uses %s (make the proof with --robot %s)'%(proof.get('robot_design','missing'),args.robot,args.robot))
            qual_doc=proof
            if args.mode=='formal' and not direct:
                if not args.mechanism:raise ValueError('current mechanism acceptance required')
                admitted(json.loads(args.mechanism.read_text()),'mechanism acceptance missing/stale')
            if args.model_backends=='isolated':
                if not args.models_proof:raise ValueError('current model/boundary proof required')
                models=json.loads(args.models_proof.read_text())
                admitted(models,'model proof missing/stale')
                if models.get('grasp_candidates_compiled_for','b601')!=args.robot:raise ValueError('the SAM3 and Contact-GraspNet proof compiled grasp candidates for robot %s only; for %s this is not verified (start with --model-backends disabled, or waive admission)'%(models.get('grasp_candidates_compiled_for','b601'),args.robot))
        elif admission_mode=='boundary':
            if not args.qualification:raise ValueError('current native qualification required for boundary admission')
            qual_doc=_parse_passed_proof(args.qualification,'qualification')
            proof_bf=qual_doc.get('boundary_fingerprint_sha256') or (qual_doc.get('fingerprint') or {}).get('boundary_fingerprint_sha256')
            if not proof_bf or proof_bf!=current_boundary:
                raise ValueError('qualification boundary_fingerprint_sha256 missing or changed since qualification')
            if args.mechanism:_parse_passed_proof(args.mechanism,'mechanism acceptance')
            if args.models_proof:_parse_passed_proof(args.models_proof,'model proof')
        else:
            if args.qualification:qual_doc=_parse_passed_proof(args.qualification,'qualification')
            if args.mechanism:_parse_passed_proof(args.mechanism,'mechanism acceptance')
            if args.models_proof:_parse_passed_proof(args.models_proof,'model proof')
    layout=ROOT/f'ora-runtime/robodojo-runtime/assets/Assets/Eval_Layout/RoboDojo/arx_x5/{args.eval_seed}/{args.task}_{args.layout_id}.json'
    if args.mode not in ('qualification','models') and not layout.is_file():raise ValueError('layout unavailable')
    run=new_run(f'ora-task-compat/generic/{args.task}',args.mode)
    runtime=run/'runtime';runtime.mkdir(exist_ok=True)
    (runtime/'graphics-compat').symlink_to(ROOT/'ora-runtime/robodojo-runtime/graphics-compat',target_is_directory=True)
    config=dict(task=args.task,action_codec='motion_action_v3',eval_seed=args.eval_seed,layout_id=args.layout_id,model_backends=args.model_backends,
        correct_table_proxy=True,support_base_contact=True,runtime_directory=str(runtime),output_root=str(run),
        robodojo_root=str(ROOT/'ora-runtime/robodojo-runtime/source/RoboDojo'),asset_root=str(ROOT/'ora-runtime/robodojo-runtime/assets/Assets'),
        physics_device='cuda:0',renderer_gpu=0,accept_eula=True,headless=True,
        required_revision='ee67a1468510da7624a089164402359f2afc72c8',required_asset_revision='a14409d7fae673c00499e01fd88b4457df6351b1',
        required_isaaclab_revision='afca7b09d60d8beb9c1cb28b43066499940b969b',required_curobo_revision='d17b54ce32cba095c0b000c4c58777075d11de0e',
        required_xpolicylab_revision='432f82b1758c5b1202e42a3dfe014546dbc50871',
        workspace_bounds_m={'x':[-1.5,1.5],'y':[-1.5,1.5],'z':[-.5,1.5]},
        contact_approach_route='global_precontact_then_local',b601_motion_profile='adaptive',execution_capture={'enabled':False})
    profile=robot_profile.load(args.robot)
    toolset=args.toolset or {'v1':'classic','v2':'composite'}.get(args.harness,'composite')
    explicit_skill_mode=any(a=='--skill-mode' or a.startswith('--skill-mode=') for a in sys.argv[1:])
    skill_mode=args.skill_mode
    config['robot']=args.robot
    config['toolset']=toolset
    config['skill_mode']=skill_mode
    if args.model.startswith(('deepseek','gemini-')) and args.speed!='standard':raise ValueError('--speed fast is a Codex service tier; not available for deepseek or gemini models')
    config['protocol_notes']=bool(args.protocol_notes)
    if args.acceptance_object:config['acceptance_object']=args.acceptance_object
    config['harness_release']=HARNESS_RELEASE
    config['policy_model']=args.model;config['policy_model_provider']='agy' if args.model.startswith('gemini-') else ('deepseek' if args.model.startswith('deepseek') else 'codex')
    config['harness_commit']=harness_commit()
    config['admission_mode']=admission_mode
    config['source_provenance']=provenance
    config['collection_batch']=args.collection_batch
    config['direct_scene_start']=bool(direct)
    if direct:
        config['scene_precheck']={'status':'skipped_by_user','measured':False,'passed':None}
        config['mechanism_admission']={'status':'skipped_by_user','measured':False,'passed':None}
    if profile['session']!='b601_swap':config.pop('b601_motion_profile')
    config['thin_object_tools']=bool(args.thin_object_tools)
    config['reach_map_tool']=bool(args.reach_map) or args.mode in ('acceptance','v2check','calibration')
    config['grasp_journal']=bool(args.grasp_journal)
    config['privileged_scene_info']=bool(args.privileged_scene_info)
    if args.scene_truth_todos and not args.privileged_scene_info:raise ValueError('--scene-truth-todos needs --privileged-scene-info')
    config['scene_truth_todos']=bool(args.scene_truth_todos)
    import memory_modes
    config[memory_modes.SINGLE]=bool(args.single_run_memory_hindsight);config[memory_modes.ALL_RUNS]=bool(args.todos_run_memory_hindsight)
    memory_modes.require_implemented(config);config['memory']=memory_modes.describe(config)
    import workstation
    if args.table_plane=='depth_estimate' and (args.privileged_scene_info or args.no_depth):raise ValueError('--table-plane depth_estimate is for runs without scene truth and needs the depth camera')
    config['table_plane_source']=args.table_plane
    if args.private_marker_test and args.mode not in ('acceptance','v2check','calibration','mechanism'):raise ValueError('--private-marker-test is for host modes without a policy model')
    config['private_marker_test']=bool(args.private_marker_test)
    config['egg_anomaly_review'] = args.egg_anomaly_review if args.egg_anomaly_review is not None else args.mode == 'formal' and args.task == 'fill_egg_holder'
    if args.egg_events_only:
        config['egg_events_only'] = True
        config['egg_anomaly_review'] = False
    if args.egg_noise_calibration:
        from isaac_storage import atomic_write_bytes
        from egg_audit import calibration_path
        audit = run / 'private-egg-audit'
        audit.mkdir(mode=0o700, exist_ok=True)
        atomic_write_bytes(audit/'noise-calibration.json', calibration_path(args.egg_noise_calibration).read_bytes(), mode=0o600)
    config['contact_diagnostics']=not args.no_contact_diagnostics
    config['table_plane']=workstation.for_config(config)
    if args.no_depth and args.model_backends!='disabled':raise ValueError('--no-depth needs --model-backends disabled (SAM3 and the grasp model read depth)')
    config['depth_camera']=not args.no_depth
    # v0.4.47 (user 2026-11-17): a run with a model that opens spatial information always carries spatial guidance; level first unless one is named
    import spatial_guidance
    level,set_by=spatial_guidance.level_for_launch(args.spatial_guidance,bool(args.privileged_scene_info),args.mode in ('smoke','formal'))
    if level:config['spatial_guidance']=level;config['spatial_guidance_set_by']=set_by
    config['refined_finger_spheres']=bool(profile['refined_finger_spheres']) and not args.coarse_finger_spheres
    config['refined_link_spheres']=bool(profile.get('refined_link_spheres')) and not args.coarse_link_spheres
    # v0.4: straight-line streamed single-arm moves (line_motion.py); robot profile opts in.
    config['line_motion']=bool(profile.get('line_motion')) and not args.no_line_motion
    offset=args.base_offset if args.base_offset is not None else (profile.get('cell_layout') or {}).get('base_offset_inward_forward_up_m')
    if offset is not None and profile['session']=='b601_swap':
        dx,dy,dz=[float(v) for v in (offset.split(',') if isinstance(offset,str) else offset)]
        if abs(dx)>.3 or abs(dy)>.3 or not -.05<=dz<=.4:raise ValueError('--base-offset outside the supported range')
        if (dx,dy,dz)!=(0.,0.,0.):config['robot_base_offset_m']={'left':[dx,dy,dz],'right':[-dx,dy,dz]}
    # v0.4: the policy may submit a closed-loop program of tool calls (program_tools.py); composite tool set only.
    config['program_tool']=toolset=='composite' and not args.no_program_tool
    # Original RoboDojo episodes end after step_lim native ticks (0.04 s each). A scale other than 1 is a declared deviation.
    if args.native_step_limit_scale<=0:raise ValueError('--native-step-limit-scale must be positive')
    config['native_step_limit_scale']=float(args.native_step_limit_scale)
    import limits as _limits
    given=args.task_time_limit is not None
    limit=str(args.task_time_limit).strip().lower() if given else (_limits.MODEL_RUN_DEFAULT if args.mode in _limits.POLICY_MODEL_MODES and args.native_step_limit_scale==1.0 else 'robodojo')
    if limit in ('robodojo','none'):config['task_time_limit']={'rule':limit}
    elif limit.endswith('x'):
        factor=float(limit[:-1])
        if not .1<=factor<=100:raise ValueError('--task-time-limit: the multiple must be between 0.1x and 100x')
        config['task_time_limit']={'rule':'robodojo'} if factor==1.0 else {'rule':'multiple','factor':factor}
    else:
        seconds=float(limit)
        if not 1<=seconds<=36000:raise ValueError('--task-time-limit: robodojo, <N>x, none, or 1 to 36000 seconds')
        config['task_time_limit']={'rule':'custom','seconds':seconds,'ticks':int(round(seconds/.04))}
    config['task_time_limit']['chosen_by']='command line' if given else 'default for this mode'
    if given and limit!='robodojo' and args.native_step_limit_scale!=1.0:raise ValueError('use either --task-time-limit or --native-step-limit-scale')
    # Clean mode: the advice texts are off; switches that exist only to add instructions cannot be combined with it.
    # v0.4.24 (user 2026-11-13, a batch with a 90 minute limit): the per-run policy time is a switch; it was fixed at 3600 s.
    if not 60<=args.policy_time_limit_s<=3600:raise ValueError('--policy-time-limit-s must be between 60 and 3600')
    config['policy_time_limit_s']=int(args.policy_time_limit_s)
    # v0.4.37 (user 2026-11-16: "不能提前结束，至少跑满限制的轮次，除非模型认为任务完成"): a model run ends on the round limit or on the
    # model's own finish_episode only. No task time limit, no thinking-time limit, and a reply without tool calls does not end it.
    if args.run_all_rounds:
        if given and limit!='none':raise ValueError('--run-all-rounds sets the task time limit to none; do not give another --task-time-limit')
        config['run_all_rounds']=True;config['task_time_limit']={'rule':'none','chosen_by':'--run-all-rounds'};config['policy_time_limit_s']=None
    if args.task in NO_SETTLE_GATE_TASKS:config['accept_unsettled_layout']=True
    # v0.4.29 (user 2026-11-15): the limit counts the model's own time; 'wall' is the rule of v0.4.24-v0.4.28 (tool execution counted too).
    config['policy_time_counts']=args.policy_time_counts
    config['tell_policy_time']=bool(args.tell_policy_time)   # v0.4.31
    config['clean_prompts']=bool(args.clean)
    # v0.4.27 (user 2026-11-15): the report's three extra fields and the after-run experience records are switches.
    # v0.4.30 (user 2026-11-15: "报告加三项"默认打开): on unless --no-self-check-report. A config without the key (a run of v0.4.26
    # or earlier, or a caller that builds its own config) still means off.
    if args.self_check_report and args.no_self_check_report:raise SystemExit('--self-check-report and --no-self-check-report were both given')
    config['self_check_report']=not args.no_self_check_report;config['experience_records']=not args.no_experience_records
    # v0.4.23 (Codex review R3): --thin-object-tools adds real tools (reach_map, surface_pinch), so it must be combinable with
    # --clean for "same tools, text differs" pairs; its manual and descriptions carry guide marks now.
    if args.clean and (args.protocol_notes or args.grasp_journal):
        raise ValueError('--clean cannot be combined with --protocol-notes or --grasp-journal (they only add instructions)')
    # Isaac Sim 5.1 SingleArticulation.dof_properties converts CUDA tensors with
    # numpy and fails under GPU physics; articulated layouts use CPU physics.
    if layout.is_file():
        sections=json.loads(layout.read_text())
        if sections.get('Articulation') and not sections.get('Garment'):
            config['physics_device']='cpu';config['physics_device_reason']='layout has articulations (GPU dof_properties numpy conversion fails)'
    # Robot profile may require CPU PhysX (B601: GPU contact generation misses finger/table contacts for the left arm,
    # measured 2026-11-10). Garment and fluid layouts need GPU physics and keep it; that gap is recorded in the run config.
    want=(profile.get('physics') or {}).get('device')
    if want=='cpu' and config.get('physics_device')!='cpu':
        needs_gpu=False
        if layout.is_file():
            sections=json.loads(layout.read_text());needs_gpu=bool(sections.get('Garment'))   # v0.4.37: RoboDojo creates fluid objects only under CPU physics (scene_manager.py); a fluid layout no longer forces the GPU
        if needs_gpu:config['physics_device_reason']='layout needs GPU physics (garment); robot profile asks for cpu: finger/table contact is NOT reliable in this run'
        else:config['physics_device']='cpu';config['physics_device_reason']='robot profile physics.device=cpu'
    if layout.is_file() and json.loads(layout.read_text()).get('Fluid') and not json.loads(layout.read_text()).get('Garment') and config.get('physics_device')!='cpu':
        config['physics_device']='cpu';config['physics_device_reason']='layout has fluid: RoboDojo creates fluid objects only under CPU physics'
    if args.physics_device:config['physics_device']=args.physics_device;config['physics_device_reason']='forced by --physics-device'
    if args.mode in ('acceptance','v2check') and not explicit_skill_mode:
        config['skill_mode']='legacy_composite';config['toolset']='composite';toolset='composite'
    if args.mode=='calibration':
        # Host-only robot calibration bench: dedicated gauge blocks, no models, no policy.
        from calibration_gauges import gauge_set
        if args.model_backends!='disabled':raise ValueError('calibration mode runs without perception/grasp models (--model-backends disabled)')
        config.update(calibration_gauges=gauge_set(),calibration_plans=args.calibration_plans.split(','),calibration_arms=args.calibration_arms.split(','),
                      reach_map_tool=True,toolset='composite',
                      **({'skill_mode':'legacy_composite'} if not explicit_skill_mode else {}),
                      # verified pinch sites are reused between bench runs of the same robot and scene (each run still re-probes them)
                      calibration_site_cache=str(run.parent.parent.parent/'_ops'/f'calib-site-{args.robot}-{args.task}-{args.layout_id}'))
        toolset=config['toolset']
    if args.mode=='cloth_bench':
        config['bench_gripper_effort_N']=args.gripper_effort
        if args.bench_trials:config['bench_trials']=json.loads(args.bench_trials)
    if layout.is_file():
        import hashlib
        config['layout_sha256']=hashlib.sha256(layout.read_bytes()).hexdigest()
    save(run/'config.json',config)
    save(run/'request.json',{'mode':args.mode,'seed_mapping':{'eval_seed':args.eval_seed,'native_environment_seed':args.layout_id},
        'model':args.model,'effort':'high','speed':args.speed,'robot':args.robot,'toolset':toolset,'skill_mode':config['skill_mode'],'protocol_notes':bool(args.protocol_notes),'clean_prompts':bool(args.clean),'tell_policy_time':bool(args.tell_policy_time),'task_time_limit':config['task_time_limit'],'harness_release':HARNESS_RELEASE,'max_model_calls':40,'max_new_call_wall_seconds':config['policy_time_limit_s'],'policy_time_counts':config['policy_time_counts'],
        'model_call_timeout':None,'fresh_run':True,'formal_benchmark':False})
    save(run/'storage-binding.json',{'mount':mount_info(run),'storage_uuid':STORAGE_UUID,'fallback':False})
    if direct:
        save(run/'mechanism-admission.json',config['mechanism_admission'])
    if args.qualification:
        if qual_doc is None:qual_doc=json.loads(args.qualification.read_text())
        proof_bf=qual_doc.get('boundary_fingerprint_sha256') or (qual_doc.get('fingerprint') or {}).get('boundary_fingerprint_sha256')
        proof_commit=qual_doc.get('git_commit') or (qual_doc.get('source_provenance') or {}).get('git_commit')
        save(run/'qualification-binding.json',{
            **qual_doc,
            'admission_mode':admission_mode,
            'boundary_matched':bool(proof_bf and proof_bf==current_boundary),
            'robot_matched':qual_doc.get('robot_design')==args.robot,
            'model_matched':qual_doc.get('model')==args.model,
            'commit_matched':(proof_commit==provenance.get('git_commit')) if (proof_commit is not None and provenance.get('git_commit') is not None) else None,
            'dirty':provenance.get('dirty'),
        })
    if args.models_proof:save(run/'models-binding.json',json.loads(args.models_proof.read_text()))
    if selection:save(run/'seed-selection.json',selection)
    ticket = None
    mount = ROOT / '.isaac-test-data'
    if args.mode in ('formal', 'smoke', 'acceptance', 'calibration', 'v2check', 'cloth_bench'):
        from collection_v1 import start, VERSIONS
        revision = config['harness_commit']
        ticket = start(run, mount, version=VERSIONS[0], mode=args.mode,
                       commit=revision['commit'], clean=revision.get('dirty') is False,
                       direct_scene_start=config.get('direct_scene_start',False),
                       register_batch=bool(args.collection_batch),
                       batch_id=args.collection_batch)
    code = None
    try:
        code = _run_worker(args, run, runtime, profile, waived)
        return code
    finally:
        if ticket:
            from collection_run import finish
            try:
                finish(run, mount, code if code is not None else 1,
                       register_batch=bool(args.collection_batch),
                       batch_id=args.collection_batch)
            except Exception as exc:
                save(run/'launch-status.json', {'state':'collection_failed','returncode':code,'finished':time.time(),
                                                'error':f'{type(exc).__name__}: {exc}'})
                raise
            status = json.loads((run/'launch-status.json').read_text())
            if status.get('state') == 'collecting':
                save(run/'launch-status.json', {**status, 'state':'exited', 'finished':time.time()})
            print('EXIT',code,run,flush=True)


def _run_worker(args, run, runtime, profile, waived):
    # v0.4.23 (Codex review R1): identity first. The waits below (GPU lock, free memory) can take 30 minutes; a queue that is
    # restarted meanwhile must be able to see that this launcher is alive.
    try:_pid_start=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]
    except Exception:_pid_start=None
    save(run/'launch-status.json',{'state':'starting','mode':args.mode,'pid':os.getpid(),'pid_start':_pid_start,'started':time.time()})
    print('RUN',run,flush=True)
    raw=subprocess.check_output(['bash','-c','source "$1" && env -0', 'zrh-env', str(ROOT / 'claude-work/runtime/no-wrapper-environment.sh')])
    env=worker_environment(dict(item.decode().split('=',1) for item in raw.split(b'\0') if item))
    env.update(PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='0',
        PYTHONPATH=os.pathsep.join([str(HERE),str(ROOT/'work/ora-b601-pickup'),str(ROOT/'ORA'),str(ROOT/'work')]),
        ISAAC_EXPERIMENT_RUN_ROOT=str(run),TORCH_EXTENSIONS_DIR=str(runtime/'cache/torch-extensions'),
        TMPDIR=str(runtime/'tmp'))
    (runtime/'tmp').mkdir(exist_ok=True)
    python=ROOT/'ora-runtime/robodojo-runtime/env/bin/python'
    save(run/'native-library-preflight.json',verify_libraries(python,env))
    from gpu_lease import LOCK_PATH
    lockpath=Path(f'/run/user/{os.getuid()}/ora-b601-generic-{run.name}.lock') if args.parallel else LOCK_PATH
    env['B601_GPU_LOCK_PATH']=str(lockpath)
    if waived:save(run/'admission-waiver.json',{'waived_by_user':True,'instruction':'standing user instruction (2026-11-03): skip the admission chain and start immediately; proofs marked waived','proofs_supplied':{k:str(v) if v else None for k,v in (('qualification',args.qualification),('models',args.models_proof),('mechanism',args.mechanism))}})
    save(run/'gpu-lease-mode.json',{'parallel':bool(args.parallel),'lock':str(lockpath),'model_load_lock':f'/run/user/{os.getuid()}/ora-b601-generic-model-load.lock'})
    ipc_directory(run.name)
    with lockpath.open('a+') as lock:
        if args.mode!='qualification':
            queued=time.time()
            print('WAIT_GPU_LOCK',flush=True);fcntl.flock(lock,fcntl.LOCK_EX)
            ensure_storage()
            env.update(B601_TASK_GPU_LOCK_OWNER=run.name,B601_TASK_GPU_LOCK_FD=str(lock.fileno()))
            from gpu_lease import memory
            # GPU-memory admission (v0.3): a run that starts without room crashes itself and its neighbours.
            res=profile['resources'];need=int((res['vram_gib_with_models'] if args.model_backends=='isolated' else res['vram_gib'])*1024+1024)
            waited=0;gpu=memory()
            while gpu['free_MiB']<need and waited<args.vram_wait_s:
                time.sleep(20);waited+=20;gpu=memory()
            save(run/'gpu-admission.json',{**gpu,'need_MiB':need,'waited_s':waited,'admitted':gpu['free_MiB']>=need,'robot':args.robot})
            if gpu['free_MiB']<need and args.mode not in ('qualification','models'):
                save(run/'launch-status.json',{'state':'refused','reason':'insufficient_gpu_memory','need_MiB':need,'free_MiB':gpu['free_MiB'],'finished':time.time()})
                print('REFUSED insufficient_gpu_memory',need,gpu['free_MiB'],run,flush=True)
                return 3
            save(run/'gpu-lease.json',{'lock':str(lockpath),'queued_at':queued,'acquired_at':time.time(),
                'worker_inherits_lock':True,'model_processes_share_worker_lifetime_lease':True})
        save(run/'launch-status.json',{'state':'running','mode':args.mode,'pid':os.getpid(),'pid_start':_pid_start,'started':time.time()})
        script={'qualification':'qualify_formal.py','models':'qualify_models.py'}.get(args.mode,'formal_worker.py')
        with (run/'worker.log').open('w') as log:
            code=subprocess.call([str(python),'-B',str(HERE/script),'--run',str(run),'--mode',args.mode],env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),) if args.mode!='qualification' else ())
        state = 'collecting' if (run/'collection-start.json').exists() else 'exited'
        save(run/'launch-status.json',{'state':state,'returncode':code,'finished':time.time()})
    if state == 'exited':
        print('EXIT',code,run,flush=True)
    return code


if __name__=='__main__':raise SystemExit(main())
