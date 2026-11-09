"""Private engineering diagnostics, never an LLM policy or task demonstration.

The frozen B601 adapter is reused read-only. All task truth, reach probes and
diagnostic programs remain host-only and must not be mounted into future CLI.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import sys
import time
import traceback
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
COMMON = ROOT/'work/ora-b601-pickup'
sys.path[:0] = [str(HERE), str(COMMON), str(ROOT/'ORA'), str(ROOT/'work')]


def save(path, value):
    tmp = path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False,
        default=lambda x: x.tolist() if hasattr(x,'tolist') else str(x))+'\n')
    tmp.replace(path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);args=p.parse_args()
    from isaac_storage import require_data_path
    run=require_data_path(args.run)
    # Shared readback helpers use Path.write_text. Make their JSON writes atomic
    # in this process, without changing their files or any other task process.
    original_write=Path.write_text
    def atomic_json_write(path,data,*a,**kw):
        if path.suffix=='.json' and path.is_relative_to(run):
            temp=path.with_name(path.name+'.atomic-'+uuid.uuid4().hex)
            count=original_write(temp,data,*a,**kw);temp.replace(path);return count
        return original_write(path,data,*a,**kw)
    Path.write_text=atomic_json_write
    from bootstrap import bind_process_paths
    paths=bind_process_paths(run/'runtime')
    save(run/'process-paths.json',paths)
    denied=[]
    def audit_hook(event, arguments):
        if event=='import' and any(str(arguments[0]).startswith(x) for x in ('sam3','contact_graspnet','contact_graspnet_pytorch')):
            denied.append({'event':event,'module':str(arguments[0])});raise RuntimeError('Learned grasp/segmentation model forbidden in compatibility run')
        if event=='open':
            path=str(arguments[0])
            if ('sam3' in path.lower() or 'contact_graspnet' in path.lower()) and path.endswith(('.pt','.pth','.safetensors','.ckpt')):
                denied.append({'event':event,'path':path});raise RuntimeError('Model checkpoint load forbidden')
        if event=='socket.connect' and isinstance(arguments[1],tuple) and len(arguments[1])>1 and arguments[1][1] in (8114,8115):
            denied.append({'event':event,'address':str(arguments[1])});raise RuntimeError('Perception service access forbidden')
    sys.addaudithook(audit_hook)
    from audit_sources import audit,digest
    source=audit();save(run/'cpu-source-audit.json',source)
    save(run/'task-source-hashes-at-worker-start.json',{p.name:digest(p) for p in HERE.glob('*.py')})
    import prepare_visual_physics_assets as repaired
    robot_meta=json.loads(repaired.ROBOT.with_suffix('.json').read_text())
    assert digest(repaired.ROBOT)==robot_meta['sha256']
    # Never rebuild or alter shared generated assets; vial is metadata-only.
    repaired.prepare=lambda:(repaired.ROBOT,repaired.VIAL)
    import faulthandler
    faulthandler.enable(all_threads=True)
    from adapter import make_session
    config=json.loads((run/'config.json').read_text())
    s=None;code=1;results={'host_only':True,'llm_called':False,'task_success_tested':False,
        'models_loaded_by_this_run':False,'checks':{},'errors':[]}
    started=time.monotonic();frames=[];motion_active=None;last_capture=0.
    try:
        import numpy as np
        import torch
        from scipy.spatial.transform import Rotation
        from PIL import Image,ImageDraw
        from ora.environment.backends.robodojo import start_gate
        gate_cache=run/'runtime/cache/start-gate';gate_cache.mkdir(parents=True,exist_ok=True)
        start_gate.root=lambda:gate_cache
        s=make_session(config,run);start=s.start();env=s.environment
        import subprocess
        save(run/'gpu-during.json',{'worker_pid':os.getpid(),
            'gpu':subprocess.check_output(['nvidia-smi'],text=True,timeout=60),
            'compute_processes':subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],text=True,timeout=60)})
        import omni.usd
        import usdrt
        from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema
        stage=omni.usd.get_context().get_stage()
        save(run/'start.json',start)
        results['checks']['start']={'passed':True,'instruction':s._task_instruction(),
            'scene_registration':s._scene_registration(),'original_evaluator':True}
        save(run/'runtime-proprioception.json',s._proprioception())
        save(run/'drive-readback.json',s.drive_diagnostics.config)
        def a(v):return v.detach().cpu().numpy() if hasattr(v,'detach') else np.asarray(v)
        lm=env.scene_manager.layout_manager
        def blocks():
            out=[]
            for label in ('block_0','block_1','block_2'):
                name=lm.get_instance_name(label=label,env_idx=0)
                pos,quat=lm.get_instance_pose(inst_name=name,env_idx=0)
                out.append({'label':label,'instance':name,'position_m':a(pos).tolist(),'orientation_wxyz':a(quat).tolist(),
                            'metadata':lm.get_instance_metadata(inst_name=name,env_idx=0)})
            return out
        initial_blocks=blocks();save(run/'private-initial-blocks.json',initial_blocks)
        object_contact_view=None;object_contact_rows=[];object_contact_error=None
        try:
            body_paths=[lm.get_scene_object(0,b['instance']).prim_path for b in initial_blocks]
            filters=[]
            for prim in stage.Traverse():
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):filters.append(str(prim.GetPath()))
                elif prim.HasAPI(UsdPhysics.CollisionAPI):
                    parent=prim.GetParent()
                    while parent and not parent.HasAPI(UsdPhysics.RigidBodyAPI):parent=parent.GetParent()
                    if not parent:filters.append(str(prim.GetPath()))
            filters=sorted(set(filters))
            art=env.robot_manager.robot_key[0]
            object_contact_view=art._physics_sim_view.create_rigid_contact_view(body_paths,
                filter_patterns=[filters]*len(body_paths),max_contact_data_count=8192)
            assert object_contact_view.sensor_count==len(body_paths) and object_contact_view.filter_count==len(filters)
        except Exception as exc:object_contact_error=repr(exc)
        initial=s._proprioception()
        def evaluator():
            fp=env.reward_manager.func_parser
            return {'stacked':float(fp.is_stacked({'env_idx':0,'label_list':['block_0','block_1','block_2'],
                'xy_threshold':env._stacked_xy_thresholds()[0],'in_order':False,'z_threshold':None})),
                'both_arms_home':float(fp.all_robot_back_to_origin({'env_idx':0,'pos_threshold':.15,'rot_threshold':20})),
                'grippers_open':float(fp.is_all_gripper_open({'env_idx':0,'open_threshold':.8}))}
        save(run/'evaluator-before.json',evaluator())
        # Collision attributes, raw source bounds and live positions are distinct.
        collision=[];cache=UsdGeom.XformCache()
        for prim in stage.Traverse():
            if not prim.HasAPI(UsdPhysics.CollisionAPI):continue
            box=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_,UsdGeom.Tokens.render,UsdGeom.Tokens.proxy]).ComputeWorldBound(prim).ComputeAlignedRange()
            collision.append({'path':str(prim.GetPath()),'type':str(prim.GetTypeName()),
                'collision_enabled':UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get(),
                'approximation':UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() if prim.HasAPI(UsdPhysics.MeshCollisionAPI) else None,
                'contact_offset':PhysxSchema.PhysxCollisionAPI(prim).GetContactOffsetAttr().Get(),
                'rest_offset':PhysxSchema.PhysxCollisionAPI(prim).GetRestOffsetAttr().Get(),
                'usd_bound_min':list(box.GetMin()),'usd_bound_max':list(box.GetMax()),
                'bounds_caveat':'USD bounds may be stale for dynamic bodies; not penetration evidence'})
        save(run/'collision-inventory.json',collision)
        stage.Flatten().Export(str(run/'private-initial-scene.usdc'))
        def snapshot(label):
            obs,_=s.observe(run/'observations');folder=run/'observations'/obs['observation_id']
            stats={}
            for camera in ('head','left_wrist','right_wrist'):
                rgb=np.asarray(Image.open(folder/camera/'rgb.png'))
                depth=np.load(folder/camera/'depth-m.npy',allow_pickle=False)
                good=np.isfinite(depth)&(depth>0)
                stats[camera]={'rgb_shape':list(rgb.shape),'rgb_std':float(rgb.std()),'depth_shape':list(depth.shape),
                    'depth_dtype':str(depth.dtype),'valid_fraction':float(good.mean()),
                    'range_m':[float(depth[good].min()),float(depth[good].max())] if good.any() else None}
                Image.fromarray(rgb).save(run/(label+'-'+camera+'.png'))
            geometry=env.capture_manager._robot_geometry_gate()
            hierarchy=env.camera_manager.cameras[0][0]._prim_view._get_fabric_hierarchy()
            hierarchy.update_world_xforms();fabric_rows=[]
            for arm,robot in s.robots.items():
                art=env.robot_manager.robot_key[env.robot_manager.robot_list.index(robot)]
                for path,pose in zip(art.root_physx_view.link_paths[0],a(art.root_physx_view.get_link_transforms())[0]):
                    physical=np.eye(4);physical[:3,3]=pose[:3]
                    physical[:3,:3]=Rotation.from_quat(pose[3:]).as_matrix()
                    rendered=np.asarray(hierarchy.get_world_xform(usdrt.Sdf.Path(path)),dtype=float).T
                    pe=float(np.linalg.norm(rendered[:3,3]-physical[:3,3]))
                    re=float(Rotation.from_matrix(physical[:3,:3].T@rendered[:3,:3]).magnitude())
                    fabric_rows.append({'arm':arm,'link':path,'position_error_m':pe,'rotation_error_rad':re,
                        'passed':pe<.0005 and re<.002})
            value={'observation_id':obs['observation_id'],'path':str(folder),'cameras':stats,
                'render_geometry':geometry,'all_link_fabric_vs_physx':fabric_rows,
                'proprioception':s._proprioception(),'blocks':blocks()}
            save(run/(label+'-snapshot.json'),value)
            print('SNAPSHOT',label,stats,flush=True)
            return value
        snap=snapshot('initial')
        results['checks']['cameras']={'passed':all(v['valid_fraction']>0 and v['rgb_std']>0 for v in snap['cameras'].values()),
            'calibration_source':'current simulated renderer and measured robot links; not physical calibration',
            'initial':snap['cameras'],'robot_render_gate':snap['render_geometry']}
        # Measure gravity hold with existing drive targets and no object commands.
        s.drive_diagnostics.context={'action_id':'gravity-hold','segment':'host_diagnostic'}
        for _ in range(250):
            env.sim_step(render=False)
            if object_contact_view is not None and object_contact_error is None:
                try:
                    forces,points,normals,separations,counts,starts=map(a,object_contact_view.get_contact_data(dt=.004))
                    for i,j in np.argwhere(counts>0):
                        start=int(starts[i,j]);count=int(counts[i,j]);end=start+count
                        if end>len(forces):raise RuntimeError('Contact buffer overflow')
                        object_contact_rows.append({'physics_step':s._clock(),'actor0':body_paths[i],'actor1':filters[j],
                            'contacts':[{'normal_force_N':float(forces[k].item()),'separation_m':float(separations[k].item()),
                                'position':points[k].tolist()} for k in range(start,end)]})
                except Exception as exc:object_contact_error=repr(exc)
        s.drive_diagnostics.context=None
        save(run/'private-block-contact-samples.json',object_contact_rows)
        separations=[c['separation_m'] for row in object_contact_rows for c in row['contacts']]
        results['checks']['initial_block_contacts']={'sampled_physics_steps':250,'contact_pair_events':len(object_contact_rows),
            'minimum_reported_separation_m':min(separations) if separations else None,'error':object_contact_error,
            'no_tunnelling_certificate':False,'scope':'fresh 1s hold; only these instrumented block/filter pairs'}
        held=s._proprioception();drift={}
        for arm in ('left','right'):
            before=initial['end_effectors'][arm];after=held['end_effectors'][arm]
            drift[arm]={'tcp_drift_m':float(np.linalg.norm(np.array(before['pose_xyz_xyzw'][:3])-after['pose_xyz_xyzw'][:3])),
                'max_joint_drift_rad':float(np.max(np.abs(np.array(before['arm_joint_qpos'])-after['arm_joint_qpos'])))}
        results['checks']['gravity_hold']={'simulation_seconds':1.,'drift':drift,'passed':all(v['tcp_drift_m']<.005 for v in drift.values())}
        save(run/'gravity-hold.json',results['checks']['gravity_hold'])
        # Source collision dimensions are exact for cubes; live centre checks
        # flag gross floating/sinking but do not replace contact separation.
        settled=blocks();save(run/'private-settled-blocks.json',settled)
        layout=json.loads((Path(config['asset_root'])/f"Eval_Layout/RoboDojo/arx_x5/0/stack_blocks_{s.layout_id}.json").read_text())
        table=layout['Table'];table_z=table['default_pos'][2]+table['scale'][2]/2
        table_proxy=[]
        for arm,robot in s.robots.items():
            planner=env.robot_manager.ik_solver[robot.robot_name]
            proxy=planner.scene_model['cuboid']['table']
            proxy_top=float(robot.entity_origin_pose[2])+float(proxy['pose'][2])+float(proxy['dims'][2])/2
            table_proxy.append({'arm':arm,'physical_table_top_world_m':table_z,'planner_table_top_world_m':proxy_top,
                'difference_m':proxy_top-table_z,'passed':abs(proxy_top-table_z)<.001})
        save(run/'planning-table-readback.json',table_proxy)
        results['checks']['planning_table_proxy']={'passed':all(row['passed'] for row in table_proxy),'rows':table_proxy,
            'scope':'source planner proxy readback; does not modify physical table or silently relax collision checks'}
        support=[]
        for b,src in zip(settled,layout['Rigid']['block']):
            size=json.loads((Path(config['asset_root'])/'Object/RoboDojo/Rigid/block'/f"{src['category_idx']:05d}"/'metadata.json').read_text())['geometry']['aligned_bbox']['extents']
            gap=b['position_m'][2]-size[2]/2-table_z
            support.append({'label':b['label'],'bottom_minus_table_top_m':gap,'live_centre_z_m':b['position_m'][2],
                'classification':'within_2mm_geometric_support_check' if abs(gap)<.002 else 'needs_contact_review'})
        results['checks']['block_support']={'table_top_m':table_z,'rows':support,'contact_penetration_certificate':False}
        save(run/'block-support-check.json',results['checks']['block_support'])
        # Host truth is used only for engineering reach probes, never sent to a model.
        from ora.environment.backends.robodojo.ik import solve_ik,sdk_candidates
        manager=env.robot_manager
        probes=[]
        topdown=np.array([[0.,1.,0.],[0.,0.,-1.],[-1.,0.,0.]])
        for arm in ('left','right'):
            robot=s.robots[arm];planner=manager.ik_solver[robot.robot_name]
            current=s._proprioception()['end_effectors'][arm]['arm_joint_qpos']
            points=[(b['label'],b['position_m'][0],b['position_m'][1],b['position_m'][2]-.0075) for b in settled]
            clear_candidates=[]
            for x,y in ((.2,-.1),(-.2,-.1),(0.,.1)):
                clearance=min(float(np.linalg.norm(np.array([x,y])-b['position_m'][:2]))-size[0]/2 for b in settled)
                if clearance>.09:clear_candidates.append((x,y,clearance))
            for index,(x,y,clearance) in enumerate(clear_candidates[:1]):
                points += [(f'empty_stack_{index}_level_{i}',x,y,table_z+size[2]/2+size[2]*i-.0075) for i in range(3)]
            for name,x,y,z in points:
                admitted_hover=None
                for dz in (.08,0.):
                    variants=[]
                    contact_heights=(0.,) if dz else (0.,.005,min(.01,size[2]/2-.005))
                    for contact_height,yaw,tilt in [(h,yaw,tilt) for h in contact_heights
                            for tilt in (0.,20.,-20.,35.,-35.) for yaw in (0.,90.,180.,270.)]:
                        rotation=Rotation.from_euler('z',yaw,degrees=True).as_matrix()@Rotation.from_euler('x',tilt,degrees=True).as_matrix()@topdown
                        tcp=np.array([x,y,z+dz+.0075+contact_height])+.0075*rotation[:,0]
                        pose=[*tcp,*Rotation.from_matrix(rotation).as_quat()]
                        seed=admitted_hover if dz==0. and admitted_hover is not None else current
                        endpoint=sdk_candidates(planner,seed,pose,robot.entity_origin_pose)
                        # Full selection records path rejection separately from IK.
                        selected=(solve_ik(s,arm,pose,current=seed) if endpoint['success'].any() else
                            {'ik_status':'Fail','ik_selection':{'outcome':'sdk_not_converged_or_infeasible'}})
                        variants.append({'yaw_deg':yaw,'tilt_deg':tilt,'contact_height_offset_m':contact_height,
                            'pose':pose,'sdk_success_count':int(endpoint['success'].sum()),
                            'sdk_feasible_count':int(endpoint['feasible'].sum()),
                            'read_only_staging_seed':bool(dz==0. and admitted_hover is not None),
                            'selection':selected})
                        if selected['ik_status']=='Success':
                            if dz==.08:admitted_hover=selected['joint_target']
                            break
                    probes.append({'arm':arm,'site':name,'approach_height_m':dz,'variants':variants})
                    save(run/'private-workspace-ik.json',probes)
                    print('REACH',arm,name,dz,[(v['yaw_deg'],v['selection']['ik_status']) for v in variants],flush=True)
        coverage=[]
        for site,dz in sorted({(row['site'],row['approach_height_m']) for row in probes}):
            choices=[row for row in probes if row['site']==site and row['approach_height_m']==dz]
            coverage.append({'site':site,'approach_height_m':dz,
                'endpoint_arms':[row['arm'] for row in choices if any(v['sdk_success_count']>0 for v in row['variants'])],
                'admitted_path_arms':[row['arm'] for row in choices if any(v['selection']['ik_status']=='Success' for v in row['variants'])]})
        results['checks']['workspace']={'probe_count':len(probes),'source':'host-only object layout; not policy geometry',
            'coverage':coverage,'passed':all(row['admitted_path_arms'] for row in coverage),
            'scope':'bounded IK plus existing robot path screens; no payload or complete scene path certificate'}
        save(run/'workspace-summary.json',results['checks']['workspace'])
        if config.get('compat_quick'):
            results['checks']['home_after_hold']=evaluator()
            code=0
            return
        # Capture only during actual diagnostic actions, after collection+0.1s
        # wall clock. PTS is derived later from actual simulation_seconds.
        capture_dir=run/'motion-frames';capture_dir.mkdir()
        def capture(force=False):
            nonlocal last_capture
            if motion_active is None or (not force and time.monotonic()-last_capture<.1):return
            raw=env.get_obs();step=s._clock();index=len(frames)
            record={'index':index,'action_id':motion_active,'simulation_seconds':step*.004,
                    'project_wall_seconds':time.monotonic()-started,'paths':{}}
            for camera,source_name in {'head':'cam_head','left_wrist':'cam_left_wrist','right_wrist':'cam_right_wrist'}.items():
                rgb=np.asarray(raw['vision'][source_name]['color']);h,w=rgb.shape[:2]
                image=Image.new('RGB',(w,h+56));image.paste(Image.fromarray(rgb),(0,0))
                ImageDraw.Draw(image).text((8,h+8),f'{camera} | project {record["project_wall_seconds"]:.3f}s | sim {record["simulation_seconds"]:.3f}s',fill='white')
                path=capture_dir/f'{index:05d}-{camera}.png';image.save(path)
                record['paths'][camera]=str(path.relative_to(run))
            frames.append(record)
            with (run/'motion-timeline.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
            last_capture=time.monotonic()
        old_step=env.sim_step
        def sim_step(*aa,**kw):
            out=old_step(*aa,**kw);capture();return out
        env.sim_step=sim_step
        from ora.orchestrator.action_executor import execute_runtime_action
        motions=[]
        def execute(kind,arguments):
            nonlocal motion_active
            obs,_=s.observe(run/'observations');f=run/'observations'/obs['observation_id']/'observation.json'
            action={'schema':'ora-motion-action.v3','action_id':'compat-'+uuid.uuid4().hex,'action':kind,'arguments':arguments,
                'observation_id':obs['observation_id'],'bound_observation_sha256':digest(f)}
            motion_active=action['action_id'];capture(True)
            try:out=execute_runtime_action(s,action)
            finally:capture(True);motion_active=None
            motions.append({'action':action,'result':out,'measured_after':s._proprioception()})
            save(run/'motion-receipts.json',motions);print('ACTION',kind,str(out)[:400],flush=True)
            return out
        motion_checks=[]
        for arm in ('left','right'):
            before=s._proprioception()['end_effectors'][arm];pose=list(before['pose_xyz_xyzw']);pose[2]+=.025
            execute('move_pose',{'targets':{arm:{'position_m':pose[:3],'orientation_xyzw':pose[3:]}},'interactions':{arm:'precision'}})
            after=s._proprioception()['end_effectors'][arm]
            moved=float(after['pose_xyz_xyzw'][2]-before['pose_xyz_xyzw'][2])
            execute('set_gripper',{'targets':{arm:'close'}})
            closed=s._proprioception()['end_effectors'][arm]['gripper']
            execute('set_gripper',{'targets':{arm:'open'}})
            opened=s._proprioception()['end_effectors'][arm]['gripper']
            home=initial['end_effectors'][arm]['pose_xyz_xyzw']
            execute('move_pose',{'targets':{arm:{'position_m':home[:3],'orientation_xyzw':home[3:]}},'interactions':{arm:'precision'}})
            returned=s._proprioception()['end_effectors'][arm]
            return_error=float(np.linalg.norm(np.array(returned['pose_xyz_xyzw'][:3])-home[:3]))
            motion_checks.append({'arm':arm,'vertical_motion_m':moved,'closed_normalized':closed,'open_normalized':opened,
                'return_error_m':return_error,'passed':moved>.015 and closed<.1 and opened>.9 and return_error<.005})
            snapshot('after-'+arm)
        results['checks']['motion_and_gripper']={'passed':all(v['passed'] for v in motion_checks),'rows':motion_checks}
        results['checks']['home_after_motion']=evaluator()
        save(run/'evaluator-after.json',results['checks']['home_after_motion'])
        # A second real reset tests object identity, task registration and new
        # recovery anchors; it does not count as a second experiment/seed.
        s._reset_environment('second-reset-stack.txt')
        from camera_adapter import restore_declared_mounts
        # Existing bound render callback survives reset; synchronization is
        # already installed and will pick up current physical robot state.
        s._bind_reset_state();second=snapshot('reset2')
        results['checks']['second_reset']={'passed':True,'scene_registration':s._scene_registration(),
            'evaluator':evaluator(),'block_positions':blocks(),'observation_id':second['observation_id']}
        stage.Flatten().Export(str(run/'private-final-scene.usdc'))
        code=0
    except BaseException:
        error=traceback.format_exc();results['errors'].append(error);(run/'error.txt').write_text(error);traceback.print_exc()
        if s and getattr(s,'environment',None):
            try:
                save(run/'startup-failure-planning-readback.json',{
                    arm:{'robot_base_pose':robot.entity_origin_pose,
                        'scene_model':s.environment.robot_manager.ik_solver[robot.robot_name].scene_model}
                    for arm,robot in s.robots.items()})
            except Exception:pass
    finally:
        if s and getattr(s,'drive_diagnostics',None):
            s.drive_diagnostics.close()
            results['drive_recorder_errors']=s.drive_diagnostics.errors
        if s and getattr(s,'_execution_recorder',None):s._execution_recorder.close()
        forbidden=[name for name in sys.modules if name.startswith(('sam3','contact_graspnet'))]
        save(run/'model-exclusion.json',{'forbidden_modules_loaded':forbidden,'denied_model_operations':denied,
            'sam3_started_by_run':False,'contact_graspnet_started_by_run':False,'llm_calls':0,
            'existing_host_services':'recorded in processes-before.txt; not stopped or called',
            'passed':not forbidden and not denied})
        (run/'self-loaded-maps.txt').write_text(Path('/proc/self/maps').read_text())
        results.update(completed=code==0,elapsed_wall_s=time.monotonic()-started,motion_frame_count=len(frames),
            formal_evaluation_started=False,ready_for_formal_cli=False,
            remaining=['formal CLI native-tool and private-marker isolation preflight',
                'physical loaded grasp/release/stack stability not tested',
                'off-camera visual geometry and unsampled contact pairs not certified'])
        save(run/'result.json',results)
        print('COMPAT_RESULT',run,code,flush=True);sys.stdout.flush();sys.stderr.flush();os._exit(code)


if __name__=='__main__':main()
