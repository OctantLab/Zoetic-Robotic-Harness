"""Real-GPU, host-only diagnostic. No policy calls and no grasp inference."""
from __future__ import annotations
import argparse
from copy import deepcopy
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid

DENIED_MODEL_EVENTS=[]
def no_model_audit(event,args):
    if event=='import' and str(args[0]).split('.')[0] in ('sam3','contact_graspnet','tensorflow','transformers'):
        DENIED_MODEL_EVENTS.append({'event':event,'module':str(args[0])})
        raise RuntimeError('Model dependency prohibited in compatibility worker: '+str(args[0]))
    if event=='socket.connect' and len(args)>1 and isinstance(args[1],tuple) and len(args[1])>1 and args[1][1] in (8114,8115):
        DENIED_MODEL_EVENTS.append({'event':event,'address':str(args[1])})
        raise RuntimeError('Perception service calls prohibited in compatibility worker')
sys.addaudithook(no_model_audit)

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path[:0]=[str(HERE),str(ROOT/'work/ora-b601-pickup'),str(ROOT/'ORA'),str(ROOT/'work')]
from launch import save,digest
from isaac_storage import require_data_path
from adapter import SwapTSession


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);args=parser.parse_args()
    run=require_data_path(args.run)
    save(run/'worker-implementation-hashes.json',{str(p):digest(p) for folder in (HERE,ROOT/'work/ora-b601-pickup') for p in folder.glob('*.py')})
    config=dict(task='swap_T',action_codec='motion_action_v3',runtime_directory=str(run/'runtime'),output_root=str(run),
        robodojo_root=str(ROOT/'ora-runtime/robodojo-runtime/source/RoboDojo'),asset_root=str(ROOT/'ora-runtime/robodojo-runtime/assets/Assets'),
        physics_device='cuda:0',renderer_gpu=0,accept_eula=True,headless=True,
        required_revision='ee67a1468510da7624a089164402359f2afc72c8',required_asset_revision='a14409d7fae673c00499e01fd88b4457df6351b1',
        required_isaaclab_revision='afca7b09d60d8beb9c1cb28b43066499940b969b',required_curobo_revision='d17b54ce32cba095c0b000c4c58777075d11de0e',
        required_xpolicylab_revision='432f82b1758c5b1202e42a3dfe014546dbc50871',
        workspace_bounds_m={'x':[-1.5,1.5],'y':[-1.5,1.5],'z':[-.5,1.5]},contact_approach_route='global_precontact_then_local',
        diagnostic_layout=str(run/'DIAGNOSTIC-NOT-OFFICIAL-layout.json'),execution_capture={'enabled':True,'fps':10},b601_motion_profile='adaptive')
    save(run/'config.json',config)
    result=dict(schema='swap_T.b601-compatibility.v1',run_id=run.name,host_only=True,llm_called=False,
        original_layout_available=False,official_benchmark=False,task_success_tested=False,sections={},started_unix=time.time())
    session=None;code=1;object_contact_stream=None
    def section(name,func):
        try:
            value=func()
            result['sections'][name]={'status':'tested','result':value}
        except Exception:
            result['sections'][name]={'status':'failed','error':traceback.format_exc()}
            print('SECTION_ERROR',name,traceback.format_exc(),flush=True)
        save(run/'result.json',result)
        print('SECTION',name,result['sections'][name]['status'],flush=True)
    try:
        session=SwapTSession(config,run);session.start()
        result['scene_started']=True
        save(run/'result.json',result)
        print('SCENE_STARTED',flush=True)
        import numpy as np
        from scipy.spatial.transform import Rotation
        from PIL import Image
        from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema,Gf
        import omni.usd
        import usdrt
        from ora.environment.backends.robodojo.ik import solve_ik,lockstep_inter_arm
        from ora.environment.backends.robodojo.reachability import fk_link6
        from ora.environment.backends.robodojo.common import pose_error
        from ora.orchestrator.action_executor import execute_runtime_action
        from robot_adapter import arm_effort_limits,arm_drive_gains
        env=session.environment;stage=omni.usd.get_context().get_stage()
        def array(v):return v.detach().cpu().numpy() if hasattr(v,'detach') else np.asarray(v)
        def state():return deepcopy(session._proprioception())
        def bodies():
            return {name:dict(path=obj.prim_path,position=array(obj.get_world_pose()[0]).tolist(),quaternion_wxyz=array(obj.get_world_pose()[1]).tolist())
                    for name,obj in env.scene_manager._rigid_and_dynamic_objects[0].items()}
        def capture(label):
            payload,_=session.observe(run/'observations')
            source=run/'observations'/payload['observation_id']
            folder=run/'review'/label;folder.mkdir(parents=True,exist_ok=True)
            rows={}
            for name in ('head','left_wrist','right_wrist'):
                image=Image.open(source/name/'rgb.png');image.save(folder/(name+'.png'))
                depth=np.load(source/name/'depth-m.npy')
                calibration=json.loads((source/name/'calibration.json').read_text())
                rows[name]=dict(rgb_shape=list(np.asarray(image).shape),rgb_std=float(np.asarray(image).std()),
                    depth_shape=list(depth.shape),depth_dtype=str(depth.dtype),valid_depth_fraction=float((np.isfinite(depth)&(depth>0)).mean()),
                    calibration=calibration)
                projections=[]
                for objname,obj in bodies().items():
                    p=np.asarray(obj['position'],float);p[2]+=.0075
                    camera_p=np.asarray(calibration['extrinsic_cv'])@np.r_[p,1.]
                    pixel=np.asarray(calibration['intrinsic_cv'])@camera_p[:3]
                    uv=pixel[:2]/pixel[2] if camera_p[2]>0 else np.array([-1.,-1.])
                    inside=bool(camera_p[2]>0 and 0<=uv[0]<depth.shape[1] and 0<=uv[1]<depth.shape[0])
                    observed=float(depth[int(uv[1]),int(uv[0])]) if inside else None
                    projections.append(dict(object=objname,top_center_pixel=uv.tolist(),in_image=inside,
                        target_optical_z_m=float(camera_p[2]),observed_z_m=observed,
                        closer_surface_candidate=bool(observed<camera_p[2]-.015) if inside and np.isfinite(observed) else None,
                        caveat='Host-only single-point visibility screen; not a segmentation or whole-object visibility certificate'))
                rows[name]['diagnostic_target_projections']=projections
            record=dict(observation_id=payload['observation_id'],source=str(source),cameras=rows,proprioception=payload['proprioception'],host_only_objects=bodies())
            save(folder/'capture.json',record)
            return record
        def device():
            rows=session.drive_diagnostics.config
            expected=arm_effort_limits();stiffness,damping=arm_drive_gains()
            for arm,row in rows.items():
                assert not row['gravity_disabled_config'] and all(v is False for v in row['gravity_disabled_by_body'].values())
                for joint,limit in expected.items():
                    i=row['joint_names'].index(joint)
                    assert row['effort_limit'][i]==limit
                    assert abs(row['stiffness'][i]-stiffness[joint])<1e-4 and abs(row['damping'][i]-damping[joint])<1e-4
            return dict(passed=True,design_torque_limits_Nm=expected,readback=rows,
                robot_base_poses={arm:dict(position=robot.default_root_pos,quaternion_wxyz=robot.default_root_rot) for arm,robot in session.robots.items()},
                planning_table_model=env.robot_manager.ik_solver['b601_rs'].scene_model,
                physical_table_top_nominal_z_m=.765,
                planning_table_caveat='Shared upstream planner uses nominal table height 0.740 m while original physical table top is 0.765 m; it is not a full scene clearance certificate.')
        section('device_drives_gravity',device)
        section('initial_rgbd',lambda:capture('initial'))
        def geometry():
            rows=[]
            camera=env.camera_manager.cameras[0][0];hierarchy=camera._prim_view._get_fabric_hierarchy();hierarchy.update_world_xforms()
            for arm,robot in session.robots.items():
                art=env.robot_manager.robot_key[env.robot_manager.robot_list.index(robot)]
                for path,pose in zip(art.root_physx_view.link_paths[0],array(art.root_physx_view.get_link_transforms())[0]):
                    physical=np.eye(4);physical[:3,:3]=Rotation.from_quat(pose[3:]).as_matrix();physical[:3,3]=pose[:3]
                    fabric=np.asarray(hierarchy.get_world_xform(usdrt.Sdf.Path(path)),dtype=float).T
                    children=[]
                    for child in stage.GetPrimAtPath(path).GetChildren():
                        if not child.IsA(UsdGeom.Xformable):continue
                        local=np.asarray(UsdGeom.Xformable(child).GetLocalTransformation()).T
                        world=np.asarray(hierarchy.get_world_xform(usdrt.Sdf.Path(str(child.GetPath()))),dtype=float).T
                        children.append(dict(path=str(child.GetPath()),position_error_m=float(np.linalg.norm((physical@local)[:3,3]-world[:3,3]))))
                    rows.append(dict(arm=arm,path=path,position_error_m=float(np.linalg.norm(physical[:3,3]-fabric[:3,3])),
                        orientation_error_rad=float(Rotation.from_matrix(physical[:3,:3].T@fabric[:3,:3]).magnitude()),children=children))
            fk=[]
            for arm,value in state()['end_effectors'].items():
                p,r=pose_error(value['pose_xyz_xyzw'],fk_link6(session,arm,value['arm_joint_qpos']))
                fk.append(dict(arm=arm,position_error_m=p,orientation_error_rad=r))
            render=env.capture_manager._robot_geometry_gate()
            return dict(passed=all(r['position_error_m']<.0005 and r['orientation_error_rad']<.002 for r in rows)
                and all(r['position_error_m']<.002 and r['orientation_error_rad']<.02 for r in fk) and render['passed'],
                robot_rigid_fabric=rows,fk_vs_measured_tcp=fk,actual_rtx_visible_links=render,
                controlled_point='gripper_end',nominal_contact_center_local_m=[-.0075,0,0],
                planning_fingers='joint_left/right frozen at 0.05 m; conservative open envelope',physical_aperture_calibrated=False)
        section('visual_physics_tcp',geometry)
        def collision_inventory():
            rows=[]
            for prim in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()):
                if prim.HasAPI(UsdPhysics.CollisionAPI):
                    coll=UsdPhysics.CollisionAPI(prim);mesh=UsdPhysics.MeshCollisionAPI(prim);physx=PhysxSchema.PhysxCollisionAPI(prim)
                    rows.append(dict(path=str(prim.GetPath()),enabled=coll.GetCollisionEnabledAttr().Get(),
                        approximation=mesh.GetApproximationAttr().Get() if mesh else None,
                        contact_offset=physx.GetContactOffsetAttr().Get() if physx else None,rest_offset=physx.GetRestOffsetAttr().Get() if physx else None))
            save(run/'collider-inventory.json',rows)
            obj=bodies()
            checks=[]
            cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy'])
            for name,item in obj.items():
                # Rigid root world pose uses the live physical API; local bound is diagnostic only.
                prim=stage.GetPrimAtPath(item['path']);bound=cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
                lo=np.asarray(bound.GetMin());hi=np.asarray(bound.GetMax())
                corners=np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])
                q=item['quaternion_wxyz'];world=Rotation.from_quat([*q[1:],q[0]]).apply(corners)+item['position']
                checks.append(dict(name=name,live_pose=item,visual_bound_lower_z_m=float(world[:,2].min()),
                    nominal_table_surface_z_m=.765,visual_support_gap_m=float(world[:,2].min()-.765)))
            finger_rows=[row for row in rows if 'gripper_left' in row['path'] or 'gripper_right' in row['path']]
            return dict(colliders=len(rows),finger_colliders=finger_rows,object_initial_support_candidates=checks,
                claim='Visual bounds screen only; actual contact separations in private-contact-summary.json. No full no-penetration claim.')
        section('collision_configuration_and_initial_support',collision_inventory)
        contact_recorder={'available':False,'errors':[],'samples':0,'events':0,'pairs':{}}
        def install_object_contacts():
            nonlocal object_contact_stream
            objects=env.scene_manager._rigid_and_dynamic_objects[0]
            paths=[obj.prim_path for obj in objects.values()]
            filters=[]
            for prim in stage.Traverse():
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):filters.append(str(prim.GetPath()))
                elif prim.HasAPI(UsdPhysics.CollisionAPI):
                    ancestor=prim.GetParent()
                    while ancestor and not ancestor.HasAPI(UsdPhysics.RigidBodyAPI):ancestor=ancestor.GetParent()
                    if not ancestor:filters.append(str(prim.GetPath()))
            filters=sorted(set(filters))
            art=env.robot_manager.robot_key[0]
            view=art._physics_sim_view.create_rigid_contact_view(paths,filter_patterns=[filters]*len(paths),max_contact_data_count=8192)
            assert view.sensor_count==len(paths) and view.filter_count==len(filters),'Object contact identity mapping unavailable'
            object_contact_stream=gzip.open(run/'private-object-contacts.jsonl.gz','wt',compresslevel=1)
            contact_recorder.update(available=True,body_paths=paths,filter_paths=filters)
            original_step=env.sim_step
            def traced(*args,**kwargs):
                value=original_step(*args,**kwargs)
                try:
                    forces,points,normals,separation,counts,starts=map(array,view.get_contact_data(dt=.004))
                    contact_recorder['samples']+=1
                    for i,j in np.argwhere(counts>0):
                        start=int(starts[i,j]);end=start+int(counts[i,j]);assert end<=len(forces)
                        key=paths[i]+' | '+filters[j]
                        pair=contact_recorder['pairs'].setdefault(key,dict(actor0=paths[i],actor1=filters[j],samples=0,minimum_separation_m=None,peak_normal_force_N=0))
                        sep=float(np.min(separation[start:end]));force=float(np.max(np.abs(forces[start:end])))
                        pair['samples']+=1;pair['minimum_separation_m']=sep if pair['minimum_separation_m'] is None else min(pair['minimum_separation_m'],sep)
                        pair['peak_normal_force_N']=max(pair['peak_normal_force_N'],force)
                        contact_recorder['events']+=1
                        object_contact_stream.write(json.dumps(dict(physics_step=session._clock(),round_index=session.round_index,actor0=paths[i],actor1=filters[j],
                            separations_m=separation[start:end].tolist(),normal_forces_N=forces[start:end].tolist(),positions=points[start:end].tolist()))+'\n')
                except Exception as exc:
                    if len(contact_recorder['errors'])<20:contact_recorder['errors'].append(repr(exc))
                return value
            env.sim_step=traced
            return dict(available=True,body_paths=paths,filters=len(filters),identity_mapping_verified=True)
        section('object_table_contact_instrumentation',install_object_contacts)
        def held_step(label,steps=250):
            before=state();objects_before=bodies();clock=session._clock()
            session.drive_diagnostics.context={'action_id':label,'segment':'hold'}
            try:
                for _ in range(steps):env.sim_step(render=False)
            finally:session.drive_diagnostics.context=None
            after=state();delta={}
            for arm,value in before['end_effectors'].items():
                p,r=pose_error(value['pose_xyz_xyzw'],after['end_effectors'][arm]['pose_xyz_xyzw'])
                delta[arm]=dict(tcp_drift_m=p,rotation_drift_rad=r,max_joint_drift_rad=float(np.max(np.abs(np.asarray(value['arm_joint_qpos'])-after['end_effectors'][arm]['arm_joint_qpos']))))
            return dict(physics_steps=session._clock()-clock,simulation_seconds=(session._clock()-clock)*.004,arms=delta,objects_before=objects_before,objects_after=bodies(),
                passed=all(v['tcp_drift_m']<.005 and v['rotation_drift_rad']<.02 for v in delta.values()))
        section('gravity_hold_1s',lambda:held_step('gravity-hold'))
        section('after_hold_rgbd',lambda:capture('after-hold'))
        def workspace():
            layout=json.loads(Path(config['diagnostic_layout']).read_text());checks=[];solutions={}
            for arm in ('left','right'):
                for target_index,record in enumerate(layout['Rigid']['t']):
                    position=np.asarray(record['default_pos'],float);position[2]+=.08
                    for heading in (0.,np.pi/2):
                        for tilt_deg in (0.,-20.,20.,-35.,35.):
                            # B601 +X approaches; bounded tilt about the horizontal jaw axis.
                            down=np.array([0.,0.,-1.]);y=np.array([np.cos(heading),np.sin(heading),0.]);tilt=np.deg2rad(tilt_deg)
                            x=down*np.cos(tilt)+np.cross(y,down)*np.sin(tilt);z=np.cross(x,y)
                            quat=Rotation.from_matrix(np.column_stack([x,y,z])).as_quat().tolist()
                            solved=solve_ik(session,arm,[*position,*quat])
                            row=dict(arm=arm,target=f't{target_index}',heading_rad=heading,tilt_deg=tilt_deg,position_m=position.tolist(),orientation_xyzw=quat,result=solved)
                            checks.append(row)
                            if solved['ik_status']=='Success':solutions.setdefault((arm,target_index,heading),solved['joint_target'])
                            save(run/'task-workspace-ik.json',checks)
            pairs=[]
            for left_idx,right_idx in ((0,1),(1,0)):
                for h in (0.,np.pi/2):
                    left=solutions.get(('left',left_idx,h));right=solutions.get(('right',right_idx,h))
                    if left is not None and right is not None:
                        # endpoint/straight interpolation screens; no collision-free swap path proof.
                        evidence=lockstep_inter_arm(session,{a:state()['end_effectors'][a]['arm_joint_qpos'] for a in ('left','right')},{'left':left,'right':right})
                        pairs.append(dict(left_target=left_idx,right_target=right_idx,heading_rad=h,evidence=evidence))
            return dict(ik_successes=sum(r['result']['ik_status']=='Success' for r in checks),ik_total=len(checks),checks=checks,
                dual_arm_screens=pairs,scope='precontact endpoints above diagnostic placements; no full exchange trajectory or grasp validation')
        section('swap_workspace_and_interference',workspace)
        motions=[]
        def execute(kind,arguments):
            obs,_=session.observe(run/'observations');f=run/'observations'/obs['observation_id']/'observation.json'
            action={'schema':'ora-motion-action.v3','action_id':'compat-'+uuid.uuid4().hex,'action':kind,'arguments':arguments,
                'observation_id':obs['observation_id'],'bound_observation_sha256':digest(f)}
            out=execute_runtime_action(session,action);motions.append(dict(action=action,result=out))
            save(run/'motion-receipts.json',motions)
            print('MOTION',kind,json.dumps(out,default=str)[:200],flush=True)
            return out
        def joint_probe():
            receipts=[]
            for arm in ('left','right'):
                start=state()['end_effectors'][arm]['arm_joint_qpos'];target=list(start);target[0]+=.015
                robot=session.robots[arm];manager=env.robot_manager
                key=manager.process_name(robot.arm_name)
                for label,goal in (('offset',target),('return',start)):
                    before=state();aid=f'joint-probe-{arm}-{label}'
                    prior=deepcopy(manager.control_manager.prev_control[0]);control={key:{'position':goal}}
                    held={k:v for k,v in prior.items() if k!=key};tracking=[]
                    session._execution_action={'action_id':aid,'action':'host_joint_probe'};session._capture_execution_boundary('action_start')
                    used=session._run_native_control(action_id=aid,control=control,held_targets=held,journal=session._open_journal(),tracking=tracking,
                        segment='bounded_15mrad_probe',reached=lambda current:np.max(np.abs(np.asarray(current[arm]['arm_joint_qpos'])-goal))<.003,budget=15)
                    session._capture_execution_boundary('action_end');session._execution_action={}
                    measured=state()['end_effectors'][arm]['arm_joint_qpos']
                    error=float(np.max(np.abs(np.asarray(measured)-goal)))
                    receipts.append(dict(action_id=aid,arm=arm,target=goal,before=before,after=state(),native_actions=used,max_error_rad=error,status='reached' if error<.003 else 'partial'))
                    save(run/'joint-probe-receipts.json',receipts)
                    session.action_sequence+=1
            return dict(receipts=receipts,passed=all(r['status']=='reached' for r in receipts))
        section('bounded_joint_motion',joint_probe)
        def cartesian_gripper():
            checks=[]
            for arm in ('left','right'):
                initial=state()['end_effectors'][arm];target=list(initial['pose_xyz_xyzw']);target[2]+=.02
                result_move=execute('move_pose',{'targets':{arm:{'position_m':target[:3],'orientation_xyzw':target[3:]}},'interactions':{arm:'precision'}})
                after=state()['end_effectors'][arm];p,r=pose_error(target,after['pose_xyz_xyzw'])
                checks.append(dict(arm=arm,kind='move_up_20mm',position_error_m=p,angle_error_rad=r,measured_delta_z_m=after['pose_xyz_xyzw'][2]-initial['pose_xyz_xyzw'][2],passed=p<.01))
                execute('set_gripper',{'targets':{arm:'close'}});closed=state()['end_effectors'][arm]
                checks.append(dict(arm=arm,kind='empty_close',state=closed,passed=closed['gripper']<.1))
                execute('set_gripper',{'targets':{arm:'open'}});opened=state()['end_effectors'][arm]
                checks.append(dict(arm=arm,kind='open',state=opened,passed=opened['gripper']>.9))
                execute('move_pose',{'targets':{arm:{'position_m':initial['pose_xyz_xyzw'][:3],'orientation_xyzw':initial['pose_xyz_xyzw'][3:]}},'interactions':{arm:'precision'}})
                capture('after-motion-'+arm)
            return dict(checks=checks,passed=all(r['passed'] for r in checks),contact_grasping_tested=False)
        section('cartesian_motion_gripper_receipts',cartesian_gripper)
        section('after_motion_visual_physics_tcp',geometry)
        def evaluator():
            return dict(task_class=type(env).__mro__[2].__name__,registration=env.scene_registration,
                official_verdict=session.persist_official_verdict(),initial_layout_state=env.loaded_layout_state(),
                predicate_values_initial_unswapped=[env.reward_manager.call_func_parser(entry,0) for entry in env.reward_manager.check_list[0][0]],
                contract='swap reset XY positions + orientations and both arms home',task_success_not_claimed=True)
        section('original_evaluator_interface',evaluator)
        def reset_again():
            # Drop quality annotators attached to render products before the original reset releases them.
            if session._execution_recorder:session.finalize_operator_video()
            env.execution_capture_callback=None
            import inspect
            gate=env.capture_manager._robot_geometry_gate
            annotations=inspect.getclosurevars(gate).nonlocals.get('annotators',[])
            for annotation,view in zip(annotations,env.capture_manager.tiled_cameras):
                annotation.detach([view._render_product_path])
            env.capture_manager._robot_geometry_gate=None
            # Drop the old camera synchronization closure before products are
            # destroyed; bind fresh cameras after the original reset completes.
            render_vars=inspect.getclosurevars(env.render.__func__).nonlocals
            env.render=render_vars['original_render']
            env.harness_round_index=1
            session.round_index=1
            env.reset(seed=[0])
            from camera_adapter import restore_declared_mounts
            restore_declared_mounts(env,run)
            from render_geometry_gate import install
            install(session)
            session._bind_reset_state()
            return dict(passed=True,registration=env.scene_registration,observation=capture('second-reset'))
        section('second_reset',reset_again)
        def no_models():
            forbidden=[name for name in sys.modules if name.startswith(('sam3','contact_graspnet','tensorflow','transformers'))]
            cmdlines=[]
            for p in Path('/proc').iterdir():
                if not p.name.isdigit():continue
                try:
                    status=(p/'status').read_text();parent=int(next(x for x in status.splitlines() if x.startswith('PPid:')).split()[1])
                    if parent==os.getpid():cmdlines.append(dict(pid=int(p.name),cmdline=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode(errors='replace')))
                except (OSError,StopIteration):pass
            smi=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv'],text=True)
            return dict(passed=not forbidden and not DENIED_MODEL_EVENTS,forbidden_imports=forbidden,blocked_model_events=DENIED_MODEL_EVENTS,children=cmdlines,compute_processes_csv=smi,
                policy_calls=0,perception_calls=0,preexisting_services_untouched=True)
        section('no_model_runtime_evidence',no_models)
        stage.GetRootLayer().Export(str(run/'diagnostic-scene.usda'))
        # Context-private PhysX records are never placed in a future CLI workspace.
        contacts=session.drive_diagnostics.contacts
        pairs={}
        for row in contacts:
            key=(row.get('actor0'),row.get('actor1'))
            pair=pairs.setdefault(str(key),dict(actor0=key[0],actor1=key[1],events=0,minimum_separation_m=None))
            pair['events']+=1
            separation=[c['separation_m'] for c in row.get('contacts',[]) if c.get('separation_m') is not None]
            if separation:pair['minimum_separation_m']=min([min(separation)]+([pair['minimum_separation_m']] if pair['minimum_separation_m'] is not None else []))
        save(run/'private-contact-summary.json',dict(pairs=list(pairs.values()),errors=session.drive_diagnostics.errors,
            caveat='Includes only records still in live recorder; complete archive is private-drive-diagnostics/physics.jsonl.gz. No global no-penetration claim.'))
        save(run/'private-object-contact-summary.json',contact_recorder)
        result.update(completed=True,failed_sections=[k for k,v in result['sections'].items() if v['status']=='failed'],
            ready_for_official_swap_T=False,formal_cli_preflight_passed=False)
        result['checks_explicitly_not_passed']=[k for k,v in result['sections'].items() if v.get('result',{}).get('passed') is False]
        mechanical=('device_drives_gravity','visual_physics_tcp','gravity_hold_1s','bounded_joint_motion','cartesian_motion_gripper_receipts','after_motion_visual_physics_tcp','second_reset','no_model_runtime_evidence')
        result['mechanical_integration_passed']=all(result['sections'][k].get('result',{}).get('passed') is True for k in mechanical)
        result['task_preparation_status']='original layouts blocked; full swap path, object contact grasping and formal CLI isolation remain unqualified'
        code=0 if not result['failed_sections'] else 2
    except BaseException:
        result.update(completed=False,error=traceback.format_exc())
        print(traceback.format_exc(),flush=True)
    finally:
        if session:
            try:
                if session._execution_recorder:session.finalize_operator_video()
                if getattr(session,'drive_diagnostics',None):session.drive_diagnostics.close()
            except Exception:result['close_error']=traceback.format_exc()
        if object_contact_stream:object_contact_stream.close()
        result['ended_unix']=time.time();save(run/'result.json',result)
        print('VALIDATION_EXIT',code,run,flush=True)
        sys.stdout.flush();sys.stderr.flush()
        # Evidence is closed. Kit teardown is known to hang; the process exit releases GPU and parent's lock.
        os._exit(code)


if __name__=='__main__':main()
