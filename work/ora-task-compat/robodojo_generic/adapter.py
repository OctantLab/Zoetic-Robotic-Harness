"""Process-local B601 adaptation for any original RoboDojo task (generic harness)."""
_installed=False


COOKING_SETTINGS={}
FINGER_SUPPORT_MARGIN_M=.0015
REFINED_FINGERS={}
#: v0.4.9: what the planner table slab was built from (declared cell constant or, in truth runs, the scene).
TABLE_PROXY={}
CONTACT_PROCESSING={}
from pathlib import Path as _Path
HERE=_Path(__file__).resolve().parent


def install(*,correct_table_proxy=False,support_base_contact=False,native_robot=False,table_top_offset_m=None):
    global _installed
    if _installed:return
    _installed=True
    if native_robot:
        # RoboDojo's native ARX X5 stays loaded: the B601 swap is skipped and
        # only the robot-independent generic fixes below are installed.
        import robot_adapter
        robot_adapter.install=lambda composed:None
    # The shared graphics helper's child otherwise uses its node-level /dev/shm
    # readback cache. Keep the identical native measurement and library binding,
    # but give that child an explicit Test-backed cache as well.
    from ora.environment.backends.robodojo import graphics_compat
    from backend_isaac import _process_gate_dirs
    def activate(runtime_directory):
        import json,subprocess,sys
        _,paths=graphics_compat.installation(runtime_directory)
        lock_dir,readback_dir=_process_gate_dirs(runtime_directory)
        code="""import json,sys
from pathlib import Path
from ora.environment.backends.robodojo import graphics_compat as g
runtime=Path(sys.argv[1]); cache=Path(sys.argv[2]); locks=Path(sys.argv[3])
cache.mkdir(parents=True,exist_ok=True); locks.mkdir(parents=True,exist_ok=True)
gate=g._start_gate(); orig_gate=gate.gate; orig_cached=gate.cached
gate.root=lambda:locks
gate.gate=lambda name,slots,*,timeout_s,directory=None:orig_gate(name,slots,timeout_s=timeout_s,directory=locks if directory in (None,cache) else directory)
gate.cached=lambda name,inputs,produce,*,timeout_s,directory=None:orig_cached(name,inputs,produce,timeout_s=timeout_s,directory=directory or cache)
value,provenance=g.cached_readback(runtime)
value['readback_cache']={'directory':str(cache),'lock_directory':str(locks),'provenance':provenance}
print(json.dumps(value))
"""
        child=subprocess.run([sys.executable,'-B','-c',code,str(runtime_directory),str(readback_dir),str(lock_dir)],capture_output=True,text=True,
            timeout=graphics_compat.READBACK_TIMEOUT_S)
        if child.returncode:raise graphics_compat.GraphicsCompatibilityError(child.stderr[-4000:])
        value=json.loads(child.stdout.strip().splitlines()[-1]);graphics_compat._configure(paths)
        return value
    graphics_compat.activate=activate
    import robot_adapter
    original=robot_adapter.install
    def task_install(composed):
        from cuda_joint_limits import install_cuda_joint_limits
        install_cuda_joint_limits(composed.sim.device)
        original(composed)
        if composed.eval_cfg.task_name == "pour_liquid_into_cup":
            from liquid_evaluation import install_cuda_fluid
            install_cuda_fluid()
        from env.camera_manager.capture import tiled_capture_manager as capture
        import itertools
        camera_class=capture.CameraView; camera_ids=itertools.count()
        class UniqueRenderProducts(camera_class):
            def __init__(self,*args,**kwargs):
                kwargs['name']=f'b601_task_view_{next(camera_ids)}'
                super().__init__(*args,**kwargs)
        capture.CameraView=UniqueRenderProducts
        # Isaac Sim 5.1 Ujitso (cached/async) collision cooking intermittently
        # fails ("copyExternalStorage ... triangulatedMeshBuffer"), leaving
        # rigid bodies without colliders. Cook synchronously instead, as the
        # PhysX asset validator does. Asset colliders are unchanged.
        import carb
        from omni.physx.bindings import _physx as physx_bindings
        settings=carb.settings.get_settings()
        COOKING_SETTINGS.update(previous_ujitso=settings.get(physx_bindings.SETTING_UJITSO_COLLISION_COOKING))
        settings.set(physx_bindings.SETTING_UJITSO_COLLISION_COOKING,False)
        COOKING_SETTINGS.update(ujitso_collision_cooking=settings.get(physx_bindings.SETTING_UJITSO_COLLISION_COOKING),
            setting=physx_bindings.SETTING_UJITSO_COLLISION_COOKING)
        if correct_table_proxy:
            from env.robot_manager import robot_manager as rm
            original_planner=rm.CuroboPlanner
            # v0.4.9: the slab top comes from the declared cell constant (workstation.py) unless this is a truth run;
            # before, every mode read the table thickness from the composed scene.
            if table_top_offset_m is None and composed.scene.get('Table') is None:
                # The conveyor has no physical table. Keep the upstream planner obstacle
                # unchanged; do not reinterpret its nominal height as a belt measurement.
                half_thickness=0.0
                TABLE_PROXY.update(kind='upstream_planner_only_no_scene_table',
                                   top_offset_m=0.0,from_scene=False,physical_table_present=False)
            else:
                half_thickness=float(composed.scene.Table.scale[2])/2 if table_top_offset_m is None else float(table_top_offset_m)
                TABLE_PROXY.update(top_offset_m=half_thickness,from_scene=table_top_offset_m is None)
            class TableSurfacePlanner(original_planner):
                def _build_robot_and_scene_cfg(self,data,table_height):
                    if REFINED_FINGERS.get('enabled'):
                        # Manufacturer-mesh finger spheres (8 mm surface voxels)
                        # replace the 30 mm AABB cells for the two fingers only.
                        import json as _json,copy as _copy
                        refined=_json.loads((HERE/'robot_refined/finger-spheres.json').read_text())['spheres']
                        data=_copy.deepcopy(data);spheres=data['robot_cfg']['kinematics']['collision_spheres']
                        for link,rows in refined.items():spheres[link]=rows
                        REFINED_FINGERS['applied']={k:len(v) for k,v in refined.items()}
                    if REFINED_FINGERS.get('links'):
                        # Manufacturer-mesh spheres for the arm links and palm replace
                        # the 30 mm AABB cells that filled each link's bounding box.
                        import json as _json,copy as _copy
                        refined=_json.loads((HERE/'robot_refined/link-spheres.json').read_text())['spheres']
                        data=_copy.deepcopy(data);spheres=data['robot_cfg']['kinematics']['collision_spheres']
                        for link,rows in refined.items():spheres[link]=rows
                        REFINED_FINGERS['links_applied']={k:len(v) for k,v in refined.items()}
                    return super()._build_robot_and_scene_cfg(data,table_height+half_thickness)
            rm.CuroboPlanner=TableSurfacePlanner
        if support_base_contact:
            if not correct_table_proxy:raise ValueError('Base support exception requires corrected table height')
            from planning_support import install as support_install
            support_install()
        import numpy as np
        import torch
        from pxr import UsdGeom,Usd,PhysxSchema
        import omni.usd
        from env.scene_manager.objects.rigid import RigidObject
        # SingleRigidPrim retains a reset-era tensor view. Own a current
        # generation view instead; only live PhysX measurements are accepted.
        from isaacsim.core.simulation_manager import SimulationManager
        def body_view(obj):
            simulation=SimulationManager.get_physics_sim_view()
            if simulation is None:raise RuntimeError('live physics view unavailable')
            if getattr(obj,'_stack_simulation_view',None) is not simulation:
                view=simulation.create_rigid_body_view(obj.prim_path)
                if view.count!=1:raise RuntimeError('expected exactly one live rigid body')
                obj._stack_simulation_view=simulation
                obj._stack_body_view=view
            return obj._stack_body_view
        def object_transform(obj,device=None):
            stage=omni.usd.get_context().get_stage()
            origin_tuple=tuple(float(x) for x in np.asarray(obj.env_origin).reshape(-1)[:3])
            cache_key=(stage,obj.prim_path,origin_tuple)
            if getattr(obj,'_verified_static_parent_key',None)!=cache_key:
                parent=stage.GetPrimAtPath(obj.prim_path).GetParent()
                matrix=np.asarray(UsdGeom.Xformable(parent).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
                expected=np.eye(4);expected[:3,3]=origin_tuple
                if not np.allclose(matrix,expected,atol=1e-6):
                    raise RuntimeError('Task local-pose adapter requires a static untranslated env-relative parent')
                obj._verified_static_parent_key=cache_key
                obj._cached_env_origin_tensors={}
            pose=body_view(obj).get_transforms()[0].clone()
            position,quaternion=pose[:3],pose[[6,3,4,5]]
            device=device or (position.device if hasattr(position,'device') else 'cpu')
            dev_key=str(device)
            origin_t=obj._cached_env_origin_tensors.get(dev_key)
            if origin_t is None:
                origin_t=torch.tensor(origin_tuple,dtype=torch.float32,device=device)
                obj._cached_env_origin_tensors[dev_key]=origin_t
            position=torch.as_tensor(position,dtype=torch.float32,device=device).reshape(-1)[:3]
            quaternion=torch.as_tensor(quaternion,dtype=torch.float32,device=device).reshape(-1)[:4]
            return position-origin_t,quaternion,device
        RigidObject._get_object_transform=object_transform
        def reset_velocities(obj):
            linear=obj._default_linear_velocity or [0.,0.,0.]
            angular=obj._default_angular_velocity or [0.,0.,0.]
            view=body_view(obj)
            velocity=view.get_velocities().clone()
            velocity[0]=torch.as_tensor(linear+angular,dtype=velocity.dtype,device=velocity.device)
            indices=torch.tensor([0],dtype=torch.int32,device=velocity.device)
            view.set_velocities(velocity,indices)
        RigidObject._apply_default_velocities=reset_velocities
        # Instrument the original blocks before their PhysX creation. Shapes,
        # drive settings, mass, friction and gravity are left as authored.
        old_init=RigidObject.__init__
        def init(obj,*args,**kwargs):
            old_init(obj,*args,**kwargs)
            stage=omni.usd.get_context().get_stage();root=stage.GetPrimAtPath(obj.prim_path)
            report=PhysxSchema.PhysxContactReportAPI.Apply(root)
            report.CreateThresholdAttr().Set(0.)
        RigidObject.__init__=init
    robot_adapter.install=task_install


def install_finger_support_margin():
    import grasp_clearance_gate as gate
    if not getattr(gate,'_generic_finger_margin',False):
        # Thin items (coins, cards) need fingertips within a few mm of the
        # support; the shared 5 mm finger margin makes them ungraspable. Keep
        # 5 mm for the wrist camera, use 1.5 mm for the fingers (depth noise).
        original_check=gate.check_poses
        def check_poses(poses,geometry,plane):
            result=original_check(poses,geometry,plane)
            result['passed']=all(r['finger_clearance_m']>=FINGER_SUPPORT_MARGIN_M and r['sensor_clearance_m']>=gate.MARGIN_M for r in result['checks'])
            result['required_clearance_m']={'finger':FINGER_SUPPORT_MARGIN_M,'wrist_camera':gate.MARGIN_M}
            return result
        gate.check_poses=check_poses;gate._generic_finger_margin=True


ACCEPT_UNSETTLED_LAYOUT=False   # set from config['accept_unsettled_layout'] before the first reset (v0.4.37)


def install_stability_diagnostic(output_root):
    """Record (never alter) each actor's motion during the original layout stability check."""
    import json
    import numpy as np
    from env.scene_manager.layout_manager import LayoutManager
    if getattr(LayoutManager,'_b601_stability_diag',False):return
    original=LayoutManager.check_layout_stability
    def wrapped(self,env,render=False):
        names=[(t,o['inst_name'],o.get('relative_plane'),o.get('need_check_stable',True)) for t in ('Rigid','Articulation')
               for o in self.object_records_by_type[t].layout_records_by_env[0]]
        def pose(n):
            pos,rot=self.get_instance_pose(env_idx=0,inst_name=n)
            f=lambda v:np.asarray(v.cpu() if hasattr(v,'cpu') else v,float).reshape(-1)
            return f(pos),f(rot)
        traj={n:[] for _,n,_,_ in names};step=env.sim_step
        def recording(*a,**k):
            out=step(*a,**k)
            for _,n,_,_ in names:
                try:p,q=pose(n);traj[n].append((p.tolist(),q.tolist()))
                except Exception:pass
            return out
        env.sim_step=recording
        try:result=original(self,env,render)
        finally:env.sim_step=step
        rows=[]
        for t,n,plane,check in names:
            tr=traj[n]
            if not tr:rows.append({'inst_name':n,'type':t,'samples':0});continue
            P=np.array([x[0] for x in tr]);Q=np.array([x[1] for x in tr])
            dots=np.clip(np.abs(Q@Q[0]),0,1);ang=np.degrees(2*np.arccos(dots))
            rows.append({'inst_name':n,'type':t,'relative_plane':plane,'need_check_stable':check,'samples':len(tr),
                'first_m':P[0].tolist(),'final_m':P[-1].tolist(),'max_abs_delta_m':np.abs(P-P[0]).max(0).tolist(),
                'max_rotation_deg':float(ang.max()),'min_z_m':float(P[:,2].min()),
                'would_fail_rule':bool((np.abs(P-P[0])>.04).any() or ang.max()>30 or P[:,2].min()<self.table_info[0].get('height',.765)-.05)})
        import private_marker
        from formal_io import save
        # v0.4.37 (user 2026-11-16): tasks listed in launch_formal.NO_SETTLE_GATE_TASKS start even when the original check says the
        # layout did not come to rest; the measured result is kept in the diagnostic and the run starts with the objects as they are.
        accepted=bool(ACCEPT_UNSETTLED_LAYOUT) and not (result[0] and 0 not in result[1])
        save(output_root/'layout-stability-diagnostic.json',private_marker.tag({'result':str(result),'accepted_although_not_settled':accepted,'table_info':str(self.table_info[0]),'actors':rows},'layout_stability'))
        if accepted:
            # the original check also marks the episode as failed and ended (layout_manager.py: env.success False, env.end_flag True)
            env.success[0]=True;env.end_flag[0]=False
            return True,[]
        return result
    LayoutManager.check_layout_stability=wrapped;LayoutManager._b601_stability_diag=True


def make_session(config,output_root):
    """Host factory for this task; model access and CLI admission remain external."""
    import hashlib,json
    from isaac_storage import require_data_path
    output_root=require_data_path(output_root)
    if not config.get('task'):raise ValueError('task required')
    task=str(config['task'])
    config=dict(config)
    config.setdefault('correct_table_proxy',True)
    config.setdefault('support_base_contact',bool(config['correct_table_proxy']))
    import robot_profile
    profile=robot_profile.load(config.get('robot'))
    # Native embodiments keep RoboDojo's own robot; 'b601_swap' installs the B601 replacement layer.
    arx=profile['session']=='robodojo_native'
    if not arx:
        import prepare_visual_physics_assets as assets
        report=json.loads(assets.ROBOT.with_suffix('.json').read_text())
        if hashlib.sha256(assets.ROBOT.read_bytes()).hexdigest()!=report['sha256']:
            raise RuntimeError('Frozen repaired B601 asset changed')
        assets.prepare=lambda:(assets.ROBOT,assets.VIAL)
    # B601 refined finger spheres are fitted to B601 meshes; ARX keeps its own RoboDojo spheres.
    REFINED_FINGERS['enabled']=bool(config.get('refined_finger_spheres',False)) and not arx
    REFINED_FINGERS['links']=bool(config.get('refined_link_spheres',False)) and not arx
    if not arx and profile.get('planning',{}).get('finger_table_radius_m') is not None and not config.get('no_finger_table_contact'):
        import planning_support
        planning_support.FINGER_TABLE['radius_m']=float(profile['planning']['finger_table_radius_m'])
    import workstation
    config.setdefault('table_plane',workstation.for_config(config))
    install(correct_table_proxy=bool(config.get('correct_table_proxy',False)),
            support_base_contact=bool(config.get('support_base_contact',False)),native_robot=arx,
            table_top_offset_m=workstation.planner_top_offset_m(config))
    if arx:
        from ora.environment.backends.robodojo.session import RobodojoSession
        from bootstrap import build_environment
        class Base(RobodojoSession):
            def __init__(self,config,output_root):super().__init__(config=config,output_root=output_root,environment_factory=build_environment)
    else:
        from session import B601Session as Base
    class GenericTaskSession(Base):
        def _persist_receipt(self, receipt, **kwargs):
            if self.config.get('egg_events_only'):
                receipt['official_evaluator_queried'] = False
            return super()._persist_receipt(receipt, **kwargs)

        def rgb_capture(self, channel):
            from rgb_history import capture
            # Native startup/standalone optical benches can publish before attach().
            # During a task run both RGB channels use the attached backend clock.
            backend = getattr(self, "backend", None)
            clock = backend.physics_step if backend is not None else self._clock
            return capture(self, channel, clock)

        def observe(self, destination):
            with self.rgb_capture("policy_observation") as audit:
                result = super().observe(destination)
                audit["observation_sequence"] = result[0]["sequence"]
                return result

        def _reset_environment(self,*args,**kwargs):
            global ACCEPT_UNSETTLED_LAYOUT;ACCEPT_UNSETTLED_LAYOUT=bool(self.config.get('accept_unsettled_layout'))
            if self.config.get('egg_events_only'):
                from backend_isaac import configure_egg_event_reset
                configure_egg_event_reset(self)
            if self.config.get('direct_scene_start'):
                from types import MethodType
                from direct_scene import setup_scene
                self.environment.setup_scene=MethodType(setup_scene,self.environment)
            elif not self.config.get('egg_events_only'):
                install_stability_diagnostic(self.output_root)
            count=getattr(self,'_compat_reset_count',0)
            if count:
                # Repeated original reset writes exclusive readiness files.
                # Give every reset its own evidence directory and rebuild the
                # sensor synchronization/render checks for the new products.
                folder=self.output_root/'reset-evidence'/str(count)
                folder.mkdir(parents=True,exist_ok=False)
                self.environment.harness_output_root=folder
                import inspect
                render=self.environment.render
                if getattr(render,'__name__','')=='render_bound':
                    self.environment.render=inspect.getclosurevars(render.__func__).nonlocals['original_render']
                gate=getattr(self.environment.capture_manager,'_robot_geometry_gate',None)
                if gate is not None:
                    annotators=inspect.getclosurevars(gate).nonlocals['annotators']
                    for annotator,view in zip(annotators,self.environment.capture_manager.tiled_cameras):
                        annotator.detach([view._render_product_path])
                self.environment.capture_manager._robot_geometry_gate=None
                manager=self.environment.obs_manager
                original_observe=manager.get_obs
                def ready_observe(*a,**kw):
                    retries=[]
                    for attempt in range(12):
                        try:
                            value=original_observe(*a,**kw)
                            if retries:
                                from ora.environment.backends.robodojo.common import write_json
                                write_json(folder/'camera-buffer-retries.json',{'attempts':attempt+1,'events':retries,
                                    'physics_advanced':False,'real_buffers_returned':True})
                            return value
                        except ValueError as exc:
                            if 'camera buffer has unexpected shape/dtype: (0,)' not in str(exc):raise
                            before=self._clock()
                            for _ in range(2):self.environment.render()
                            if self._clock()!=before:raise RuntimeError('Reset camera retry advanced physics')
                            retries.append({'attempt':attempt+1,'physics_step':before,'error':str(exc)})
                    raise RuntimeError('Reset RGB-D buffers remained empty after 12 read-only attempts')
                manager.get_obs=ready_observe
            if task == 'pour_liquid_into_cup' and not self.config.get('direct_scene_start'):
                from fluid_readback import instrument_native_settle
                instrument_native_settle(self.environment, self.output_root)
            try:result=super()._reset_environment(*args,**kwargs)
            finally:
                if count:manager.get_obs=original_observe
            if task == 'play_tic_tac_toe':
                from opponent_trajectory import require_compatible_opponent
                require_compatible_opponent(self.environment, folder if count else self.output_root)
            expected=getattr(self.environment,'expected_contact_records',0)
            corrections=getattr(self.environment,'contact_corrections',{}) if expected else {}
            if expected and len(corrections)!=expected:
                raise RuntimeError(f'Expected {expected} contact correction records, got {len(corrections)}')
            from contact_repairs import reset_record
            record=reset_record(self.config,getattr(self.environment,'harness_loaded_layout_id',None),expected,corrections,
                                getattr(self.environment,'contact_repair_detail',None))
            if record is not None:
                # Written at every reset of a task that has a repair entry, also when nothing was repaired: a reader
                # can then tell "no repair for this combination" from "the repair code never ran".
                from ora.environment.backends.robodojo.common import write_json
                write_json((folder if count else self.output_root)/'task-contact-physics.json',record)
            if count and not arx:
                from camera_adapter import restore_declared_mounts
                from render_geometry_gate import install as render_install
                restore_declared_mounts(self.environment,self.output_root)
                render_install(self)
            self._compat_reset_count=count+1
            return result

        def start(self):
            if arx:
                # ORA writes source-manifest.json once; the generic record below rewrites it.
                result=super().start()
                (self.output_root/'source-manifest.json').unlink()
            else:result=super().start()
            install_finger_support_margin()
            # IsaacLab's SimulationContext disables PhysX contact processing unless a ContactSensor exists, which
            # leaves the host contact log empty (CPU PhysX, found 2026-11-10). Same switch ContactSensor.__init__ sets;
            # notification only -- no collider, material or drive is touched.
            try:
                import carb
                _settings=carb.settings.get_settings();_key='/physics/disableContactProcessing';_before=_settings.get(_key)
                _settings.set_bool(_key,False)
                CONTACT_PROCESSING.update(setting=_key,before=_before,after=_settings.get(_key))
            except Exception as _exc:CONTACT_PROCESSING.update(error=repr(_exc))
            # Kit's hang detector opens a blocking "Kit appears to be hanging" dialog when the main loop is busy for a long tool call
            # (seen 2026-11-10 during a 174 s reach_map). Physics is paused in such waits; the dialog adds nothing and offers to send a report.
            try:
                import carb
                _s=carb.settings.get_settings();_before=_s.get('/app/hangDetector/enabled');_s.set_bool('/app/hangDetector/enabled',False)
                CONTACT_PROCESSING.update(hang_detector={'setting':'/app/hangDetector/enabled','before':_before,'after':_s.get('/app/hangDetector/enabled')})
            except Exception as _exc:CONTACT_PROCESSING.update(hang_detector_error=repr(_exc))
            from ora.environment.backends.robodojo.common import write_json,file_hash
            write_json(self.output_root/'physx-cooking-settings.json',COOKING_SETTINGS)
            write_json(self.output_root/'contact-processing-setting.json',CONTACT_PROCESSING)
            write_json(self.output_root/'finger-sphere-calibration.json',{'enabled':REFINED_FINGERS.get('enabled',False),'applied':REFINED_FINGERS.get('applied'),'links_enabled':REFINED_FINGERS.get('links',False),'links_applied':REFINED_FINGERS.get('links_applied'),'links_source':'robot_refined/link-spheres.json',
                'source':'robot_refined/finger-spheres.json (manufacturer finger STL, 8 mm surface voxel circumspheres)',
                'finger_table_pair':dict(__import__('sys').modules['planning_support'].FINGER_TABLE['report']) if 'planning_support' in __import__('sys').modules else None})
            if arx:
                facts={a:{'robot_name':r.robot_name,'ee_link':r.ee_link_name,'arm_joints':list(r.arm_joints_name)} for a,r in self.robots.items()}
                assert all(v['ee_link']=='link6' and 'b601' not in v['robot_name'].lower() for v in facts.values()),facts
                write_json(self.output_root/'original-x5-embodiment-check.json',{'passed':True,'robots':facts,'robot_swap_adapter_loaded':False})
                self.source['robot_swap']={'robot':'ARX X5 (RoboDojo native)','swapped':False,'task':task,'layout':self.layout_id,'official_benchmark':False}
            else:
                self.source['robot_swap'].update(task=task,layout=self.layout_id)
                self.source['b601_asset_repair'].pop('vial',None)
                self.source['b601_asset_repair'].pop('vial_solver_iterations',None)
            self.source['generic_compatibility_adapter']={'task':task,
                'object_pose_readback':'current-generation live PhysX body view minus checked static env origin',
                'contact_instrumentation':'zero threshold reporting on original rigid objects',
                'original_object_shapes_materials_masses_retained':task=='arrange_largest_number' or not bool(getattr(self.environment,'contact_corrections',{})),
                'table_proxy_top_correction_requested':bool(config.get('correct_table_proxy',False)),
                'table_proxy':dict(TABLE_PROXY),'table_plane':config.get('table_plane'),
                'fixed_base_table_allowed_contact':bool(config.get('support_base_contact',False)),
                'official_benchmark':False,'host_diagnostics_not_policy_memory':True}
            corrections=getattr(self.environment,'contact_corrections',{})
            if corrections:
                self.source['generic_compatibility_adapter']['contact_corrections']=corrections
                self.source['robot_swap']['original_scene_and_evaluator']=False
            if hasattr(self,'task_definition'):
                self.source['task_definition']=dict(self.task_definition)
            write_json(self.output_root/'source-manifest.json',self.source)
            self.source_hash=file_hash(self.output_root/'source-manifest.json')
            if self.config['task']=='pour_liquid_into_cup':
                from liquid_cuda_runtime import remember_particle_start
                remember_particle_start(self)
            return result
    session=GenericTaskSession(config,output_root)
    from contact_repairs import for_config
    wrap=for_config(dict(config,output_root=str(output_root)))
    if task=='organize_table':
        from organize_table_scope import prepare
        source_root,definition,language_wrap=prepare(output_root)
        session.effective_task_source_root=source_root
        session.task_definition=definition
        physics_wrap=wrap
        def wrap(native):
            return language_wrap(physics_wrap(native) if physics_wrap else native)
    if wrap is not None:
        from functools import partial
        session.environment_factory=partial(session.environment_factory,wrap_task_class=wrap)
    return session
