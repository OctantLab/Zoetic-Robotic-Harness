"""Process-local adaptation of the original textured-block task."""
_installed=False


def install(*,correct_table_proxy=False,support_base_contact=False):
    global _installed
    if _installed:return
    _installed=True
    # The shared graphics helper's child otherwise uses its node-level /dev/shm
    # readback cache. Keep the identical native measurement and library binding,
    # but give that child an explicit Test-backed cache as well.
    from ora.environment.backends.robodojo import graphics_compat
    def activate(runtime_directory):
        import json,subprocess,sys
        from pathlib import Path
        _,paths=graphics_compat.installation(runtime_directory)
        code="""import json,sys
from pathlib import Path
from ora.environment.backends.robodojo import graphics_compat as g
runtime=Path(sys.argv[1]); cache=runtime/'cache/graphics-readback'; cache.mkdir(parents=True,exist_ok=True)
gate=g._start_gate(); gate.root=lambda:cache
value,provenance=g.cached_readback(runtime)
value['readback_cache']={'directory':str(cache),'provenance':provenance}
print(json.dumps(value))
"""
        child=subprocess.run([sys.executable,'-B','-c',code,str(runtime_directory)],capture_output=True,text=True,
            timeout=graphics_compat.READBACK_TIMEOUT_S)
        if child.returncode:raise graphics_compat.GraphicsCompatibilityError(child.stderr[-4000:])
        value=json.loads(child.stdout.strip().splitlines()[-1]);graphics_compat._configure(paths)
        return value
    graphics_compat.activate=activate
    import robot_adapter
    original=robot_adapter.install
    def task_install(composed):
        original(composed)
        from env.camera_manager.capture import tiled_capture_manager as capture
        import itertools
        camera_class=capture.CameraView; camera_ids=itertools.count()
        class UniqueRenderProducts(camera_class):
            def __init__(self,*args,**kwargs):
                kwargs['name']=f'b601_language_view_{next(camera_ids)}'
                super().__init__(*args,**kwargs)
        capture.CameraView=UniqueRenderProducts
        if correct_table_proxy:
            from env.robot_manager import robot_manager as rm
            original_planner=rm.CuroboPlanner
            half_thickness=float(composed.scene.Table.scale[2])/2
            class TableSurfacePlanner(original_planner):
                def _build_robot_and_scene_cfg(self,data,table_height):
                    return super()._build_robot_and_scene_cfg(data,table_height+half_thickness)
                def _build_ik_cfg(self):
                    from curobo.inverse_kinematics import InverseKinematicsCfg
                    return InverseKinematicsCfg.create(robot=self.robot_cfg,scene_model=self.scene_model,
                        device_cfg=self.device_cfg,num_seeds=32,seed_solver_num_seeds=32,
                        position_tolerance=.001,orientation_tolerance=.005,self_collision_check=True,
                        use_cuda_graph=self.use_cuda_graph,max_batch_size=1,multi_env=False,max_goalset=1)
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
            parent=omni.usd.get_context().get_stage().GetPrimAtPath(obj.prim_path).GetParent()
            matrix=np.asarray(UsdGeom.Xformable(parent).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
            expected=np.eye(4);expected[:3,3]=np.asarray(obj.env_origin)
            if not np.allclose(matrix,expected,atol=1e-6):
                raise RuntimeError('Task local-pose adapter requires a static untranslated env-relative parent')
            pose=body_view(obj).get_transforms()[0].clone()
            position,quaternion=pose[:3],pose[[6,3,4,5]]
            device=device or (position.device if hasattr(position,'device') else 'cpu')
            position=torch.as_tensor(position,dtype=torch.float32,device=device).reshape(-1)[:3]
            quaternion=torch.as_tensor(quaternion,dtype=torch.float32,device=device).reshape(-1)[:4]
            return position-torch.tensor(obj.env_origin,dtype=torch.float32,device=device),quaternion,device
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
            report=PhysxSchema.PhysxContactReportAPI.Apply(omni.usd.get_context().get_stage().GetPrimAtPath(obj.prim_path))
            report.CreateThresholdAttr().Set(0.)
        RigidObject.__init__=init
    robot_adapter.install=task_install


def make_session(config,output_root):
    """Host factory for this task; model access and CLI admission remain external."""
    import hashlib,json
    from isaac_storage import require_data_path
    output_root=require_data_path(output_root)
    if config.get('task')!='stack_blocks_by_language':raise ValueError('This adapter only owns stack_blocks')
    config=dict(config)
    config.setdefault('correct_table_proxy',True)
    config.setdefault('support_base_contact',bool(config['correct_table_proxy']))
    import prepare_visual_physics_assets as assets
    report=json.loads(assets.ROBOT.with_suffix('.json').read_text())
    if hashlib.sha256(assets.ROBOT.read_bytes()).hexdigest()!=report['sha256']:
        raise RuntimeError('Frozen repaired B601 asset changed')
    assets.prepare=lambda:(assets.ROBOT,assets.VIAL)
    install(correct_table_proxy=bool(config.get('correct_table_proxy',False)),
            support_base_contact=bool(config.get('support_base_contact',False)))
    from session import B601Session
    from tracked_control import ControlMixin, install as install_control
    install_control()
    class StackBlocksSession(ControlMixin,B601Session):
        def _reset_environment(self,*args,**kwargs):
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
            try:result=super()._reset_environment(*args,**kwargs)
            finally:
                if count:manager.get_obs=original_observe
            if count:
                from camera_adapter import restore_declared_mounts
                from render_geometry_gate import install as render_install
                restore_declared_mounts(self.environment,self.output_root)
                render_install(self)
            self._compat_reset_count=count+1
            return result

        def start(self):
            result=super().start()
            self.bind_tracked_control()
            from ora.environment.backends.robodojo.common import write_json,file_hash
            self.source['robot_swap'].update(task='stack_blocks_by_language',layout=self.layout_id)
            self.source['b601_asset_repair'].pop('vial',None)
            self.source['b601_asset_repair'].pop('vial_solver_iterations',None)
            self.source['stack_blocks_compatibility_adapter']={
                'object_pose_readback':'current-generation live PhysX body view minus checked static env origin',
                'contact_instrumentation':'zero threshold reporting on original rigid objects',
                'original_block_shapes_materials_masses_retained':True,
                'table_proxy_top_correction_requested':bool(config.get('correct_table_proxy',False)),
                'fixed_base_table_allowed_contact':bool(config.get('support_base_contact',False)),
                'official_benchmark':False,'host_diagnostics_not_policy_memory':True}
            write_json(self.output_root/'source-manifest.json',self.source)
            self.source_hash=file_hash(self.output_root/'source-manifest.json')
            return result
    return StackBlocksSession(config,output_root)
